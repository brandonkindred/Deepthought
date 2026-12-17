package com.deepthought.llm.transformer;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * A small GPT-style decoder-only transformer written in plain Java: no GPU, no native code,
 *  no third-party math library. Pre-LayerNorm blocks of causal multi-head self-attention and a
 *  GELU MLP, learned positional embeddings, and an output layer tied to the token embeddings.
 *  Trained with AdamW and global-norm gradient clipping.
 *
 * <h3>Elastic vocabulary</h3>
 * The vocabulary is not fixed up front. {@link #addTokens} appends rows to the token embedding
 *  (and therefore to the tied output layer) for words the model has never seen, the same way an
 *  elastic vector widens when the graph learns a new word. Existing rows are untouched, so
 *  what the model already knows survives vocabulary growth.
 *
 * <h3>Threading</h3>
 * Not thread-safe. {@link TransformerEngine} guards it with a read/write lock: training and
 *  vocabulary growth take the write lock, inference the read lock. Inference allocates its own
 *  activations and never writes to the model, so concurrent readers are safe. Inside one
 *  {@link #trainStep}, the batch is spread over worker threads (see there).
 *
 * The forward and backward passes follow the layout of llm.c: weight matrices are stored
 *  row-major as {@code [out][in]}, activations as {@code [position][channel]}.
 */
public final class TransformerModel {

	/**
	 * 2: vocabulary tokens are length-prefixed UTF-8, so a token can be longer than the 65,535
	 *  bytes {@code writeUTF} allows. 1: tokens were {@code writeUTF}; still readable.
	 */
	static final int FORMAT_VERSION = 2;

	/** Sanity bounds for reading a checkpoint, so corrupt bytes fail cleanly instead of exhausting memory. */
	private static final int MAX_CHECKPOINT_VOCAB = 10_000_000;
	private static final int MAX_TOKEN_BYTES = 1 << 20;

	/**
	 * Words per softmax chunk. The output layer reduces each chunk separately and then combines
	 *  the chunks in order, whether one thread does them all or several share them, so the
	 *  probabilities come out bit-identical either way.
	 */
	static final int SOFTMAX_CHUNK = 1024;

	/**
	 * Output layers under this many multiply-adds (about 0.6 ms) run on the calling thread
	 *  alone: below it, waking pool threads costs about what they save. With 64-wide
	 *  embeddings, decoding goes parallel from 16384 words.
	 */
	static final long PARALLEL_OUTPUT_WORK = 1L << 20;
	private static final double LN_EPS = 1e-5;
	private static final double INIT_STD = 0.02;
	private static final double BETA1 = 0.9;
	private static final double BETA2 = 0.95;
	private static final double ADAM_EPS = 1e-8;
	private static final double CLIP_NORM = 1.0;

	private final TransformerConfig config;
	private final int C;
	private final int NH;
	private final int L;
	private final int T;
	private final int F;
	private int V;

	private final List<String> vocab = new ArrayList<>();
	private final Map<String, Integer> ids = new HashMap<>();
	private final Random random;
	private long adam_step = 0;
	private long trained_steps = 0;

	// parameters
	private final Param wte;      // V x C, also the output projection
	private final Param wpe;      // T x C
	private final Param bout;     // V, output bias
	private final Param[] ln1w, ln1b, qkvw, qkvb, attprojw, attprojb, ln2w, ln2b, fcw, fcb, fcprojw, fcprojb;
	private final Param lnfw, lnfb;
	private final List<Param> params = new ArrayList<>();
	private double[][][] worker_grads = new double[0][][];

	public TransformerModel(TransformerConfig config) {
		this.config = config;
		this.C = config.getDModel();
		this.NH = config.getHeads();
		this.L = config.getLayers();
		this.T = config.getBlockSize();
		this.F = 4 * C;
		this.V = 0;
		this.random = new Random(config.getSeed());

		double proj_std = INIT_STD / Math.sqrt(2.0 * L);
		wte = add(new Param("wte", 0, C, true, INIT_STD, 0.0, true));
		wpe = add(new Param("wpe", T, C, false, INIT_STD, 0.0, false));
		bout = add(new Param("bout", 0, 1, true, 0.0, 0.0, false));
		ln1w = new Param[L]; ln1b = new Param[L]; qkvw = new Param[L]; qkvb = new Param[L];
		attprojw = new Param[L]; attprojb = new Param[L]; ln2w = new Param[L]; ln2b = new Param[L];
		fcw = new Param[L]; fcb = new Param[L]; fcprojw = new Param[L]; fcprojb = new Param[L];
		for (int l = 0; l < L; l++) {
			ln1w[l] = add(new Param("h" + l + ".ln1w", 1, C, false, 0.0, 1.0, false));
			ln1b[l] = add(new Param("h" + l + ".ln1b", 1, C, false, 0.0, 0.0, false));
			qkvw[l] = add(new Param("h" + l + ".qkvw", 3 * C, C, false, INIT_STD, 0.0, true));
			qkvb[l] = add(new Param("h" + l + ".qkvb", 1, 3 * C, false, 0.0, 0.0, false));
			attprojw[l] = add(new Param("h" + l + ".attprojw", C, C, false, proj_std, 0.0, true));
			attprojb[l] = add(new Param("h" + l + ".attprojb", 1, C, false, 0.0, 0.0, false));
			ln2w[l] = add(new Param("h" + l + ".ln2w", 1, C, false, 0.0, 1.0, false));
			ln2b[l] = add(new Param("h" + l + ".ln2b", 1, C, false, 0.0, 0.0, false));
			fcw[l] = add(new Param("h" + l + ".fcw", F, C, false, INIT_STD, 0.0, true));
			fcb[l] = add(new Param("h" + l + ".fcb", 1, F, false, 0.0, 0.0, false));
			fcprojw[l] = add(new Param("h" + l + ".fcprojw", C, F, false, proj_std, 0.0, true));
			fcprojb[l] = add(new Param("h" + l + ".fcprojb", 1, C, false, 0.0, 0.0, false));
		}
		lnfw = add(new Param("lnfw", 1, C, false, 0.0, 1.0, false));
		lnfb = add(new Param("lnfb", 1, C, false, 0.0, 0.0, false));
		for (Param p : params) {
			p.initialize(random);
		}
	}

	private Param add(Param p) {
		p.index = params.size();
		params.add(p);
		return p;
	}

	// ------------------------------------------------------------------ vocabulary

	/**
	 * Gives every token not yet in the vocabulary a fresh embedding row, in order, until
	 *  {@code max_vocab} is reached. Returns how many were added.
	 */
	public int addTokens(Iterable<String> tokens) {
		List<String> fresh = new ArrayList<>();
		for (String token : tokens) {
			if (!ids.containsKey(token) && V + fresh.size() < config.getMaxVocab()) {
				ids.put(token, V + fresh.size());
				fresh.add(token);
			}
		}
		if (fresh.isEmpty()) {
			return 0;
		}
		vocab.addAll(fresh);
		V += fresh.size();
		wte.growRows(V, random);
		bout.growRows(V, random);
		return fresh.size();
	}

	/** Id of {@code token}, or -1 when it is not in the vocabulary. */
	public int idOf(String token) {
		Integer id = ids.get(token);
		return id == null ? -1 : id;
	}

	public String tokenOf(int id) {
		return vocab.get(id);
	}

	public List<String> vocabulary() {
		return Collections.unmodifiableList(vocab);
	}

	public int vocabSize() {
		return V;
	}

	public TransformerConfig config() {
		return config;
	}

	public long trainedSteps() {
		return trained_steps;
	}

	public long parameterCount() {
		long n = 0;
		for (Param p : params) {
			n += p.w.length;
		}
		return n;
	}

	/** Copy of the embedding row of {@code token}, or {@code null} when it is unknown. */
	public double[] embedding(String token) {
		int id = idOf(token);
		if (id < 0) {
			return null;
		}
		double[] row = new double[C];
		System.arraycopy(wte.w, id * C, row, 0, C);
		return row;
	}

	// ------------------------------------------------------------------ inference

	/**
	 * Probability of every vocabulary token following {@code context}. Only the last
	 *  {@code block_size} ids are attended to.
	 */
	public double[] nextTokenProbabilities(int[] context) {
		return predict(context)[0];
	}

	/**
	 * One forward pass over the last {@code block_size} ids of {@code context}. Returns
	 *  {@code [probabilities, attention]}: the next-token distribution over the vocabulary, and
	 *  the last layer's attention from the final position over the attended window, averaged
	 *  over heads, which shows which earlier tokens the prediction drew on.
	 */
	public double[][] predict(int[] context) {
		if (context.length == 0 || V == 0) {
			throw new IllegalArgumentException("context and vocabulary must be non-empty");
		}
		int start = Math.max(0, context.length - T);
		int n = context.length - start;
		int[] window = new int[n];
		System.arraycopy(context, start, window, 0, n);
		Activations a = new Activations(n, 1);
		forward(window, n, a, true);
		double[] probs = new double[V];
		System.arraycopy(a.probs, 0, probs, 0, V);
		double[] attention = new double[n];
		double[] last = a.att[L - 1];
		for (int h = 0; h < NH; h++) {
			for (int t2 = 0; t2 < n; t2++) {
				attention[t2] += last[h * n * n + (n - 1) * n + t2] / NH;
			}
		}
		return new double[][] { probs, attention };
	}

	/** Width of the attended window: the most trailing tokens a prediction can see. */
	public int blockSize() {
		return T;
	}

	// ------------------------------------------------------------------ cached inference

	/**
	 * Keys and values of every layer for the positions decoded so far, so the next position
	 *  costs one position's worth of work instead of a forward pass over the whole window.
	 *  Belongs to one generation. Read-only use of the model, so caches on separate threads
	 *  can decode concurrently.
	 *
	 * Positions are absolute, so the cache holds at most {@code block_size} positions. When it
	 *  is full, the caller re-primes it with a shorter tail of the context; see
	 *  {@link TransformerEngine} for the policy.
	 */
	public final class KVCache {
		private final double[][] keys = new double[L][T * C];
		private final double[][] values = new double[L][T * C];
		private int length = 0;
		private double[] attention;

		/** Positions held; the next {@link #extend} writes position {@code length()}. */
		public int length() {
			return length;
		}

		/** Whether another position fits without re-priming. */
		public boolean isFull() {
			return length == T;
		}

		/**
		 * Last layer's attention from the latest position over the cached positions, averaged
		 *  over heads.
		 */
		public double[] attention() {
			return attention;
		}
	}

	public KVCache newCache() {
		return new KVCache();
	}

	/**
	 * Discards {@code cache}'s contents and fills it from the last {@code min(length,
	 *  block_size)} ids of {@code context} in one batched forward pass. Returns the next-token
	 *  distribution, identical to {@link #predict}.
	 */
	public double[] prime(KVCache cache, int[] context) {
		if (context.length == 0 || V == 0) {
			throw new IllegalArgumentException("context and vocabulary must be non-empty");
		}
		int start = Math.max(0, context.length - T);
		int n = context.length - start;
		int[] window = java.util.Arrays.copyOfRange(context, start, context.length);
		Activations a = new Activations(n, 1);
		forward(window, n, a, true);
		int C3 = 3 * C;
		for (int l = 0; l < L; l++) {
			for (int t = 0; t < n; t++) {
				System.arraycopy(a.qkv[l], t * C3 + C, cache.keys[l], t * C, C);
				System.arraycopy(a.qkv[l], t * C3 + 2 * C, cache.values[l], t * C, C);
			}
		}
		cache.length = n;
		double[] attention = new double[n];
		double[] last = a.att[L - 1];
		for (int h = 0; h < NH; h++) {
			for (int t2 = 0; t2 < n; t2++) {
				attention[t2] += last[h * n * n + (n - 1) * n + t2] / NH;
			}
		}
		cache.attention = attention;
		return java.util.Arrays.copyOf(a.probs, V);
	}

	/**
	 * Runs one more position, {@code token} at position {@code cache.length()}, attending to
	 *  the cached keys and values, and returns the next-token distribution. Performs exactly the
	 *  arithmetic of the full forward pass in the same order, so the result matches
	 *  {@link #predict} on the same window.
	 *
	 * @throws IllegalStateException if the cache is full
	 */
	public double[] extend(KVCache cache, int token) {
		if (cache.isFull()) {
			throw new IllegalStateException("KV cache is full; re-prime it with a shorter context");
		}
		int pos = cache.length;
		int n = pos + 1;
		int hs = C / NH;
		double scale = 1.0 / Math.sqrt(hs);
		double[] x = new double[C];
		for (int c = 0; c < C; c++) {
			x[c] = wte.w[token * C + c] + wpe.w[pos * C + c];
		}
		double[] mean = new double[1];
		double[] rstd = new double[1];
		double[] ln = new double[C];
		double[] qkv = new double[3 * C];
		double[] atty = new double[C];
		double[] proj = new double[C];
		double[] fch = new double[F];
		double[] fchg = new double[F];
		double[] scores = new double[n];
		double[] last_attention = new double[n];
		for (int l = 0; l < L; l++) {
			layernormForward(ln, mean, rstd, x, ln1w[l].w, ln1b[l].w, 1);
			matmulForward(qkv, ln, qkvw[l].w, qkvb[l].w, 1, C, 3 * C);
			System.arraycopy(qkv, C, cache.keys[l], pos * C, C);
			System.arraycopy(qkv, 2 * C, cache.values[l], pos * C, C);
			java.util.Arrays.fill(atty, 0.0);
			double[] keys = cache.keys[l];
			double[] values = cache.values[l];
			for (int h = 0; h < NH; h++) {
				int q = h * hs;
				double max = Double.NEGATIVE_INFINITY;
				for (int t2 = 0; t2 < n; t2++) {
					int k = t2 * C + h * hs;
					double dot = 0.0;
					for (int i = 0; i < hs; i++) {
						dot += qkv[q + i] * keys[k + i];
					}
					dot *= scale;
					scores[t2] = dot;
					if (dot > max) {
						max = dot;
					}
				}
				double sum = 0.0;
				for (int t2 = 0; t2 < n; t2++) {
					double e = Math.exp(scores[t2] - max);
					scores[t2] = e;
					sum += e;
				}
				for (int t2 = 0; t2 < n; t2++) {
					double p = scores[t2] / sum;
					int v = t2 * C + h * hs;
					for (int i = 0; i < hs; i++) {
						atty[q + i] += p * values[v + i];
					}
					if (l == L - 1) {
						last_attention[t2] += p / NH;
					}
				}
			}
			matmulForward(proj, atty, attprojw[l].w, attprojb[l].w, 1, C, C);
			for (int c = 0; c < C; c++) {
				x[c] += proj[c];
			}
			layernormForward(ln, mean, rstd, x, ln2w[l].w, ln2b[l].w, 1);
			matmulForward(fch, ln, fcw[l].w, fcb[l].w, 1, C, F);
			geluForward(fchg, fch);
			matmulForward(proj, fchg, fcprojw[l].w, fcprojb[l].w, 1, F, C);
			for (int c = 0; c < C; c++) {
				x[c] += proj[c];
			}
		}
		layernormForward(ln, mean, rstd, x, lnfw.w, lnfb.w, 1);
		double[] probs = new double[V];
		outputLayer(ln, 0, 1, probs);
		cache.length = n;
		cache.attention = last_attention;
		return probs;
	}

	// ------------------------------------------------------------------ training

	/** Mean cross-entropy of predicting each next token of {@code sequence}, without training. */
	public double loss(int[] sequence) {
		int n = Math.min(sequence.length - 1, T);
		if (n < 1) {
			throw new IllegalArgumentException("a sequence needs at least two tokens");
		}
		Activations a = new Activations(n);
		forward(sequence, n, a, false);
		return crossEntropy(sequence, n, a);
	}

	/**
	 * One optimizer step on a batch of sequences. Each sequence of length {@code m} yields
	 *  {@code min(m-1, block_size)} next-token predictions. Returns the mean loss before the
	 *  step.
	 *
	 * <h3>Parallelism</h3>
	 * The batch is split into contiguous slices, one per worker (up to {@code threads}). Each
	 *  worker runs forward and backward for its slice into its own gradient buffers; the model's
	 *  weights are only read. The buffers are then summed into the main gradients in worker
	 *  order. Assignment, accumulation and reduction order are all fixed, so a step is
	 *  deterministic for a given thread count. Different thread counts can differ in the last
	 *  bits, because floating-point addition is not associative.
	 */
	public double trainStep(List<int[]> batch) {
		List<int[]> items = new ArrayList<>(batch.size());
		int total = 0;
		for (int[] seq : batch) {
			int n = Math.min(seq.length - 1, T);
			if (n >= 1) {
				items.add(seq);
				total += n;
			}
		}
		if (total == 0) {
			throw new IllegalArgumentException("batch has no next-token predictions");
		}
		final int[] candidates = sampleCandidates(items);
		int workers = Math.min(threads(), items.size());
		double[][][] buffers = gradientBuffers(workers);
		double[] losses = new double[workers];
		double scale = 1.0 / total;
		if (workers == 1) {
			losses[0] = runSlice(items, 0, items.size(), scale, buffers[0], candidates);
		} else {
			List<Callable<Double>> tasks = new ArrayList<>(workers);
			for (int w = 0; w < workers; w++) {
				final int from = w * items.size() / workers;
				final int to = (w + 1) * items.size() / workers;
				final double[][] gs = buffers[w];
				tasks.add(() -> runSlice(items, from, to, scale, gs, candidates));
			}
			List<Future<Double>> results = new ArrayList<>(workers);
			for (Callable<Double> task : tasks) {
				results.add(ComputePool.get().submit(task));
			}
			List<Double> slice_losses = await(results);
			for (int w = 0; w < workers; w++) {
				losses[w] = slice_losses.get(w);
			}
			for (int w = 1; w < workers; w++) {
				for (int i = 0; i < params.size(); i++) {
					double[] into = params.get(i).g;
					double[] from = buffers[w][i];
					for (int j = 0; j < into.length; j++) {
						into[j] += from[j];
					}
				}
			}
		}
		double loss = 0.0;
		for (double l : losses) {
			loss += l;
		}
		clipGradients();
		adam();
		trained_steps++;
		return loss * scale;
	}

	/** Forward and backward over {@code items[from, to)} into {@code gs}; returns the summed loss. */
	private double runSlice(List<int[]> items, int from, int to, double scale, double[][] gs, int[] candidates) {
		int width = candidates == null ? V : candidates.length;
		for (double[] g : gs) {
			java.util.Arrays.fill(g, 0.0);
		}
		double loss = 0.0;
		for (int i = from; i < to; i++) {
			int[] seq = items.get(i);
			int n = Math.min(seq.length - 1, T);
			Activations a = new Activations(n, n, width);
			forward(seq, n, a, false, candidates);
			loss += crossEntropy(seq, n, a, candidates) * n;
			backward(seq, n, a, scale, gs, candidates);
		}
		return loss;
	}

	/** Worker threads a step may use: {@code threads}, or every core when it is 0. */
	int threads() {
		int configured = config.getThreads();
		return configured > 0 ? configured : Runtime.getRuntime().availableProcessors();
	}

	/**
	 * Gradient buffers for {@code workers} workers. Worker 0 writes straight into the
	 *  parameters' own gradients; the others get private buffers, kept between steps and
	 *  reallocated when the vocabulary has grown.
	 */
	private double[][][] gradientBuffers(int workers) {
		double[][][] buffers = new double[workers][][];
		buffers[0] = mainGradients();
		if (worker_grads.length < workers - 1) {
			worker_grads = java.util.Arrays.copyOf(worker_grads, workers - 1);
		}
		for (int w = 1; w < workers; w++) {
			double[][] gs = worker_grads[w - 1];
			if (gs == null || !sameShape(gs)) {
				gs = new double[params.size()][];
				for (int i = 0; i < params.size(); i++) {
					gs[i] = new double[params.get(i).w.length];
				}
				worker_grads[w - 1] = gs;
			}
			buffers[w] = gs;
		}
		return buffers;
	}

	private boolean sameShape(double[][] gs) {
		for (int i = 0; i < params.size(); i++) {
			if (gs[i].length != params.get(i).w.length) {
				return false;
			}
		}
		return true;
	}

	private double[][] mainGradients() {
		double[][] gs = new double[params.size()][];
		for (int i = 0; i < params.size(); i++) {
			gs[i] = params.get(i).g;
		}
		return gs;
	}

	/**
	 * Words the softmax of one training step is taken over, ascending: every target in the
	 *  batch plus {@code sampled_softmax} others drawn uniformly. {@code null} means the full
	 *  vocabulary, which is used whenever sampling is off or the candidates would already cover
	 *  half the vocabulary, since then the full softmax is about as cheap and exact.
	 *
	 * With a uniform proposal, the usual log-Q correction is the same for every sampled word and
	 *  cancels in the softmax. Batch targets enter the set unconditionally, as in-batch
	 *  negatives for each other's positions. Frequent words are therefore almost always present,
	 *  which a uniform proposal alone would rarely draw.
	 */
	int[] sampleCandidates(List<int[]> items) {
		int negatives = config.getSampledSoftmax();
		if (negatives <= 0) {
			return null;
		}
		boolean[] chosen = new boolean[V];
		int count = 0;
		for (int[] seq : items) {
			int n = Math.min(seq.length - 1, T);
			for (int t = 1; t <= n; t++) {
				if (!chosen[seq[t]]) {
					chosen[seq[t]] = true;
					count++;
				}
			}
		}
		if (2 * (count + negatives) >= V) {
			return null;
		}
		for (int added = 0; added < negatives; ) {
			int v = random.nextInt(V);
			if (!chosen[v]) {
				chosen[v] = true;
				added++;
			}
		}
		int[] candidates = new int[count + negatives];
		int k = 0;
		for (int v = 0; v < V; v++) {
			if (chosen[v]) {
				candidates[k++] = v;
			}
		}
		return candidates;
	}

	/** Whether a training step at the current vocabulary size may use a sampled softmax. */
	public boolean mayUseSampledSoftmax() {
		int negatives = config.getSampledSoftmax();
		return negatives > 0 && 2 * negatives < V;
	}

	/**
	 * Mean exact cross-entropy (full softmax) over a batch, without training: what a
	 *  sampled-softmax step's own loss can't report.
	 */
	public double exactLoss(List<int[]> batch) {
		double loss = 0.0;
		int total = 0;
		for (int[] seq : batch) {
			int n = Math.min(seq.length - 1, T);
			if (n >= 1) {
				loss += loss(seq) * n;
				total += n;
			}
		}
		return loss / total;
	}

	/** Sampled-softmax loss of {@code sequence} over {@code candidates}; for gradient checks. */
	double loss(int[] sequence, int[] candidates) {
		int n = Math.min(sequence.length - 1, T);
		Activations a = new Activations(n, n, candidates.length);
		forward(sequence, n, a, false, candidates);
		return crossEntropy(sequence, n, a, candidates);
	}

	/** Gradients of {@link #loss(int[], int[])}; for gradient checks. */
	double accumulateGradients(int[] sequence, int[] candidates) {
		int n = Math.min(sequence.length - 1, T);
		Activations a = new Activations(n, n, candidates.length);
		forward(sequence, n, a, false, candidates);
		double loss = crossEntropy(sequence, n, a, candidates);
		backward(sequence, n, a, 1.0 / n, mainGradients(), candidates);
		return loss;
	}

	/** Accumulates gradients of the mean loss over {@code sequence}; for gradient checks. */
	double accumulateGradients(int[] sequence) {
		int n = Math.min(sequence.length - 1, T);
		Activations a = new Activations(n);
		forward(sequence, n, a, false);
		double loss = crossEntropy(sequence, n, a);
		backward(sequence, n, a, 1.0 / n, mainGradients());
		return loss;
	}

	List<Param> parameters() {
		return params;
	}

	/** Copy of every weight, for {@link #setWeights}; the vocabulary must not grow in between. */
	double[][] copyWeights() {
		double[][] copy = new double[params.size()][];
		for (int i = 0; i < params.size(); i++) {
			copy[i] = params.get(i).w.clone();
		}
		return copy;
	}

	/**
	 * Puts back weights saved by {@link #copyWeights}. Adam's moment estimates are kept: they
	 *  describe recent gradients, which stay a reasonable guide near the restored point.
	 */
	void setWeights(double[][] weights) {
		for (int i = 0; i < params.size(); i++) {
			double[] w = params.get(i).w;
			if (weights[i].length != w.length) {
				throw new IllegalStateException("weights were copied before the vocabulary grew");
			}
			System.arraycopy(weights[i], 0, w, 0, w.length);
		}
	}

	private void clipGradients() {
		double norm = 0.0;
		for (Param p : params) {
			for (double g : p.g) {
				norm += g * g;
			}
		}
		norm = Math.sqrt(norm);
		if (norm > CLIP_NORM) {
			double scale = CLIP_NORM / norm;
			for (Param p : params) {
				for (int i = 0; i < p.g.length; i++) {
					p.g[i] *= scale;
				}
			}
		}
	}

	private void adam() {
		adam_step++;
		double lr = config.getLearningRate();
		double c1 = 1.0 - Math.pow(BETA1, adam_step);
		double c2 = 1.0 - Math.pow(BETA2, adam_step);
		for (Param p : params) {
			double decay = p.decay ? 0.01 : 0.0;
			for (int i = 0; i < p.w.length; i++) {
				double g = p.g[i];
				p.m[i] = BETA1 * p.m[i] + (1 - BETA1) * g;
				p.v[i] = BETA2 * p.v[i] + (1 - BETA2) * g * g;
				double m_hat = p.m[i] / c1;
				double v_hat = p.v[i] / c2;
				p.w[i] -= lr * (m_hat / (Math.sqrt(v_hat) + ADAM_EPS) + decay * p.w[i]);
			}
		}
	}

	// ------------------------------------------------------------------ forward / backward

	private final class Activations {
		final int n;
		final double[] encoded;
		final double[][] ln1, ln1mean, ln1rstd, qkv, att, atty, res2, ln2, ln2mean, ln2rstd, fch, fchg, res3;
		final double[] lnf, lnfmean, lnfrstd, probs;

		Activations(int n) {
			this(n, n, V);
		}

		Activations(int n, int outputs) {
			this(n, outputs, V);
		}

		/**
		 * {@code outputs}: positions whose distribution is kept (1 for inference).
		 *  {@code width}: words scored per position ({@code V}, or the candidate count when the
		 *  softmax is sampled).
		 */
		Activations(int n, int outputs, int width) {
			this.n = n;
			encoded = new double[n * C];
			ln1 = new double[L][n * C]; ln1mean = new double[L][n]; ln1rstd = new double[L][n];
			qkv = new double[L][n * 3 * C]; att = new double[L][NH * n * n]; atty = new double[L][n * C];
			res2 = new double[L][n * C];
			ln2 = new double[L][n * C]; ln2mean = new double[L][n]; ln2rstd = new double[L][n];
			fch = new double[L][n * F]; fchg = new double[L][n * F]; res3 = new double[L][n * C];
			lnf = new double[n * C]; lnfmean = new double[n]; lnfrstd = new double[n];
			probs = new double[outputs * width];
		}
	}

	/**
	 * Runs positions {@code [0, n)} of {@code tokens}. With {@code last_only} the output
	 *  distribution is computed for position {@code n-1} only, stored at the start of
	 *  {@code a.probs}.
	 */
	private void forward(int[] tokens, int n, Activations a, boolean last_only) {
		forward(tokens, n, a, last_only, null);
	}

	/** @param candidates words to score, ascending; {@code null} scores the whole vocabulary */
	private void forward(int[] tokens, int n, Activations a, boolean last_only, int[] candidates) {
		for (int t = 0; t < n; t++) {
			int tok = tokens[t];
			for (int c = 0; c < C; c++) {
				a.encoded[t * C + c] = wte.w[tok * C + c] + wpe.w[t * C + c];
			}
		}
		double[] residual = a.encoded;
		double[] attproj = new double[n * C];
		double[] fcproj = new double[n * C];
		for (int l = 0; l < L; l++) {
			layernormForward(a.ln1[l], a.ln1mean[l], a.ln1rstd[l], residual, ln1w[l].w, ln1b[l].w, n);
			matmulForward(a.qkv[l], a.ln1[l], qkvw[l].w, qkvb[l].w, n, C, 3 * C);
			attentionForward(a.atty[l], a.att[l], a.qkv[l], n);
			matmulForward(attproj, a.atty[l], attprojw[l].w, attprojb[l].w, n, C, C);
			for (int i = 0; i < n * C; i++) {
				a.res2[l][i] = residual[i] + attproj[i];
			}
			layernormForward(a.ln2[l], a.ln2mean[l], a.ln2rstd[l], a.res2[l], ln2w[l].w, ln2b[l].w, n);
			matmulForward(a.fch[l], a.ln2[l], fcw[l].w, fcb[l].w, n, C, F);
			geluForward(a.fchg[l], a.fch[l]);
			matmulForward(fcproj, a.fchg[l], fcprojw[l].w, fcprojb[l].w, n, F, C);
			for (int i = 0; i < n * C; i++) {
				a.res3[l][i] = a.res2[l][i] + fcproj[i];
			}
			residual = a.res3[l];
		}
		layernormForward(a.lnf, a.lnfmean, a.lnfrstd, residual, lnfw.w, lnfb.w, n);
		outputLayer(a.lnf, last_only ? n - 1 : 0, n, a.probs, candidates);
	}

	/**
	 * Softmax over the vocabulary of {@code bout + wte · h} for each position {@code t} in
	 *  {@code [first, n)} of {@code hidden} ({@code n × C}). Output is word-major:
	 *  {@code probs[v * m + (t - first)]} with {@code m = n - first}.
	 *
	 * <h3>Why word-major</h3>
	 * This layer is the model's hot spot once the vocabulary is large: {@code V × C} per
	 *  position, against roughly {@code 24·C²} for the rest of the network. Looping words outside
	 *  and positions inside reads each embedding row once per sequence rather than once per
	 *  position. At 10k words the matrix is 5 MB, so position-major reads streamed it from memory
	 *  {@code n} times. The softmax passes run word-major too, so every pass is sequential.
	 */
	private void outputLayer(double[] hidden, int first, int n, double[] probs) {
		outputLayer(hidden, first, n, probs, null);
	}

	/**
	 * @param candidates when not {@code null}, only these words (ascending) are scored and the
	 *        softmax is taken over them: {@code probs[j * m + ...]} belongs to
	 *        {@code candidates[j]}
	 */
	private void outputLayer(double[] hidden, int first, int n, double[] probs, int[] candidates) {
		int m = n - first;
		int width = candidates == null ? V : candidates.length;
		int chunks = (width + SOFTMAX_CHUNK - 1) / SOFTMAX_CHUNK;
		double[] chunk_max = new double[chunks * m];
		double[] chunk_sum = new double[chunks * m];
		int workers = softmaxWorkers((long) width * m * C, chunks);
		forEachChunk(chunks, workers, c -> scoreChunk(hidden, first, m, probs, candidates, width, c, chunk_max, chunk_sum));
		// Each chunk exponentiated against its own max; rescale to the global max. Chunks are
		//  combined in order, so the result doesn't depend on the worker count.
		double[] max = new double[m];
		java.util.Arrays.fill(max, Double.NEGATIVE_INFINITY);
		for (int c = 0; c < chunks; c++) {
			for (int j = 0; j < m; j++) {
				if (chunk_max[c * m + j] > max[j]) {
					max[j] = chunk_max[c * m + j];
				}
			}
		}
		double[] sum = new double[m];
		for (int c = 0; c < chunks; c++) {
			for (int j = 0; j < m; j++) {
				int at = c * m + j;
				chunk_max[at] = Math.exp(chunk_max[at] - max[j]);  // now the chunk's rescale factor
				sum[j] += chunk_sum[at] * chunk_max[at];
			}
		}
		for (int c = 0; c < chunks; c++) {
			for (int j = 0; j < m; j++) {
				chunk_max[c * m + j] /= sum[j];
			}
			int end = Math.min(width, (c + 1) * SOFTMAX_CHUNK);
			for (int k = c * SOFTMAX_CHUNK; k < end; k++) {
				int out = k * m;
				for (int j = 0; j < m; j++) {
					probs[out + j] *= chunk_max[c * m + j];
				}
			}
		}
	}

	/**
	 * Logits of the words in chunk {@code c}, then {@code exp(logit - chunk max)} in place while
	 *  the chunk is still in cache, with each position's max and sum over the chunk. One pass
	 *  per chunk means one hand-off to the pool per output layer.
	 */
	private void scoreChunk(double[] hidden, int first, int m, double[] probs, int[] candidates, int width, int c,
			double[] chunk_max, double[] chunk_sum) {
		double[] w = wte.w;
		double[] b = bout.w;
		int base = c * m;
		java.util.Arrays.fill(chunk_max, base, base + m, Double.NEGATIVE_INFINITY);
		int start = c * SOFTMAX_CHUNK;
		int end = Math.min(width, start + SOFTMAX_CHUNK);
		for (int k = start; k < end; k++) {
			int v = candidates == null ? k : candidates[k];
			int row = v * C;
			int out = k * m;
			for (int j = 0; j < m; j++) {
				double logit = b[v] + dot(hidden, (first + j) * C, w, row, C);
				probs[out + j] = logit;
				if (logit > chunk_max[base + j]) {
					chunk_max[base + j] = logit;
				}
			}
		}
		for (int k = start; k < end; k++) {
			int out = k * m;
			for (int j = 0; j < m; j++) {
				double e = Math.exp(probs[out + j] - chunk_max[base + j]);
				probs[out + j] = e;
				chunk_sum[base + j] += e;
			}
		}
	}

	/**
	 * Workers for an output layer of {@code work} multiply-adds. One below the threshold, where
	 *  handing off costs more than it saves, and on a pool thread: training already runs one
	 *  sequence per worker, and a worker waiting on the pool it belongs to could deadlock it.
	 *  So in practice this parallelizes decoding, plus training on a single sequence.
	 */
	int softmaxWorkers(long work, int chunks) {
		if (chunks < 2 || work < PARALLEL_OUTPUT_WORK || Thread.currentThread() instanceof ComputePool.Worker) {
			return 1;
		}
		return Math.min(threads(), chunks);
	}

	/** Runs {@code body} on every chunk, split into {@code workers} contiguous ranges; the caller takes the first. */
	private static void forEachChunk(int chunks, int workers, java.util.function.IntConsumer body) {
		if (workers <= 1) {
			for (int c = 0; c < chunks; c++) {
				body.accept(c);
			}
			return;
		}
		List<Future<?>> rest = new ArrayList<>(workers - 1);
		for (int w = 1; w < workers; w++) {
			final int from = w * chunks / workers;
			final int to = (w + 1) * chunks / workers;
			rest.add(ComputePool.get().submit(() -> {
				for (int c = from; c < to; c++) {
					body.accept(c);
				}
			}));
		}
		for (int c = 0; c < chunks / workers; c++) {
			body.accept(c);
		}
		await(rest);
	}

	/**
	 * Waits for every future, then rethrows the first failure unwrapped. An interrupt doesn't cut
	 *  the wait short: the workers write into this model's buffers, so returning while any of
	 *  them still runs would let them corrupt whatever runs next. The step finishes, and the
	 *  interrupt flag is restored for the caller to act on.
	 */
	private static <T> List<T> await(List<? extends Future<? extends T>> futures) {
		List<T> results = new ArrayList<>(futures.size());
		Throwable failure = null;
		boolean interrupted = false;
		for (Future<? extends T> future : futures) {
			while (true) {
				try {
					results.add(future.get());
					break;
				} catch (InterruptedException e) {
					interrupted = true;
				} catch (ExecutionException e) {
					if (failure == null) {
						failure = e.getCause();
					}
					results.add(null);
					break;
				}
			}
		}
		if (interrupted) {
			Thread.currentThread().interrupt();
		}
		if (failure instanceof RuntimeException) {
			throw (RuntimeException) failure;
		}
		if (failure instanceof Error) {
			throw (Error) failure;
		}
		if (failure != null) {
			throw new IllegalStateException(failure);
		}
		return results;
	}

	/**
	 * Dot product with four independent accumulators. HotSpot won't reorder a floating-point
	 *  reduction on its own, so a single accumulator serializes on add latency; four keep the
	 *  pipeline full.
	 */
	private static double dot(double[] a, int ao, double[] b, int bo, int len) {
		double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
		int i = 0;
		for (; i + 3 < len; i += 4) {
			s0 += a[ao + i] * b[bo + i];
			s1 += a[ao + i + 1] * b[bo + i + 1];
			s2 += a[ao + i + 2] * b[bo + i + 2];
			s3 += a[ao + i + 3] * b[bo + i + 3];
		}
		for (; i < len; i++) {
			s0 += a[ao + i] * b[bo + i];
		}
		return (s0 + s1) + (s2 + s3);
	}

	private double crossEntropy(int[] sequence, int n, Activations a) {
		return crossEntropy(sequence, n, a, null);
	}

	private double crossEntropy(int[] sequence, int n, Activations a, int[] candidates) {
		double loss = 0.0;
		for (int t = 0; t < n; t++) {
			int column = column(sequence[t + 1], candidates);
			loss -= Math.log(Math.max(a.probs[column * n + t], 1e-300));
		}
		return loss / n;
	}

	/** Column of word {@code v} in a candidate-major output. */
	private static int column(int v, int[] candidates) {
		if (candidates == null) {
			return v;
		}
		int k = java.util.Arrays.binarySearch(candidates, v);
		if (k < 0) {
			throw new IllegalStateException("target " + v + " is not among the softmax candidates");
		}
		return k;
	}

	/**
	 * Adds {@code scale * d(loss summed over the n positions)/d(param)} to {@code gs}, which
	 *  holds one gradient array per parameter, indexed by {@link Param#index}. Reads weights only,
	 *  so workers with their own {@code gs} can run it concurrently.
	 */
	private void backward(int[] tokens, int n, Activations a, double scale, double[][] gs) {
		backward(tokens, n, a, scale, gs, null);
	}

	private void backward(int[] tokens, int n, Activations a, double scale, double[][] gs, int[] candidates) {
		double[] dlnf = new double[n * C];
		outputLayerBackward(tokens, n, a, scale, dlnf, gs[wte.index], gs[bout.index], candidates);
		double[] dresidual = new double[n * C];
		double[] last = L > 0 ? a.res3[L - 1] : a.encoded;
		layernormBackward(dresidual, gs[lnfw.index], gs[lnfb.index], dlnf, last, lnfw.w, a.lnfmean, a.lnfrstd, n);

		for (int l = L - 1; l >= 0; l--) {
			double[] residual = l == 0 ? a.encoded : a.res3[l - 1];
			// res3 = res2 + fcproj
			double[] dres2 = dresidual.clone();
			double[] dfchg = new double[n * F];
			matmulBackward(dfchg, gs[fcprojw[l].index], gs[fcprojb[l].index], dresidual, a.fchg[l], fcprojw[l].w, n, F, C);
			double[] dfch = new double[n * F];
			geluBackward(dfch, a.fch[l], dfchg);
			double[] dln2 = new double[n * C];
			matmulBackward(dln2, gs[fcw[l].index], gs[fcb[l].index], dfch, a.ln2[l], fcw[l].w, n, C, F);
			layernormBackward(dres2, gs[ln2w[l].index], gs[ln2b[l].index], dln2, a.res2[l], ln2w[l].w, a.ln2mean[l], a.ln2rstd[l], n);
			// res2 = residual + attproj
			double[] dinput = dres2.clone();
			double[] datty = new double[n * C];
			matmulBackward(datty, gs[attprojw[l].index], gs[attprojb[l].index], dres2, a.atty[l], attprojw[l].w, n, C, C);
			double[] dqkv = new double[n * 3 * C];
			attentionBackward(dqkv, datty, a.qkv[l], a.att[l], n);
			double[] dln1 = new double[n * C];
			matmulBackward(dln1, gs[qkvw[l].index], gs[qkvb[l].index], dqkv, a.ln1[l], qkvw[l].w, n, C, 3 * C);
			layernormBackward(dinput, gs[ln1w[l].index], gs[ln1b[l].index], dln1, residual, ln1w[l].w, a.ln1mean[l], a.ln1rstd[l], n);
			dresidual = dinput;
		}
		for (int t = 0; t < n; t++) {
			int tok = tokens[t];
			for (int c = 0; c < C; c++) {
				gs[wte.index][tok * C + c] += dresidual[t * C + c];
				gs[wpe.index][t * C + c] += dresidual[t * C + c];
			}
		}
	}

	/**
	 * Backward pass of {@link #outputLayer} fused with the softmax/cross-entropy gradient
	 *  {@code dlogit = (p - onehot) * scale}, which is computed on the fly instead of being
	 *  stored as an {@code n × V} matrix. Word-major, like the forward pass: each embedding row
	 *  and its gradient row are touched once per sequence and stay in L1 across positions, and
	 *  {@code dlnf} ({@code n × C}) fits in L1 throughout. The inner loops are plain axpys,
	 *  which the JIT vectorizes.
	 */
	private void outputLayerBackward(int[] tokens, int n, Activations a, double scale, double[] dlnf,
			double[] dwte, double[] dbout, int[] candidates) {
		double[] w = wte.w;
		double[] lnf = a.lnf;
		double[] probs = a.probs;
		int width = candidates == null ? V : candidates.length;
		for (int k = 0; k < width; k++) {
			int v = candidates == null ? k : candidates[k];
			int row = v * C;
			int out = k * n;
			double db = 0.0;
			for (int t = 0; t < n; t++) {
				double d = (probs[out + t] - (tokens[t + 1] == v ? 1.0 : 0.0)) * scale;
				db += d;
				int h = t * C;
				for (int c = 0; c < C; c++) {
					dlnf[h + c] += w[row + c] * d;
					dwte[row + c] += lnf[h + c] * d;
				}
			}
			dbout[v] += db;
		}
	}

	private void layernormForward(double[] out, double[] mean, double[] rstd, double[] inp, double[] w, double[] b, int n) {
		for (int t = 0; t < n; t++) {
			int o = t * C;
			double m = 0.0;
			for (int c = 0; c < C; c++) {
				m += inp[o + c];
			}
			m /= C;
			double var = 0.0;
			for (int c = 0; c < C; c++) {
				double d = inp[o + c] - m;
				var += d * d;
			}
			var /= C;
			double s = 1.0 / Math.sqrt(var + LN_EPS);
			for (int c = 0; c < C; c++) {
				out[o + c] = (inp[o + c] - m) * s * w[c] + b[c];
			}
			mean[t] = m;
			rstd[t] = s;
		}
	}

	private void layernormBackward(double[] dinp, double[] dw, double[] db, double[] dout, double[] inp,
			double[] w, double[] mean, double[] rstd, int n) {
		for (int t = 0; t < n; t++) {
			int o = t * C;
			double dnorm_mean = 0.0;
			double dnorm_norm_mean = 0.0;
			for (int c = 0; c < C; c++) {
				double norm = (inp[o + c] - mean[t]) * rstd[t];
				double dnorm = w[c] * dout[o + c];
				dnorm_mean += dnorm;
				dnorm_norm_mean += dnorm * norm;
			}
			dnorm_mean /= C;
			dnorm_norm_mean /= C;
			for (int c = 0; c < C; c++) {
				double norm = (inp[o + c] - mean[t]) * rstd[t];
				double dnorm = w[c] * dout[o + c];
				db[c] += dout[o + c];
				dw[c] += norm * dout[o + c];
				dinp[o + c] += (dnorm - dnorm_mean - norm * dnorm_norm_mean) * rstd[t];
			}
		}
	}

	/** out[t][o] = b[o] + sum_c inp[t][c] * w[o][c] */
	private static void matmulForward(double[] out, double[] inp, double[] w, double[] b, int n, int in, int outc) {
		for (int t = 0; t < n; t++) {
			int ti = t * in;
			for (int o = 0; o < outc; o++) {
				double sum = b == null ? 0.0 : b[o];
				int wo = o * in;
				for (int c = 0; c < in; c++) {
					sum += inp[ti + c] * w[wo + c];
				}
				out[t * outc + o] = sum;
			}
		}
	}

	private static void matmulBackward(double[] dinp, double[] dw, double[] db, double[] dout, double[] inp,
			double[] w, int n, int in, int outc) {
		for (int t = 0; t < n; t++) {
			int ti = t * in;
			for (int o = 0; o < outc; o++) {
				double d = dout[t * outc + o];
				if (d == 0.0) {
					continue;
				}
				if (db != null) {
					db[o] += d;
				}
				int wo = o * in;
				for (int c = 0; c < in; c++) {
					dinp[ti + c] += w[wo + c] * d;
					dw[wo + c] += inp[ti + c] * d;
				}
			}
		}
	}

	private void attentionForward(double[] out, double[] att, double[] qkv, int n) {
		int hs = C / NH;
		double scale = 1.0 / Math.sqrt(hs);
		int C3 = 3 * C;
		java.util.Arrays.fill(out, 0.0);
		for (int t = 0; t < n; t++) {
			for (int h = 0; h < NH; h++) {
				int q = t * C3 + h * hs;
				int row = h * n * n + t * n;
				double max = Double.NEGATIVE_INFINITY;
				for (int t2 = 0; t2 <= t; t2++) {
					int k = t2 * C3 + C + h * hs;
					double dot = 0.0;
					for (int i = 0; i < hs; i++) {
						dot += qkv[q + i] * qkv[k + i];
					}
					dot *= scale;
					att[row + t2] = dot;
					if (dot > max) {
						max = dot;
					}
				}
				double sum = 0.0;
				for (int t2 = 0; t2 <= t; t2++) {
					double e = Math.exp(att[row + t2] - max);
					att[row + t2] = e;
					sum += e;
				}
				for (int t2 = 0; t2 < n; t2++) {
					att[row + t2] = t2 <= t ? att[row + t2] / sum : 0.0;
				}
				int o = t * C + h * hs;
				for (int t2 = 0; t2 <= t; t2++) {
					int v = t2 * C3 + 2 * C + h * hs;
					double p = att[row + t2];
					for (int i = 0; i < hs; i++) {
						out[o + i] += p * qkv[v + i];
					}
				}
			}
		}
	}

	private void attentionBackward(double[] dqkv, double[] dout, double[] qkv, double[] att, int n) {
		int hs = C / NH;
		double scale = 1.0 / Math.sqrt(hs);
		int C3 = 3 * C;
		double[] datt = new double[n];
		for (int t = 0; t < n; t++) {
			for (int h = 0; h < NH; h++) {
				int q = t * C3 + h * hs;
				int row = h * n * n + t * n;
				int o = t * C + h * hs;
				double weighted = 0.0;
				for (int t2 = 0; t2 <= t; t2++) {
					int v = t2 * C3 + 2 * C + h * hs;
					double d = 0.0;
					for (int i = 0; i < hs; i++) {
						d += qkv[v + i] * dout[o + i];
						dqkv[v + i] += att[row + t2] * dout[o + i];
					}
					datt[t2] = d;
					weighted += att[row + t2] * d;
				}
				for (int t2 = 0; t2 <= t; t2++) {
					double dpre = att[row + t2] * (datt[t2] - weighted) * scale;
					if (dpre == 0.0) {
						continue;
					}
					int k = t2 * C3 + C + h * hs;
					for (int i = 0; i < hs; i++) {
						dqkv[q + i] += qkv[k + i] * dpre;
						dqkv[k + i] += qkv[q + i] * dpre;
					}
				}
			}
		}
	}

	private static final double GELU_SCALE = Math.sqrt(2.0 / Math.PI);

	private static void geluForward(double[] out, double[] inp) {
		for (int i = 0; i < inp.length; i++) {
			double x = inp[i];
			double cube = 0.044715 * x * x * x;
			out[i] = 0.5 * x * (1.0 + Math.tanh(GELU_SCALE * (x + cube)));
		}
	}

	private static void geluBackward(double[] dinp, double[] inp, double[] dout) {
		for (int i = 0; i < inp.length; i++) {
			double x = inp[i];
			double cube = 0.044715 * x * x * x;
			double arg = GELU_SCALE * (x + cube);
			double tanh = Math.tanh(arg);
			double cosh = Math.cosh(arg);
			double sech2 = 1.0 / (cosh * cosh);
			double local = 0.5 * (1.0 + tanh) + x * 0.5 * sech2 * GELU_SCALE * (1.0 + 3.0 * 0.044715 * x * x);
			dinp[i] += local * dout[i];
		}
	}

	// ------------------------------------------------------------------ serialization

	/**
	 * Writes shape, vocabulary, step count and weights (as 32-bit floats, which halves the
	 *  checkpoint at no practical cost in accuracy). Optimizer moments are not saved: a reloaded
	 *  model restarts Adam's bias correction, which only costs a few warm-up steps.
	 */
	public void write(DataOutputStream out) throws IOException {
		out.writeInt(FORMAT_VERSION);
		out.writeInt(C);
		out.writeInt(NH);
		out.writeInt(L);
		out.writeInt(T);
		out.writeLong(trained_steps);
		out.writeInt(V);
		for (String token : vocab) {
			byte[] utf8 = token.getBytes(StandardCharsets.UTF_8);
			out.writeInt(utf8.length);
			out.write(utf8);
		}
		for (Param p : params) {
			out.writeUTF(p.name);
			out.writeInt(p.w.length);
			for (double w : p.w) {
				out.writeFloat((float) w);
			}
		}
	}

	/**
	 * Reads a model written by {@link #write}. The shape comes from the checkpoint;
	 *  {@code settings} supplies only the training hyperparameters.
	 */
	public static TransformerModel read(DataInputStream in, TransformerConfig settings) throws IOException {
		int version = in.readInt();
		if (version != 1 && version != FORMAT_VERSION) {
			throw new IOException("unsupported transformer checkpoint version " + version);
		}
		int c = in.readInt();
		int nh = in.readInt();
		int l = in.readInt();
		int t = in.readInt();
		TransformerConfig shape;
		try {
			shape = settings.withShape(c, nh, l, t);
		} catch (IllegalArgumentException e) {
			throw new IOException("checkpoint has an invalid shape: " + e.getMessage(), e);
		}
		TransformerModel model = new TransformerModel(shape);
		model.trained_steps = in.readLong();
		int v = in.readInt();
		if (v < 0 || v > MAX_CHECKPOINT_VOCAB) {
			throw new IOException("checkpoint vocabulary size " + v + " is out of range");
		}
		List<String> tokens = new ArrayList<>(v);
		for (int i = 0; i < v; i++) {
			if (version == 1) {
				tokens.add(in.readUTF());
			} else {
				int bytes = in.readInt();
				if (bytes < 0 || bytes > MAX_TOKEN_BYTES) {
					throw new IOException("checkpoint token length " + bytes + " is out of range");
				}
				byte[] utf8 = new byte[bytes];
				in.readFully(utf8);
				tokens.add(new String(utf8, StandardCharsets.UTF_8));
			}
		}
		// grow without the max_vocab cap: a checkpoint keeps every token it was trained with
		model.vocab.addAll(tokens);
		for (int i = 0; i < v; i++) {
			model.ids.put(tokens.get(i), i);
		}
		model.V = v;
		model.wte.growRows(v, model.random);
		model.bout.growRows(v, model.random);
		for (Param p : model.params) {
			String name = in.readUTF();
			int length = in.readInt();
			if (!name.equals(p.name) || length != p.w.length) {
				throw new IOException("checkpoint parameter " + name + "[" + length + "] does not match "
						+ p.name + "[" + p.w.length + "]");
			}
			for (int i = 0; i < length; i++) {
				p.w[i] = in.readFloat();
			}
		}
		return model;
	}

	// ------------------------------------------------------------------ parameters

	/** One weight tensor with its gradient and Adam moments. */
	static final class Param {
		final String name;
		final int cols;
		final boolean growable;
		final double std;
		final double constant;
		final boolean decay;
		int index;
		double[] w, g, m, v;

		Param(String name, int rows, int cols, boolean growable, double std, double constant, boolean decay) {
			this.name = name;
			this.cols = cols;
			this.growable = growable;
			this.std = std;
			this.constant = constant;
			this.decay = decay;
			int size = rows * cols;
			w = new double[size];
			g = new double[size];
			m = new double[size];
			v = new double[size];
		}

		void initialize(Random random) {
			fill(0, w.length, random);
		}

		private void fill(int from, int to, Random random) {
			for (int i = from; i < to; i++) {
				w[i] = std > 0.0 ? random.nextGaussian() * std : constant;
			}
		}

		/** Widens to {@code rows} rows; existing rows and their optimizer state are kept. */
		void growRows(int rows, Random random) {
			int size = rows * cols;
			if (size <= w.length) {
				return;
			}
			int old = w.length;
			w = java.util.Arrays.copyOf(w, size);
			g = java.util.Arrays.copyOf(g, size);
			m = java.util.Arrays.copyOf(m, size);
			v = java.util.Arrays.copyOf(v, size);
			fill(old, size, random);
		}
	}

	/**
	 * One pool per JVM, sized to the cores, shared by every model; created on first use. Daemon
	 *  threads, so it never keeps the JVM alive. Training runs a step's sequences on it, and
	 *  decoding the chunks of a large output layer (never both at once: training holds the
	 *  engine's write lock, decoding its read lock). Nothing running on a {@link Worker}
	 *  submits more work, so the bounded pool can't deadlock.
	 */
	private static final class ComputePool {
		private static final ExecutorService POOL;

		static final class Worker extends Thread {
			Worker(Runnable runnable, String name) {
				super(runnable, name);
				setDaemon(true);
			}
		}

		static {
			AtomicInteger counter = new AtomicInteger();
			POOL = Executors.newFixedThreadPool(Runtime.getRuntime().availableProcessors(),
					runnable -> new Worker(runnable, "transformer-compute-" + counter.incrementAndGet()));
		}

		static ExecutorService get() {
			return POOL;
		}
	}
}

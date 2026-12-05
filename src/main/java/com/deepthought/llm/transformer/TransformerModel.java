package com.deepthought.llm.transformer;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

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
 *  activations and never writes to the model, so concurrent readers are safe.
 *
 * The forward and backward passes follow the layout of llm.c: weight matrices are stored
 *  row-major as {@code [out][in]}, activations as {@code [position][channel]}.
 */
public final class TransformerModel {

	static final int FORMAT_VERSION = 1;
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
	 */
	public double trainStep(List<int[]> batch) {
		int total = 0;
		for (int[] seq : batch) {
			total += Math.max(0, Math.min(seq.length - 1, T));
		}
		if (total == 0) {
			throw new IllegalArgumentException("batch has no next-token predictions");
		}
		for (Param p : params) {
			java.util.Arrays.fill(p.g, 0.0);
		}
		double loss = 0.0;
		for (int[] seq : batch) {
			int n = Math.min(seq.length - 1, T);
			if (n < 1) {
				continue;
			}
			Activations a = new Activations(n);
			forward(seq, n, a, false);
			loss += crossEntropy(seq, n, a) * n;
			backward(seq, n, a, 1.0 / total);
		}
		clipGradients();
		adam();
		trained_steps++;
		return loss / total;
	}

	/** Accumulates gradients of the mean loss over {@code sequence}; for gradient checks. */
	double accumulateGradients(int[] sequence) {
		int n = Math.min(sequence.length - 1, T);
		Activations a = new Activations(n);
		forward(sequence, n, a, false);
		double loss = crossEntropy(sequence, n, a);
		backward(sequence, n, a, 1.0 / n);
		return loss;
	}

	List<Param> parameters() {
		return params;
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
			this(n, n);
		}

		/** {@code outputs}: positions whose distribution is kept (1 for inference). */
		Activations(int n, int outputs) {
			this.n = n;
			encoded = new double[n * C];
			ln1 = new double[L][n * C]; ln1mean = new double[L][n]; ln1rstd = new double[L][n];
			qkv = new double[L][n * 3 * C]; att = new double[L][NH * n * n]; atty = new double[L][n * C];
			res2 = new double[L][n * C];
			ln2 = new double[L][n * C]; ln2mean = new double[L][n]; ln2rstd = new double[L][n];
			fch = new double[L][n * F]; fchg = new double[L][n * F]; res3 = new double[L][n * C];
			lnf = new double[n * C]; lnfmean = new double[n]; lnfrstd = new double[n];
			probs = new double[outputs * V];
		}
	}

	/**
	 * Runs positions {@code [0, n)} of {@code tokens}. With {@code last_only} the output
	 *  distribution is computed for position {@code n-1} only, stored at the start of
	 *  {@code a.probs}.
	 */
	private void forward(int[] tokens, int n, Activations a, boolean last_only) {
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
		int first = last_only ? n - 1 : 0;
		for (int t = first; t < n; t++) {
			int out = (t - first) * V;
			double max = Double.NEGATIVE_INFINITY;
			for (int v = 0; v < V; v++) {
				double logit = bout.w[v];
				for (int c = 0; c < C; c++) {
					logit += a.lnf[t * C + c] * wte.w[v * C + c];
				}
				a.probs[out + v] = logit;
				if (logit > max) {
					max = logit;
				}
			}
			double sum = 0.0;
			for (int v = 0; v < V; v++) {
				double e = Math.exp(a.probs[out + v] - max);
				a.probs[out + v] = e;
				sum += e;
			}
			for (int v = 0; v < V; v++) {
				a.probs[out + v] /= sum;
			}
		}
	}

	private double crossEntropy(int[] sequence, int n, Activations a) {
		double loss = 0.0;
		for (int t = 0; t < n; t++) {
			loss -= Math.log(Math.max(a.probs[t * V + sequence[t + 1]], 1e-300));
		}
		return loss / n;
	}

	/** Adds {@code scale * d(loss summed over the n positions)/d(param)} to every gradient. */
	private void backward(int[] tokens, int n, Activations a, double scale) {
		double[] dlogits = new double[n * V];
		for (int t = 0; t < n; t++) {
			int target = tokens[t + 1];
			for (int v = 0; v < V; v++) {
				double p = a.probs[t * V + v];
				dlogits[t * V + v] = (p - (v == target ? 1.0 : 0.0)) * scale;
			}
		}
		double[] dlnf = new double[n * C];
		matmulBackward(dlnf, wte.g, bout.g, dlogits, a.lnf, wte.w, n, C, V);
		double[] dresidual = new double[n * C];
		double[] last = L > 0 ? a.res3[L - 1] : a.encoded;
		layernormBackward(dresidual, lnfw.g, lnfb.g, dlnf, last, lnfw.w, a.lnfmean, a.lnfrstd, n);

		for (int l = L - 1; l >= 0; l--) {
			double[] residual = l == 0 ? a.encoded : a.res3[l - 1];
			// res3 = res2 + fcproj
			double[] dres2 = dresidual.clone();
			double[] dfchg = new double[n * F];
			matmulBackward(dfchg, fcprojw[l].g, fcprojb[l].g, dresidual, a.fchg[l], fcprojw[l].w, n, F, C);
			double[] dfch = new double[n * F];
			geluBackward(dfch, a.fch[l], dfchg);
			double[] dln2 = new double[n * C];
			matmulBackward(dln2, fcw[l].g, fcb[l].g, dfch, a.ln2[l], fcw[l].w, n, C, F);
			layernormBackward(dres2, ln2w[l].g, ln2b[l].g, dln2, a.res2[l], ln2w[l].w, a.ln2mean[l], a.ln2rstd[l], n);
			// res2 = residual + attproj
			double[] dinput = dres2.clone();
			double[] datty = new double[n * C];
			matmulBackward(datty, attprojw[l].g, attprojb[l].g, dres2, a.atty[l], attprojw[l].w, n, C, C);
			double[] dqkv = new double[n * 3 * C];
			attentionBackward(dqkv, datty, a.qkv[l], a.att[l], n);
			double[] dln1 = new double[n * C];
			matmulBackward(dln1, qkvw[l].g, qkvb[l].g, dqkv, a.ln1[l], qkvw[l].w, n, C, 3 * C);
			layernormBackward(dinput, ln1w[l].g, ln1b[l].g, dln1, residual, ln1w[l].w, a.ln1mean[l], a.ln1rstd[l], n);
			dresidual = dinput;
		}
		for (int t = 0; t < n; t++) {
			int tok = tokens[t];
			for (int c = 0; c < C; c++) {
				wte.g[tok * C + c] += dresidual[t * C + c];
				wpe.g[t * C + c] += dresidual[t * C + c];
			}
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
			out.writeUTF(token);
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
		if (version != FORMAT_VERSION) {
			throw new IOException("unsupported transformer checkpoint version " + version);
		}
		int c = in.readInt();
		int nh = in.readInt();
		int l = in.readInt();
		int t = in.readInt();
		TransformerModel model = new TransformerModel(settings.withShape(c, nh, l, t));
		model.trained_steps = in.readLong();
		int v = in.readInt();
		List<String> tokens = new ArrayList<>(v);
		for (int i = 0; i < v; i++) {
			tokens.add(in.readUTF());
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
}

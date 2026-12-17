package com.deepthought.llm.transformer;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.zip.GZIPInputStream;
import java.util.zip.GZIPOutputStream;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.deepthought.llm.DecodingSession;
import com.deepthought.llm.Distribution;
import com.deepthought.llm.LanguageModelEngine;

/**
 * Generates text with a {@link TransformerModel} trained on everything {@code /learn-llm} has
 *  seen.
 *
 * <h3>Learning</h3>
 * Each learn call grows the vocabulary with the text's new tokens, cuts the text into
 *  overlapping blocks of {@link #stride()}{@code  + block_size} tokens and runs a bounded
 *  number of AdamW steps. Every training window is a full {@code block_size + 1} tokens drawn
 *  at a random offset of a block. Batches mix the new blocks with a replay buffer of earlier
 *  ones (reservoir-sampled up to {@code replay_tokens}, so it stays a uniform sample of
 *  everything learned), which keeps new text from overwriting old.
 *
 * <h3>Validation</h3>
 * Once the replay buffer holds {@link #VALIDATION_AFTER} blocks, one new block in
 *  {@link #VALIDATION_SHARE} is held out instead of trained on, up to
 *  {@link #VALIDATION_BLOCKS}: only the part of it no other block repeats, so no held-out
 *  target is ever trained on. {@link #rehearse} measures the full-softmax loss on them every
 *  {@link #VALIDATION_INTERVAL} steps, keeps the best weights, stops once
 *  {@link #VALIDATION_PATIENCE} checks in a row fail to improve, and ends on the best weights,
 *  so extra rehearsal can't make held-out text less likely. The model, the replay buffer and
 *  the held-out blocks are checkpointed after every round.
 *
 * <h3>Concurrency</h3>
 * Training takes the write lock; a decoding session holds the read lock until it is closed, so
 *  a reply is generated from one consistent model even while another request waits to train.
 */
public class TransformerEngine implements LanguageModelEngine {
	private static final Logger log = LoggerFactory.getLogger(TransformerEngine.class);

	public static final String NAME = "transformer";
	public static final String MODEL_NAME = "llm";
	public static final int MAX_STEPS = 5000;
	public static final int MIN_AUTO_STEPS = 32;
	public static final int MAX_AUTO_STEPS = 256;
	public static final int ATTENTION_TOP = 5;
	private static final int CHECKPOINT_MAGIC = 0x44545446; // "DTTF"
	/** Marks the held-out section appended to the checkpoint; older checkpoints end before it. */
	private static final int VALIDATION_MAGIC = 0x44545456; // "DTTV"
	private static final double NEW_TEXT_SHARE = 0.75;

	/**
	 * Window start positions per block, for contexts up to 64 tokens; a block also carries the
	 *  next {@code block_size} tokens. See {@link #stride()}.
	 */
	static final int BLOCK_STRIDE = 256;
	/** Replay blocks needed before any text is held out, so a small corpus trains on everything. */
	static final int VALIDATION_AFTER = 16;
	/** One block in this many is held out once validation has started. */
	static final int VALIDATION_SHARE = 16;
	/** Held-out blocks kept (a reservoir, like the replay buffer). */
	static final int VALIDATION_BLOCKS = 32;
	/** Rehearsal steps between validation checks. */
	static final int VALIDATION_INTERVAL = 200;
	/** Validation checks in a row without improvement before rehearsal stops. */
	static final int VALIDATION_PATIENCE = 3;

	private final TransformerConfig config;
	private final TransformerCheckpointStore store;
	private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
	private final Random random;

	/** Written under the write lock; volatile so readers can skip the lock once it is set. */
	private volatile boolean loaded = false;
	private TransformerModel model;
	private final List<int[]> replay = new ArrayList<>();
	/** Tokens offered to the replay buffer over the model's lifetime (its own text, see {@link #ownLength}). */
	private long replay_seen = 0;
	/** Tokens of own text the replay buffer holds now. */
	private long replay_kept = 0;
	private final List<int[]> validation = new ArrayList<>();
	private long validation_seen = 0;

	public TransformerEngine(TransformerConfig config, TransformerCheckpointStore store) {
		this.config = config;
		this.store = store;
		this.random = new Random(config.getSeed() ^ 0x5DEECE66DL);
	}

	@Override
	public String name() {
		return NAME;
	}

	/**
	 * True once the model has taken at least one optimizer step.
	 *
	 * @throws TransformerUnavailableException if its checkpoint cannot be loaded
	 */
	@Override
	public boolean isReady() {
		load();
		lock.readLock().lock();
		try {
			return model != null && model.trainedSteps() > 0;
		} finally {
			lock.readLock().unlock();
		}
	}

	/**
	 * Adds {@code tokens}' new words to the vocabulary and trains on them.
	 *
	 * @param steps optimizer steps; {@code null} picks a budget proportional to the text
	 *        ({@link #MIN_AUTO_STEPS} to {@link #MAX_AUTO_STEPS}), 0 only grows the vocabulary
	 *        and stores the text for rehearsal
	 */
	public TrainingResult learn(List<String> tokens, Integer steps) {
		if (steps != null && (steps < 0 || steps > MAX_STEPS)) {
			throw new IllegalArgumentException("transformer_steps must be between 0 and " + MAX_STEPS);
		}
		lock.writeLock().lock();
		try {
			long started = System.currentTimeMillis();
			ensureLoaded();
			if (model == null) {
				model = new TransformerModel(config);
			}
			int new_tokens = model.addTokens(new LinkedHashSet<>(tokens));
			int[] ids = encode(tokens);
			List<int[]> fresh = new ArrayList<>();
			List<int[]> blocks = blocks(ids);
			for (int i = 0; i < blocks.size(); i++) {
				int[] block = blocks.get(i);
				int[] own = ownText(block, i == 0, i == blocks.size() - 1);
				int[] train = block;
				if (own.length >= 2 && shouldHoldOut()) {
					// the held-out set is a capped reservoir: whichever piece loses its place, the
					//  one evicted or this one (whole), is trained on instead of being lost
					int[] displaced = holdOut(own);
					train = displaced == own ? block : displaced;
				}
				if (train != null) {
					fresh.add(train);
					remember(train);
				}
			}
			// 16 steps per block_size new tokens, as when the budget counted fixed sequences
			int windows = Math.max(0, ids.length - 1 + model.blockSize() - 1) / model.blockSize();
			int budget = steps != null ? steps
					: Math.max(MIN_AUTO_STEPS, Math.min(MAX_AUTO_STEPS, 16 * windows));
			TrainingResult result = train(fresh, budget, new_tokens, started, false);
			save();
			return result;
		} finally {
			lock.writeLock().unlock();
		}
	}

	/**
	 * Runs up to {@code steps} more optimizer steps over the replay buffer alone. With held-out
	 *  text, stops early once its loss stops improving and ends on the best weights seen, which
	 *  may be the ones it started with.
	 */
	public TrainingResult rehearse(int steps) {
		if (steps < 1 || steps > MAX_STEPS) {
			throw new IllegalArgumentException("steps must be between 1 and " + MAX_STEPS);
		}
		lock.writeLock().lock();
		try {
			long started = System.currentTimeMillis();
			ensureLoaded();
			if (model == null || replay.isEmpty()) {
				throw new IllegalStateException("the transformer has nothing to rehearse; call /learn-llm first");
			}
			TrainingResult result = train(Collections.<int[]>emptyList(), steps, 0, started, true);
			save();
			return result;
		} finally {
			lock.writeLock().unlock();
		}
	}

	/** Copy of {@code token}'s embedding, or {@code null} when the transformer has never seen it. */
	public double[] embedding(String token) {
		load();
		lock.readLock().lock();
		try {
			return model == null ? null : model.embedding(token);
		} finally {
			lock.readLock().unlock();
		}
	}

	private TrainingResult train(List<int[]> fresh, int steps, int new_tokens, long started, boolean validate) {
		Double first = null;
		Double last = null;
		int ran = 0;
		boolean stopped_early = false;
		List<int[]> held_out = validate ? validationWindows() : Collections.<int[]>emptyList();
		Double best = held_out.isEmpty() ? null : model.exactLoss(held_out);
		double[][] best_weights = best == null ? null : model.copyWeights();
		int since_best = 0;
		List<int[]> last_batch = null;
		boolean last_exact = false;
		if (!fresh.isEmpty() || !replay.isEmpty()) {
			for (int s = 0; s < steps; s++) {
				List<int[]> batch = new ArrayList<>(config.getBatchSize());
				for (int b = 0; b < config.getBatchSize(); b++) {
					boolean from_fresh = !fresh.isEmpty() && (replay.isEmpty() || random.nextDouble() < NEW_TEXT_SHARE);
					List<int[]> pool = from_fresh ? fresh : replay;
					batch.add(randomWindow(pool.get(random.nextInt(pool.size()))));
				}
				// a sampled-softmax step's own loss covers only the candidates and reads low, so the
				//  reported first and last losses are measured with the full softmax instead
				boolean exact = model.mayUseSampledSoftmax() && (s == 0 || s == steps - 1);
				double measured = exact ? model.exactLoss(batch) : Double.NaN;
				double loss = model.trainStep(batch);
				if (exact) {
					loss = measured;
				}
				if (first == null) {
					first = loss;
				}
				last = loss;
				last_batch = batch;
				last_exact = exact || !model.mayUseSampledSoftmax();
				ran++;
				if (best != null && ran % VALIDATION_INTERVAL == 0) {
					double held = model.exactLoss(held_out);
					if (held < best) {
						best = held;
						best_weights = model.copyWeights();
						since_best = 0;
					} else if (++since_best >= VALIDATION_PATIENCE) {
						stopped_early = s < steps - 1;
						break;
					}
				}
			}
		}
		if (!last_exact && last_batch != null) {
			// stopped early on a sampled step: report its batch on the same full-softmax scale as
			//  initial_loss (measured after the step, before any rollback, as nearly as possible)
			last = model.exactLoss(last_batch);
		}
		if (best_weights != null) {
			// the last stretch (after the last check, or a worse run since the best) is discarded
			double held = model.exactLoss(held_out);
			if (held < best) {
				best = held;
			} else {
				model.setWeights(best_weights);
			}
		}
		long millis = System.currentTimeMillis() - started;
		log.debug("transformer trained {} steps in {} ms, loss {} -> {}, held-out {}{}", ran, millis, first, last, best,
				stopped_early ? " (stopped early)" : "");
		return new TrainingResult(ran, first, last, model.vocabSize(), new_tokens, model.parameterCount(),
				model.trainedSteps(), replayTokens(), best, stopped_early, millis);
	}

	/**
	 * A window of up to {@code block_size + 1} tokens starting at a random one of the block's
	 *  first {@link #stride()} positions. Positions are absolute and a prompt always starts
	 *  at position 0, so every phrase must also be seen at the start of the context: training
	 *  only on windows that start where the text was cut would teach "the dog" only at the
	 *  position it happened to occupy. Blocks overlap by {@code block_size} tokens, so the
	 *  window is full length everywhere but at the end of the text.
	 */
	int[] randomWindow(int[] block) {
		int start = random.nextInt(Math.max(1, Math.min(stride(), block.length - 1)));
		int end = Math.min(block.length, start + model.blockSize() + 1);
		return start == 0 && end == block.length ? block : java.util.Arrays.copyOfRange(block, start, end);
	}

	/**
	 * The part of a block shared with no other block. Blocks of one text overlap by
	 *  {@code block_size} tokens: all but the text's first block begin with the previous block's
	 *  last {@code block_size} tokens, and all but its last run that far into the next block. Texts
	 *  learned separately share nothing, so a whole short text is its own text. Only this part is
	 *  held out, which keeps every held-out target out of training.
	 */
	private int[] ownText(int[] block, boolean first_of_text, boolean last_of_text) {
		int from = first_of_text ? 0 : model.blockSize();
		int to = last_of_text ? block.length : Math.min(stride(), block.length);
		return from >= to ? new int[0] : java.util.Arrays.copyOfRange(block, from, to);
	}

	/**
	 * Fixed windows over the held-out text, so the same text is measured at every check: one at
	 *  the start of each held-out piece and, when two windows fit without overlapping, one at its
	 *  end, so no target is counted twice.
	 *  Held-out pieces are only text no training block contains (see {@link #ownText}).
	 */
	List<int[]> validationWindows() {
		List<int[]> windows = new ArrayList<>();
		int length = model.blockSize() + 1;
		for (int[] held : validation) {
			if (held.length < 2) {
				continue;
			}
			windows.add(java.util.Arrays.copyOfRange(held, 0, Math.min(length, held.length)));
			if (held.length >= 2 * length) {
				windows.add(java.util.Arrays.copyOfRange(held, held.length - length, held.length));
			}
		}
		return windows;
	}

	/**
	 * Tokens between block starts: {@link #BLOCK_STRIDE}, or four times the context when that is
	 *  longer. A held-out block's own text runs from {@code block_size} to the stride (the rest is
	 *  shared with its neighbours, which may be trained on), so the stride must leave room there
	 *  for two full validation windows; {@code 4 × block_size} leaves {@code 3 × block_size}. The
	 *  model's context is fixed for its lifetime, so so is its stride.
	 */
	int stride() {
		return Math.max(BLOCK_STRIDE, 4 * model.blockSize());
	}

	/** Whether the next new block is held out for validation instead of trained on. */
	private boolean shouldHoldOut() {
		return config.getReplayTokens() > 0 && replay.size() >= VALIDATION_AFTER
				&& random.nextInt(VALIDATION_SHARE) == 0;
	}

	private int replayTokens() {
		return (int) replay_kept;
	}

	/** Tokens of text a block adds: its overlap with the next block is that block's text. */
	private int ownLength(int[] block) {
		return Math.min(stride(), block.length);
	}

	/**
	 * Keeps {@code block} for rehearsal within the {@code replay_tokens} budget, counted in
	 *  tokens rather than blocks, since a short text is a short block. Until the budget is
	 *  reached everything is kept. After that a block is admitted with probability
	 *  {@code budget / tokens seen}, the share of all text the budget can hold, and evicts
	 *  randomly chosen blocks until it fits. Every token learned so far then has about the same
	 *  chance of being in the buffer. A block larger than the whole budget is kept only when the
	 *  buffer is otherwise empty.
	 */
	private void remember(int[] block) {
		int budget = config.getReplayTokens();
		if (budget == 0) {
			return;
		}
		int length = ownLength(block);
		replay_seen += length;
		if (replay_kept + length > budget) {
			if (random.nextDouble() * replay_seen >= budget) {
				return;
			}
			while (!replay.isEmpty() && replay_kept + length > budget) {
				evictRandomBlock();
			}
		}
		replay.add(block);
		replay_kept += length;
	}

	/** Removes a uniformly chosen block in constant time (order doesn't matter). */
	private void evictRandomBlock() {
		int i = random.nextInt(replay.size());
		int last = replay.size() - 1;
		replay_kept -= ownLength(replay.get(i));
		replay.set(i, replay.get(last));
		replay.remove(last);
	}

	private int[] encode(List<String> tokens) {
		int[] ids = new int[tokens.size()];
		int n = 0;
		for (String token : tokens) {
			int id = model.idOf(token);
			if (id >= 0) {
				ids[n++] = id;
			}
		}
		return java.util.Arrays.copyOf(ids, n);
	}

	/**
	 * Cuts {@code ids} into blocks starting every {@link #stride()} tokens, each running
	 *  {@code block_size} tokens past the next block's start so that a window may start at any
	 *  of its own positions and still be full length.
	 */
	private List<int[]> blocks(int[] ids) {
		List<int[]> blocks = new ArrayList<>();
		int stride = stride();
		for (int start = 0; start + 1 < ids.length; start += stride) {
			int end = Math.min(ids.length, start + stride + model.blockSize());
			blocks.add(java.util.Arrays.copyOfRange(ids, start, end));
		}
		return blocks;
	}

	/**
	 * Offers held-out text to the validation reservoir ({@link #VALIDATION_BLOCKS} pieces, each
	 *  kept with equal probability). Returns the piece that didn't make it, the one evicted or
	 *  {@code piece} itself, so the caller can train on it; {@code null} when nothing was
	 *  displaced.
	 */
	private int[] holdOut(int[] piece) {
		validation_seen++;
		if (validation.size() < VALIDATION_BLOCKS) {
			validation.add(piece);
			return null;
		}
		long slot = (long) (random.nextDouble() * validation_seen);
		if (slot < VALIDATION_BLOCKS) {
			return validation.set((int) slot, piece);
		}
		return piece;
	}

	// ------------------------------------------------------------------ decoding

	/**
	 * @throws IllegalStateException if the transformer has not been trained yet
	 * @throws TransformerUnavailableException if its checkpoint cannot be loaded
	 */
	@Override
	public DecodingSession open(List<String> prompt, int context_window) {
		load();  // the read lock below can't upgrade to load the checkpoint itself
		lock.readLock().lock();
		try {
			if (model == null || model.trainedSteps() == 0) {
				throw new IllegalStateException("the transformer has not been trained yet; call /learn-llm first");
			}
			return new Session(prompt);
		} catch (Throwable e) {
			// an Error here (say, OutOfMemoryError allocating the KV cache) would otherwise leave
			//  the read lock held forever and block every later training call
			lock.readLock().unlock();
			throw e;
		}
	}

	/**
	 * Decodes with a KV cache: each token costs one position's worth of work rather than a
	 *  forward pass over the whole window.
	 *
	 * Positions are absolute, so once the window is full, adding a token shifts every position
	 *  and invalidates the cache. Re-priming on every token past {@code block_size} would cost
	 *  as much as having no cache. Instead, when the cache is full the session re-primes it from
	 *  the last {@code block_size + 1 - slide} tokens, then extends one token at a time until
	 *  it fills again. Every prediction still sees at least {@code block_size + 1 - slide}
	 *  tokens, and priming is amortized over {@code slide} tokens. With {@code slide = 1}
	 *  every prediction sees exactly the last {@code block_size} tokens, as uncached decoding
	 *  does.
	 */
	private final class Session implements DecodingSession {
		private final List<String> unknown = new ArrayList<>();
		private final List<Integer> ids = new ArrayList<>();
		private final TransformerModel.KVCache cache = model.newCache();
		private final int slide = cacheSlide();
		/** Ids appended since the last {@link #next()}, not yet in the cache. */
		private final List<Integer> pending = new ArrayList<>();
		private boolean primed = false;
		private boolean closed = false;
		private double[] last_attention;

		Session(List<String> prompt) {
			LinkedHashSet<String> missing = new LinkedHashSet<>();
			for (String token : prompt) {
				int id = model.idOf(token);
				if (id < 0) {
					missing.add(token);
				} else {
					ids.add(id);
				}
			}
			unknown.addAll(missing);
		}

		@Override
		public List<String> unknownTokens() {
			return unknown;
		}

		@Override
		public boolean hasContext() {
			return !ids.isEmpty();
		}

		@Override
		public Distribution next() {
			double[] probs = null;
			if (!primed) {
				probs = model.prime(cache, tail(ids.size()));
				primed = true;
				pending.clear();
			}
			for (int id : pending) {
				if (cache.isFull()) {
					// the re-primed tail already ends with every pending id
					probs = model.prime(cache, tail(model.blockSize() + 1 - slide));
					break;
				}
				probs = model.extend(cache, id);
			}
			pending.clear();
			if (probs == null) {
				throw new IllegalStateException("next() called twice without append()");
			}
			last_attention = cache.attention();
			// the read lock held by this session keeps the vocabulary from growing meanwhile
			return Distribution.over(model.vocabulary(), probs, model::idOf);
		}

		@Override
		public List<Map<String, Object>> attention() {
			if (last_attention == null) {
				return null;
			}
			int offset = ids.size() - last_attention.length;
			List<Integer> order = new ArrayList<>();
			for (int i = 0; i < last_attention.length; i++) {
				order.add(i);
			}
			order.sort((a, b) -> Double.compare(last_attention[b], last_attention[a]));
			List<Map<String, Object>> top = new ArrayList<>();
			for (int i : order.subList(0, Math.min(ATTENTION_TOP, order.size()))) {
				Map<String, Object> entry = new LinkedHashMap<>();
				entry.put("token", model.tokenOf(ids.get(offset + i)));
				entry.put("position", offset + i);
				entry.put("weight", last_attention[i]);
				top.add(entry);
			}
			return top;
		}

		@Override
		public void append(String token) {
			int id = model.idOf(token);
			if (id < 0) {
				throw new IllegalArgumentException("token '" + token + "' is not in the transformer's vocabulary");
			}
			ids.add(id);
			pending.add(id);
		}

		/** The last {@code count} ids, or all of them if there are fewer. */
		private int[] tail(int count) {
			int start = Math.max(0, ids.size() - count);
			int[] window = new int[ids.size() - start];
			for (int i = 0; i < window.length; i++) {
				window[i] = ids.get(start + i);
			}
			return window;
		}

		@Override
		public void close() {
			if (!closed) {
				closed = true;
				lock.readLock().unlock();
			}
		}
	}

	/**
	 * KV-cache slide for the current model. Taken from the model's own config: a restored
	 *  checkpoint keeps its block size, which may differ from the configured one that the
	 *  default slide would otherwise be derived from. Caller holds a lock.
	 */
	int cacheSlide() {
		return Math.min(model.config().effectiveCacheSlide(), model.blockSize());
	}

	/** The live model, for tests in this package. */
	TransformerModel model() {
		return model;
	}

	// ------------------------------------------------------------------ persistence

	/**
	 * Loads the checkpoint unless that has already happened. Only the first call takes the
	 *  write lock: read-only callers (readiness checks, decoding sessions, embeddings) must not
	 *  queue behind sessions that hold the read lock for a whole reply.
	 */
	private void load() {
		if (loaded) {
			return;
		}
		lock.writeLock().lock();
		try {
			ensureLoaded();
		} finally {
			lock.writeLock().unlock();
		}
	}

	/** Loads the checkpoint once, lazily, so the application starts even while the store is down. Caller holds the write lock. */
	private void ensureLoaded() {
		if (loaded) {
			return;
		}
		byte[] checkpoint;
		try {
			checkpoint = store.load(MODEL_NAME);
		} catch (RuntimeException e) {
			throw new TransformerUnavailableException("the transformer checkpoint store is unavailable", e);
		}
		if (checkpoint != null) {
			try {
				restore(checkpoint);
			} catch (IOException | RuntimeException e) {
				// leave model and replay untouched: a later save must not overwrite a checkpoint
				//  that only this version failed to read
				model = null;
				replay.clear();
				replay_seen = 0;
				replay_kept = 0;
				validation.clear();
				validation_seen = 0;
				throw new TransformerUnavailableException("could not read the transformer checkpoint", e);
			}
			log.info("loaded transformer checkpoint: {} tokens, {} parameters, {} steps",
					model.vocabSize(), model.parameterCount(), model.trainedSteps());
		}
		loaded = true;
	}

	private void save() {
		try {
			store.save(MODEL_NAME, checkpoint());
		} catch (IOException e) {
			throw new UncheckedIOException("could not write the transformer checkpoint", e);
		}
	}

	byte[] checkpoint() throws IOException {
		ByteArrayOutputStream bytes = new ByteArrayOutputStream();
		try (DataOutputStream out = new DataOutputStream(new GZIPOutputStream(bytes))) {
			out.writeInt(CHECKPOINT_MAGIC);
			model.write(out);
			out.writeLong(replay_seen);
			writeBlocks(out, replay);
			out.writeInt(VALIDATION_MAGIC);
			out.writeLong(validation_seen);
			writeBlocks(out, validation);
		}
		return bytes.toByteArray();
	}

	private void restore(byte[] checkpoint) throws IOException {
		try (DataInputStream in = new DataInputStream(new GZIPInputStream(new ByteArrayInputStream(checkpoint)))) {
			if (in.readInt() != CHECKPOINT_MAGIC) {
				throw new IOException("not a transformer checkpoint");
			}
			TransformerModel restored = TransformerModel.read(in, config);
			long seen = in.readLong();
			List<int[]> blocks = readBlocks(in);
			// checkpoints written before held-out text existed end here
			long held_seen = 0;
			List<int[]> held = new ArrayList<>();
			int marker;
			try {
				marker = in.readInt();
			} catch (java.io.EOFException e) {
				marker = 0;
			}
			if (marker == VALIDATION_MAGIC) {
				held_seen = in.readLong();
				held = readBlocks(in);
			} else if (marker != 0) {
				throw new IOException("unexpected data after the replay buffer");
			}
			model = restored;
			replay.clear();
			replay.addAll(blocks);
			replay_kept = 0;
			for (int[] block : replay) {
				replay_kept += ownLength(block);
			}
			// checkpoints written before the budget was in tokens counted blocks here
			replay_seen = Math.max(seen, replay_kept);
			validation.clear();
			validation.addAll(held);
			validation_seen = held_seen;
			fitReplayToCapacity();
		}
	}

	/**
	 * Shrinks a restored replay buffer to the configured token budget, which may have been
	 *  lowered since the checkpoint was saved, by evicting random blocks; a random subsample of
	 *  a near-uniform sample is still near-uniform. Like {@link #remember}, it keeps a lone block
	 *  that is larger than the whole budget.
	 */
	private void fitReplayToCapacity() {
		int budget = config.getReplayTokens();
		if (budget == 0) {
			replay.clear();
			replay_kept = 0;
			return;
		}
		// as in remember(): one block may exceed a budget smaller than a block, rather than
		//  leaving nothing to rehearse
		while (replay.size() > 1 && replay_kept > budget) {
			evictRandomBlock();
		}
	}

	/** Blocks in the replay buffer, for tests in this package. */
	List<int[]> replay() {
		return Collections.unmodifiableList(replay);
	}

	/** Full-softmax loss on the held-out windows, or {@code null} with none; for tests in this package. */
	Double validationLoss() {
		List<int[]> windows = validationWindows();
		return windows.isEmpty() ? null : model.exactLoss(windows);
	}

	/** Held-out blocks, for tests in this package. */
	List<int[]> validation() {
		return Collections.unmodifiableList(validation);
	}

	private static void writeBlocks(DataOutputStream out, List<int[]> blocks) throws IOException {
		out.writeInt(blocks.size());
		for (int[] block : blocks) {
			out.writeInt(block.length);
			for (int id : block) {
				out.writeInt(id);
			}
		}
	}

	private List<int[]> readBlocks(DataInputStream in) throws IOException {
		int count = in.readInt();
		if (count < 0 || count > 10_000_000) {
			throw new IOException("checkpoint block count " + count + " is out of range");
		}
		List<int[]> blocks = new ArrayList<>(Math.min(count, 1 << 16));
		for (int i = 0; i < count; i++) {
			int length = in.readInt();
			if (length < 0 || length > 1 << 20) {
				throw new IOException("checkpoint block length " + length + " is out of range");
			}
			int[] block = new int[length];
			for (int j = 0; j < length; j++) {
				block[j] = in.readInt();
			}
			blocks.add(block);
		}
		return blocks;
	}
}

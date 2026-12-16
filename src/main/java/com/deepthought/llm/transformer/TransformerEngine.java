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
 *  {@code block_size + 1} token sequences and runs a bounded number of AdamW steps. Batches mix
 *  the new sequences with a replay buffer of earlier ones (reservoir-sampled, so it stays a
 *  uniform sample of everything learned), which keeps new text from overwriting old. The model
 *  and the replay buffer are checkpointed after every round.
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
	private static final double NEW_TEXT_SHARE = 0.75;

	private final TransformerConfig config;
	private final TransformerCheckpointStore store;
	private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
	private final Random random;

	/** Written under the write lock; volatile so readers can skip the lock once it is set. */
	private volatile boolean loaded = false;
	private TransformerModel model;
	private final List<int[]> replay = new ArrayList<>();
	private long replay_seen = 0;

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
			List<int[]> sequences = sequences(encode(tokens));
			for (int[] sequence : sequences) {
				remember(sequence);
			}
			int budget = steps != null ? steps
					: Math.max(MIN_AUTO_STEPS, Math.min(MAX_AUTO_STEPS, 16 * sequences.size()));
			TrainingResult result = train(sequences, budget, new_tokens, started);
			save();
			return result;
		} finally {
			lock.writeLock().unlock();
		}
	}

	/** Runs {@code steps} more optimizer steps over the replay buffer alone. */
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
			TrainingResult result = train(Collections.<int[]>emptyList(), steps, 0, started);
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

	private TrainingResult train(List<int[]> fresh, int steps, int new_tokens, long started) {
		Double first = null;
		Double last = null;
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
			}
		}
		int ran = first == null ? 0 : steps;
		long millis = System.currentTimeMillis() - started;
		log.debug("transformer trained {} steps in {} ms, loss {} -> {}", ran, millis, first, last);
		return new TrainingResult(ran, first, last, model.vocabSize(), new_tokens, model.parameterCount(),
				model.trainedSteps(), replay.size(), millis);
	}

	/**
	 * A suffix of {@code sequence} starting at a random position. Positions are absolute, and a
	 *  prompt always starts at position 0, so each phrase must also be seen at the start of the
	 *  context: training only on whole sequences would teach "the dog" only at the position it
	 *  happened to occupy, and a prompt starting with it would be continued as if it were the
	 *  text's opening words.
	 */
	private int[] randomWindow(int[] sequence) {
		int start = random.nextInt(sequence.length - 1);
		return start == 0 ? sequence : java.util.Arrays.copyOfRange(sequence, start, sequence.length);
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
	 * Cuts {@code ids} into sequences of {@code block_size + 1}, each starting where the last
	 *  one's final prediction ended, so every adjacent pair is a training target exactly once.
	 */
	private List<int[]> sequences(int[] ids) {
		List<int[]> sequences = new ArrayList<>();
		int length = model.blockSize() + 1;
		for (int start = 0; start + 1 < ids.length; start += length - 1) {
			int end = Math.min(ids.length, start + length);
			sequences.add(java.util.Arrays.copyOfRange(ids, start, end));
		}
		return sequences;
	}

	/** Reservoir sampling: after {@code k} sequences, each is retained with equal probability. */
	private void remember(int[] sequence) {
		int capacity = config.getReplayCapacity();
		if (capacity == 0) {
			return;
		}
		replay_seen++;
		if (replay.size() < capacity) {
			replay.add(sequence);
		} else {
			long slot = (long) (random.nextDouble() * replay_seen);
			if (slot < capacity) {
				replay.set((int) slot, sequence);
			}
		}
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
			out.writeInt(replay.size());
			for (int[] sequence : replay) {
				out.writeInt(sequence.length);
				for (int id : sequence) {
					out.writeInt(id);
				}
			}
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
			int count = in.readInt();
			List<int[]> sequences = new ArrayList<>(count);
			for (int i = 0; i < count; i++) {
				int[] sequence = new int[in.readInt()];
				for (int j = 0; j < sequence.length; j++) {
					sequence[j] = in.readInt();
				}
				sequences.add(sequence);
			}
			model = restored;
			replay.clear();
			replay.addAll(sequences);
			replay_seen = seen;
			fitReplayToCapacity();
		}
	}

	/**
	 * Shrinks a restored replay buffer to the configured capacity, which may have been lowered
	 *  since the checkpoint was saved. {@link #remember} only replaces slots below the capacity,
	 *  so anything past it would otherwise stay forever. A uniform subsample of a reservoir
	 *  sample is still a uniform sample of everything seen.
	 */
	private void fitReplayToCapacity() {
		int capacity = config.getReplayCapacity();
		if (replay.size() <= capacity) {
			return;
		}
		Collections.shuffle(replay, random);
		replay.subList(capacity, replay.size()).clear();
	}

	/** Sequences in the replay buffer, for tests in this package. */
	List<int[]> replay() {
		return Collections.unmodifiableList(replay);
	}
}

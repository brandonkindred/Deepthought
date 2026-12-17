package com.deepthought.llm.transformer;

/**
 * Shape and training hyperparameters of the decoder-only transformer. The shape fields
 *  ({@code d_model}, {@code heads}, {@code layers}, {@code block_size}) are fixed once a model
 *  has been trained: a saved checkpoint keeps the shape it was trained with, whatever the
 *  current configuration says. The vocabulary is the one dimension that grows.
 */
public final class TransformerConfig {

	/** About a million tokens: 4.7 MB in memory, 1.7 MB in the gzipped checkpoint when full. */
	public static final int DEFAULT_REPLAY_TOKENS = 1 << 20;

	private final int d_model;
	private final int heads;
	private final int layers;
	private final int block_size;
	private final double learning_rate;
	private final int batch_size;
	private final int max_vocab;
	private final int replay_tokens;
	private final long seed;
	private final int threads;
	private final int cache_slide;
	private final int sampled_softmax;

	/** Uses every core for training. */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_tokens, long seed) {
		this(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab, replay_tokens, seed, 0);
	}

	/** Default KV-cache slide ({@code block_size / 4}). */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_tokens, long seed, int threads) {
		this(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab, replay_tokens, seed,
				threads, 0);
	}

	/** Full softmax in training. */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_tokens, long seed, int threads, int cache_slide) {
		this(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab, replay_tokens, seed,
				threads, cache_slide, 0);
	}

	/**
	 * @param replay_tokens tokens of learned text kept for rehearsal (a uniform sample once more
	 *        has been learned); 0 keeps none
	 * @param threads compute threads: training uses at most one per batch sequence, decoding
	 *        splits a large output layer among them; 0 means one per core, 1 keeps decoding on
	 *        the calling thread
	 * @param cache_slide positions the KV cache gives up each time it fills during generation;
	 *        1 reproduces uncached output exactly, larger is faster with a slightly shorter
	 *        context; 0 means {@code block_size / 4}
	 * @param sampled_softmax randomly drawn words each training step scores in addition to the
	 *        batch's targets, instead of the whole vocabulary; 0 trains with the full softmax.
	 *        Generation always uses the full softmax.
	 */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_tokens, long seed, int threads, int cache_slide,
			int sampled_softmax) {
		if (d_model < 1 || heads < 1 || d_model % heads != 0) {
			throw new IllegalArgumentException("d_model must be a positive multiple of heads");
		}
		if (layers < 1 || block_size < 2) {
			throw new IllegalArgumentException("layers must be >= 1 and block_size >= 2");
		}
		if (learning_rate <= 0.0 || batch_size < 1 || max_vocab < 1 || replay_tokens < 0) {
			throw new IllegalArgumentException("learning_rate, batch_size and max_vocab must be positive");
		}
		if (threads < 0) {
			throw new IllegalArgumentException("threads cannot be negative (0 means one per core)");
		}
		if (cache_slide < 0 || cache_slide > block_size) {
			throw new IllegalArgumentException("cache_slide must be between 0 and block_size");
		}
		if (sampled_softmax < 0) {
			throw new IllegalArgumentException("sampled_softmax cannot be negative (0 means full softmax)");
		}
		this.threads = threads;
		this.cache_slide = cache_slide;
		this.sampled_softmax = sampled_softmax;
		this.d_model = d_model;
		this.heads = heads;
		this.layers = layers;
		this.block_size = block_size;
		this.learning_rate = learning_rate;
		this.batch_size = batch_size;
		this.max_vocab = max_vocab;
		this.replay_tokens = replay_tokens;
		this.seed = seed;
	}

	/**
	 * 64-wide, 4 heads, 2 layers, 32-token context: trains on a laptop CPU in seconds. Training
	 *  samples 1024 negatives per step once the vocabulary is large enough for that to pay off.
	 */
	public static TransformerConfig defaults() {
		return new TransformerConfig(64, 4, 2, 32, 3e-3, 8, 50_000, DEFAULT_REPLAY_TOKENS, 1234L, 0, 0, 1024);
	}

	/** Same hyperparameters with another shape; used when a checkpoint dictates the shape. */
	TransformerConfig withShape(int d_model, int heads, int layers, int block_size) {
		return new TransformerConfig(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab,
				replay_tokens, seed, threads, cache_slide == 0 || cache_slide <= block_size ? cache_slide : 0,
				sampled_softmax);
	}

	public int getDModel() { return d_model; }
	public int getHeads() { return heads; }
	public int getLayers() { return layers; }
	public int getBlockSize() { return block_size; }
	public double getLearningRate() { return learning_rate; }
	public int getBatchSize() { return batch_size; }
	public int getMaxVocab() { return max_vocab; }
	public int getReplayTokens() { return replay_tokens; }
	public long getSeed() { return seed; }
	public int getThreads() { return threads; }
	public int getCacheSlide() { return cache_slide; }
	public int getSampledSoftmax() { return sampled_softmax; }

	/** Same settings, with {@code sampled_softmax} negatives per training step. */
	public TransformerConfig withSampledSoftmax(int negatives) {
		return new TransformerConfig(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab,
				replay_tokens, seed, threads, cache_slide, negatives);
	}

	/** The slide actually used: {@code cache_slide}, or {@code block_size / 4} (at least 1) when 0. */
	public int effectiveCacheSlide() {
		return cache_slide > 0 ? cache_slide : Math.max(1, block_size / 4);
	}
}

package com.deepthought.llm.transformer;

/**
 * Shape and training hyperparameters of the decoder-only transformer. The shape fields
 *  ({@code d_model}, {@code heads}, {@code layers}, {@code block_size}) are fixed once a model
 *  has been trained: a saved checkpoint keeps the shape it was trained with, whatever the
 *  current configuration says. The vocabulary is the one dimension that grows.
 */
public final class TransformerConfig {

	private final int d_model;
	private final int heads;
	private final int layers;
	private final int block_size;
	private final double learning_rate;
	private final int batch_size;
	private final int max_vocab;
	private final int replay_capacity;
	private final long seed;
	private final int threads;

	/** Uses every core for training. */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_capacity, long seed) {
		this(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab, replay_capacity, seed, 0);
	}

	/**
	 * @param threads training threads per step, at most one per batch sequence; 0 means one per
	 *        core
	 */
	public TransformerConfig(int d_model, int heads, int layers, int block_size, double learning_rate,
			int batch_size, int max_vocab, int replay_capacity, long seed, int threads) {
		if (d_model < 1 || heads < 1 || d_model % heads != 0) {
			throw new IllegalArgumentException("d_model must be a positive multiple of heads");
		}
		if (layers < 1 || block_size < 2) {
			throw new IllegalArgumentException("layers must be >= 1 and block_size >= 2");
		}
		if (learning_rate <= 0.0 || batch_size < 1 || max_vocab < 1 || replay_capacity < 0) {
			throw new IllegalArgumentException("learning_rate, batch_size and max_vocab must be positive");
		}
		if (threads < 0) {
			throw new IllegalArgumentException("threads cannot be negative (0 means one per core)");
		}
		this.threads = threads;
		this.d_model = d_model;
		this.heads = heads;
		this.layers = layers;
		this.block_size = block_size;
		this.learning_rate = learning_rate;
		this.batch_size = batch_size;
		this.max_vocab = max_vocab;
		this.replay_capacity = replay_capacity;
		this.seed = seed;
	}

	/** 64-wide, 4 heads, 2 layers, 32-token context: trains on a laptop CPU in seconds. */
	public static TransformerConfig defaults() {
		return new TransformerConfig(64, 4, 2, 32, 3e-3, 8, 50_000, 1024, 1234L);
	}

	/** Same hyperparameters with another shape; used when a checkpoint dictates the shape. */
	TransformerConfig withShape(int d_model, int heads, int layers, int block_size) {
		return new TransformerConfig(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab,
				replay_capacity, seed, threads);
	}

	public int getDModel() { return d_model; }
	public int getHeads() { return heads; }
	public int getLayers() { return layers; }
	public int getBlockSize() { return block_size; }
	public double getLearningRate() { return learning_rate; }
	public int getBatchSize() { return batch_size; }
	public int getMaxVocab() { return max_vocab; }
	public int getReplayCapacity() { return replay_capacity; }
	public long getSeed() { return seed; }
	public int getThreads() { return threads; }
}

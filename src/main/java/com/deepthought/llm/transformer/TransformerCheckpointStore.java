package com.deepthought.llm.transformer;

/**
 * Durable home of a trained transformer. A checkpoint is an opaque blob written by
 *  {@link TransformerEngine}; the store only keeps the latest one per model name.
 */
public interface TransformerCheckpointStore {

	/** The latest checkpoint saved under {@code name}, or {@code null} if there is none. */
	byte[] load(String name);

	/** Replaces the checkpoint saved under {@code name}. */
	void save(String name, byte[] checkpoint);
}

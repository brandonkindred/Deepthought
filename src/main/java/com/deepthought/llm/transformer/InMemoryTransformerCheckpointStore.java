package com.deepthought.llm.transformer;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Keeps checkpoints in memory: for tests, or when the model need not survive a restart. */
public class InMemoryTransformerCheckpointStore implements TransformerCheckpointStore {

	private final Map<String, byte[]> checkpoints = new ConcurrentHashMap<>();
	private volatile int saves = 0;

	@Override
	public byte[] load(String name) {
		byte[] checkpoint = checkpoints.get(name);
		return checkpoint == null ? null : checkpoint.clone();
	}

	@Override
	public void save(String name, byte[] checkpoint) {
		checkpoints.put(name, checkpoint.clone());
		saves++;
	}

	/** How many times {@link #save} was called. */
	public int saves() {
		return saves;
	}
}

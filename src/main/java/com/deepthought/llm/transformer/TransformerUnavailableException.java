package com.deepthought.llm.transformer;

/**
 * The transformer's checkpoint could not be loaded: the store is unreachable, or the bytes in
 *  it are not a checkpoint this version can read. Nothing is overwritten; the load is retried on
 *  the next call, so the transformer comes back once the store does. {@code engine=auto} chats
 *  fall back to the graph engine meanwhile.
 */
public class TransformerUnavailableException extends RuntimeException {

	private static final long serialVersionUID = 1L;

	public TransformerUnavailableException(String message, Throwable cause) {
		super(message, cause);
	}
}

package com.deepthought.llm;

import java.util.List;
import java.util.Map;

/** One generation in progress: the engine's view of the context, extended one token at a time. */
public interface DecodingSession extends AutoCloseable {

	/** Prompt tokens the engine has never learned, in order of first appearance; they contribute nothing. */
	List<String> unknownTokens();

	/** False when no prompt token is known, so there is nothing to condition on. */
	boolean hasContext();

	/**
	 * Distribution over the next token, summing to one, before any repetition penalty or
	 *  sampling. {@link Distribution#isEmpty() Empty} when the engine has no continuation. The
	 *  caller may modify it; it is only valid until the next {@link #append}.
	 */
	Distribution next();

	/**
	 * Which context tokens the last {@link #next()} drew on, strongest first, as
	 *  {@code {token, position, weight}} maps; {@code null} when the engine has no such notion.
	 */
	List<Map<String, Object>> attention();

	/** Appends the token chosen after the last {@link #next()}. */
	void append(String token);

	@Override
	void close();
}

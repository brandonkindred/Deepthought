package com.deepthought.llm;

import java.util.List;

/**
 * Something that can predict the next token from a context. {@link GraphLanguageModelService}
 *  owns everything engine-independent: validation, sampling ({@code temperature},
 *  {@code top_k}), the repetition penalty, stop conditions and the response format. An engine
 *  only turns a context into a next-token distribution.
 *
 * Two engines exist:
 * <ul>
 * <li>{@link GraphEngine}: votes from {@code PRECEDES} edge counts. Learns instantly,
 *  explains every prediction with raw counts, but can't generalize past what it has seen.</li>
 * <li>{@link com.deepthought.llm.transformer.TransformerEngine}: a decoder-only transformer
 *  trained on the same text. Attends over a longer context and generalizes, at the cost of
 *  gradient steps when learning.</li>
 * </ul>
 */
public interface LanguageModelEngine {

	/** Name used in requests and responses, e.g. {@code graph} or {@code transformer}. */
	String name();

	/** Whether the engine can answer a prompt yet (a transformer must be trained first). */
	boolean isReady();

	/**
	 * Starts generating after {@code prompt}. The session must be closed; engines may hold a
	 *  lock or a model snapshot for its lifetime.
	 *
	 * @param context_window how many trailing tokens the engine should consider, where it
	 *        supports a limit
	 */
	DecodingSession open(List<String> prompt, int context_window);
}

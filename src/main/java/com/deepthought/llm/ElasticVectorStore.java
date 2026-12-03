package com.deepthought.llm;

import java.util.Collection;
import java.util.List;
import java.util.Map;

/**
 * Persistence for the graph language model: {@code Token} nodes that carry a stable
 *  {@code vector_index}, and {@code PRECEDES} edges that carry vector data between tokens
 *  that occurred near each other. Tokens that never co-occurred have no edge.
 */
public interface ElasticVectorStore {

	/**
	 * Records one piece of learned text atomically: makes sure every value has a
	 *  {@code Token} node with a {@code vector_index}, assigning the next free indexes to
	 *  values that have none, then adds each update's counts to its edge, creating edges
	 *  that do not exist. Index assignment must be serialized: two concurrent calls never
	 *  hand out the same index.
	 *
	 * @return how many of {@code values} received an index for the first time
	 */
	int learn(Collection<String> values, Collection<EdgeUpdate> updates);

	/** Number of indexed tokens: the width of every token vector. */
	long dimension();

	/** Index of each value that has one; values without an index are absent from the map. */
	Map<String, Long> indexesOf(Collection<String> values);

	/**
	 * Outgoing edges of each source value, sorted by ascending target index. Sources without
	 *  edges are absent from the map.
	 */
	Map<String, List<ContextEdge>> outgoingEdges(Collection<String> sources);
}

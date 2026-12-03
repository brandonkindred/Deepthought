package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/** {@link ElasticVectorStore} held in maps, with the same semantics as the Neo4j store. */
class InMemoryElasticVectorStore implements ElasticVectorStore {

	final Map<String, Long> indexes = new LinkedHashMap<>();
	/** source -> target -> offsets */
	final Map<String, Map<String, long[]>> edges = new HashMap<>();
	int outgoing_edge_queries = 0;

	@Override
	public int learn(Collection<String> values, Collection<EdgeUpdate> updates) {
		int fresh = 0;
		for (String value : values) {
			if (!indexes.containsKey(value)) {
				indexes.put(value, (long) indexes.size());
				fresh++;
			}
		}
		accumulate(updates);
		return fresh;
	}

	private void accumulate(Collection<EdgeUpdate> updates) {
		for (EdgeUpdate update : updates) {
			Map<String, long[]> row = edges.computeIfAbsent(update.getSource(), k -> new TreeMap<>());
			long[] existing = row.get(update.getTarget());
			long[] added = update.getOffsets();
			long[] merged = new long[Math.max(existing == null ? 0 : existing.length, added.length)];
			for (int i = 0; i < merged.length; i++) {
				merged[i] = (existing != null && i < existing.length ? existing[i] : 0)
						+ (i < added.length ? added[i] : 0);
			}
			row.put(update.getTarget(), merged);
		}
	}

	@Override
	public long dimension() {
		return indexes.size();
	}

	@Override
	public Map<String, Long> indexesOf(Collection<String> values) {
		Map<String, Long> found = new HashMap<>();
		for (String value : values) {
			if (indexes.containsKey(value)) {
				found.put(value, indexes.get(value));
			}
		}
		return found;
	}

	@Override
	public Map<String, List<ContextEdge>> outgoingEdges(Collection<String> sources) {
		outgoing_edge_queries++;
		Map<String, List<ContextEdge>> result = new LinkedHashMap<>();
		for (String source : sources) {
			Map<String, long[]> row = edges.get(source);
			if (row == null || row.isEmpty()) {
				continue;
			}
			List<ContextEdge> list = new ArrayList<>();
			for (Map.Entry<String, long[]> entry : row.entrySet()) {
				long[] offsets = entry.getValue();
				long count = 0;
				double weight = 0.0;
				for (int i = 0; i < offsets.length; i++) {
					count += offsets[i];
					weight += offsets[i] / (double) (i + 1);
				}
				list.add(new ContextEdge(entry.getKey(), indexes.get(entry.getKey()), weight, count, offsets));
			}
			list.sort(Comparator.comparingLong(ContextEdge::getTargetIndex));
			result.put(source, list);
		}
		return result;
	}
}

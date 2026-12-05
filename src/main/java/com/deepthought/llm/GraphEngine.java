package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Count-based engine over {@code PRECEDES} edges. To predict the next token, the token
 *  {@code k} positions back from the end of the window (k = 1 for the last token) votes with its
 *  edge counts at distance {@code k}, normalized per voter and weighted by {@code 1/k}. Only the
 *  rows of the context tokens are read, never the whole vocabulary, so a step costs the number
 *  of edges on a handful of nodes regardless of model size.
 */
public class GraphEngine implements LanguageModelEngine {

	public static final String NAME = "graph";

	private final ElasticVectorStore store;

	public GraphEngine(ElasticVectorStore store) {
		this.store = store;
	}

	@Override
	public String name() {
		return NAME;
	}

	/** Always ready: an empty graph simply reports every prompt token as unknown. */
	@Override
	public boolean isReady() {
		return true;
	}

	@Override
	public DecodingSession open(List<String> prompt, int context_window) {
		return new Session(prompt, context_window);
	}

	private final class Session implements DecodingSession {
		private final List<String> context;
		private final int context_window;
		private final List<String> unknown = new ArrayList<>();
		private final boolean has_context;
		private final Map<String, List<ContextEdge>> rows = new HashMap<>();

		Session(List<String> prompt, int context_window) {
			this.context = new ArrayList<>(prompt);
			this.context_window = context_window;
			Map<String, Long> known = store.indexesOf(new LinkedHashSet<>(prompt));
			for (String token : new LinkedHashSet<>(prompt)) {
				if (!known.containsKey(token)) {
					unknown.add(token);
				}
			}
			this.has_context = !known.isEmpty();
		}

		@Override
		public List<String> unknownTokens() {
			return unknown;
		}

		@Override
		public boolean hasContext() {
			return has_context;
		}

		@Override
		public Distribution next() {
			List<String> window = context.subList(Math.max(0, context.size() - context_window), context.size());
			loadMissingRows(window);
			return Distribution.of(nextTokenDistribution(window, rows));
		}

		@Override
		public List<Map<String, Object>> attention() {
			return null;
		}

		@Override
		public void append(String token) {
			context.add(token);
		}

		@Override
		public void close() {
			// nothing held
		}

		private void loadMissingRows(List<String> window) {
			Set<String> missing = new LinkedHashSet<>();
			for (String token : window) {
				if (!rows.containsKey(token)) {
					missing.add(token);
				}
			}
			if (missing.isEmpty()) {
				return;
			}
			Map<String, List<ContextEdge>> loaded = store.outgoingEdges(missing);
			for (String token : missing) {
				List<ContextEdge> edges = loaded.get(token);
				rows.put(token, edges == null ? Collections.<ContextEdge>emptyList() : edges);
			}
		}
	}

	/**
	 * Scores candidate next tokens: the token {@code k} positions back from the end of
	 *  {@code window} votes with its edge counts at distance {@code k}, normalized to sum to one
	 *  and weighted by {@code 1/k}. Returns a distribution summing to one, or an empty map when
	 *  no voter has edges at its distance.
	 */
	static Map<String, Double> nextTokenDistribution(List<String> window, Map<String, List<ContextEdge>> rows) {
		Map<String, Double> scores = new HashMap<>();
		for (int k = 1; k <= window.size(); k++) {
			List<ContextEdge> edges = rows.get(window.get(window.size() - k));
			if (edges == null || edges.isEmpty()) {
				continue;
			}
			long total = 0;
			for (ContextEdge edge : edges) {
				total += edge.countAt(k);
			}
			if (total == 0) {
				continue;
			}
			double vote = 1.0 / k;
			for (ContextEdge edge : edges) {
				long c = edge.countAt(k);
				if (c > 0) {
					scores.merge(edge.getTarget(), vote * c / total, Double::sum);
				}
			}
		}
		return GraphLanguageModelService.normalize(scores);
	}
}

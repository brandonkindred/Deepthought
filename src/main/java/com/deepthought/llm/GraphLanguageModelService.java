package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import com.deepthought.api.dto.ChatLlmRequest;

/**
 * Language model whose parameters live in the graph instead of in a dense weight matrix.
 *
 * <h3>Representation</h3>
 * Every token is a {@code Token} node with a stable {@code vector_index}. When token B
 *  occurs within {@code window} positions after token A, the edge {@code (A)-[:PRECEDES]->(B)}
 *  records how often it happened at each distance. Tokens that never occur near each other
 *  get no edge. Token A's vector is assembled on demand: gather A's outgoing edges, sort them
 *  by the target's index and place each edge's value at that index of a vocabulary-wide
 *  vector. Every index without an edge is zero. Adding a word to the vocabulary widens every
 *  vector by one without rewriting any of them, which is the elastic vector of the
 *  QANA-001 provisional applied to text.
 *
 * <h3>Generation</h3>
 * To pick the next token, each of the last {@code context_window} tokens votes with its
 *  edge counts at exactly the distance between it and the position being predicted. Votes are
 *  normalized per voter, weighted by 1/distance and summed into a sparse distribution. Only
 *  the rows of the context tokens are read, never the whole vocabulary, so a step costs the
 *  number of edges on a handful of nodes regardless of how large the model grows.
 */
@Service
public class GraphLanguageModelService {
	private static final Logger log = LoggerFactory.getLogger(GraphLanguageModelService.class);

	public static final int DEFAULT_WINDOW = 4;
	public static final int MAX_WINDOW = 16;
	public static final int MAX_TEXT_LENGTH = 1_000_000;
	public static final int DEFAULT_MAX_TOKENS = 40;
	public static final int MAX_TOKENS = 500;
	public static final double DEFAULT_TEMPERATURE = 0.7;
	public static final int DEFAULT_TOP_K = 40;
	public static final double DEFAULT_REPETITION_PENALTY = 1.3;
	public static final int MAX_DENSE_DIMENSION = 100_000;
	public static final int CANDIDATES_PER_STEP = 5;

	private static final Set<String> SENTENCE_END = new HashSet<>(java.util.Arrays.asList(".", "!", "?"));

	private final ElasticVectorStore store;

	public GraphLanguageModelService(ElasticVectorStore store) {
		this.store = store;
	}

	/**
	 * Tokenizes {@code text}, indexes any new tokens and strengthens the {@code PRECEDES}
	 *  edge from every token to each of the {@code window} tokens after it, atomically
	 *  (see {@link ElasticVectorStore#learn}).
	 *
	 * @param window tokens ahead to link; {@code null} means {@link #DEFAULT_WINDOW}
	 * @throws IllegalArgumentException if the text is empty, too long or has no tokens, or
	 *         the window is outside {@code [1, MAX_WINDOW]}
	 */
	public LearnResult learn(String text, Integer window) {
		if (text == null || text.trim().isEmpty()) {
			throw new IllegalArgumentException("text cannot be empty");
		}
		if (text.length() > MAX_TEXT_LENGTH) {
			throw new IllegalArgumentException("text must not exceed " + MAX_TEXT_LENGTH + " characters");
		}
		int w = window == null ? DEFAULT_WINDOW : window;
		if (w < 1 || w > MAX_WINDOW) {
			throw new IllegalArgumentException("window must be between 1 and " + MAX_WINDOW);
		}
		List<String> tokens = TextTokenizer.tokenize(text);
		if (tokens.isEmpty()) {
			throw new IllegalArgumentException("text contains no tokens");
		}

		Set<String> distinct = new LinkedHashSet<>(tokens);
		List<EdgeUpdate> updates = cooccurrences(tokens, w);
		int new_tokens = store.learn(distinct, updates);
		long dimension = store.dimension();
		log.debug("learned {} tokens ({} new), {} edges, window {}", tokens.size(), new_tokens, updates.size(), w);
		return new LearnResult(tokens.size(), distinct.size(), new_tokens, updates.size(), w, dimension);
	}

	/**
	 * Counts, for every ordered token pair, how often the second token appears exactly
	 *  {@code d} positions after the first, for {@code d} in {@code [1, window]}.
	 */
	static List<EdgeUpdate> cooccurrences(List<String> tokens, int window) {
		Map<String, long[]> counts = new LinkedHashMap<>();
		Map<String, String[]> pairs = new HashMap<>();
		for (int i = 0; i < tokens.size(); i++) {
			for (int d = 1; d <= window && i + d < tokens.size(); d++) {
				String source = tokens.get(i);
				String target = tokens.get(i + d);
				String key = source + '\u0000' + target;
				long[] offsets = counts.get(key);
				if (offsets == null) {
					offsets = new long[window];
					counts.put(key, offsets);
					pairs.put(key, new String[] { source, target });
				}
				offsets[d - 1]++;
			}
		}
		List<EdgeUpdate> updates = new ArrayList<>(counts.size());
		for (Map.Entry<String, long[]> entry : counts.entrySet()) {
			String[] pair = pairs.get(entry.getKey());
			updates.add(new EdgeUpdate(pair[0], pair[1], entry.getValue()));
		}
		return updates;
	}

	/**
	 * Assembles the elastic vector of {@code token}: one component per outgoing edge, at the
	 *  target's index, zero everywhere else.
	 *
	 * @param offset 0 for the distance-decayed weight, {@code d} for raw counts at distance {@code d}
	 * @param normalize {@code none}, {@code l1} or {@code l2}
	 * @return the vector, or {@code null} when the token has never been learned
	 */
	public TokenVectorResult vector(String token, int offset, String normalize, boolean dense) {
		String value = singleToken(token);
		if (offset < 0 || offset > MAX_WINDOW) {
			throw new IllegalArgumentException("offset must be between 0 and " + MAX_WINDOW);
		}
		String mode = normalize == null ? "none" : normalize.toLowerCase();
		if (!mode.equals("none") && !mode.equals("l1") && !mode.equals("l2")) {
			throw new IllegalArgumentException("normalize must be none, l1 or l2");
		}

		Long index = store.indexesOf(Collections.singleton(value)).get(value);
		if (index == null) {
			return null;
		}
		List<ContextEdge> edges = store.outgoingEdges(Collections.singleton(value)).get(value);
		// Read the dimension after the edges: it only grows, and an index is assigned before
		//  any edge pointing at it commits, so every loaded edge's index is below it even if a
		//  concurrent learn commits between the two reads.
		long dimension = store.dimension();
		if (dense && dimension > MAX_DENSE_DIMENSION) {
			throw new IllegalArgumentException("dense output is limited to " + MAX_DENSE_DIMENSION
					+ " dimensions; the vocabulary has " + dimension);
		}

		Map<Long, Double> components = new HashMap<>();
		Map<Long, String> names = new HashMap<>();
		if (edges != null) {
			for (ContextEdge edge : edges) {
				double component = offset == 0 ? edge.getWeight() : edge.countAt(offset);
				if (component != 0.0) {
					components.put(edge.getTargetIndex(), component);
					names.put(edge.getTargetIndex(), edge.getTarget());
				}
			}
		}
		ElasticVector vector = ElasticVector.of(dimension, components);
		if (mode.equals("l1")) {
			vector = vector.normalizeL1();
		} else if (mode.equals("l2")) {
			vector = vector.normalizeL2();
		}
		List<String> neighbors = new ArrayList<>();
		for (long i : vector.getIndices()) {
			neighbors.add(names.get(i));
		}
		return new TokenVectorResult(value, index, offset, mode, vector, neighbors, dense);
	}

	private static String singleToken(String token) {
		List<String> tokens = TextTokenizer.tokenize(token);
		if (tokens.size() != 1) {
			throw new IllegalArgumentException("token must be exactly one token; '" + token + "' tokenizes to " + tokens);
		}
		return tokens.get(0);
	}

	/**
	 * Continues {@code request.prompt} by repeatedly predicting the next token from the
	 *  trailing context window. See the class comment for the scoring rule. With
	 *  {@code learn=true} the prompt is learned first, once all options are valid.
	 *
	 * @throws IllegalArgumentException if the prompt is empty or an option is out of range
	 */
	public ChatResult chat(ChatLlmRequest request) {
		if (request == null || request.getPrompt() == null || request.getPrompt().trim().isEmpty()) {
			throw new IllegalArgumentException("prompt cannot be empty");
		}
		if (request.getPrompt().length() > MAX_TEXT_LENGTH) {
			throw new IllegalArgumentException("prompt must not exceed " + MAX_TEXT_LENGTH + " characters");
		}
		int max_tokens = orDefault(request.getMaxTokens(), DEFAULT_MAX_TOKENS);
		int context_window = orDefault(request.getContextWindow(), DEFAULT_WINDOW);
		double temperature = request.getTemperature() == null ? DEFAULT_TEMPERATURE : request.getTemperature();
		int top_k = orDefault(request.getTopK(), DEFAULT_TOP_K);
		double penalty = request.getRepetitionPenalty() == null ? DEFAULT_REPETITION_PENALTY : request.getRepetitionPenalty();
		boolean stop_at_sentence_end = request.getStopAtSentenceEnd() == null || request.getStopAtSentenceEnd();
		boolean include_candidates = Boolean.TRUE.equals(request.getIncludeCandidates());

		if (max_tokens < 1 || max_tokens > MAX_TOKENS) {
			throw new IllegalArgumentException("max_tokens must be between 1 and " + MAX_TOKENS);
		}
		if (context_window < 1 || context_window > MAX_WINDOW) {
			throw new IllegalArgumentException("context_window must be between 1 and " + MAX_WINDOW);
		}
		if (temperature < 0.0 || Double.isNaN(temperature)) {
			throw new IllegalArgumentException("temperature cannot be negative");
		}
		if (top_k < 0) {
			throw new IllegalArgumentException("top_k cannot be negative");
		}
		if (penalty < 1.0 || Double.isNaN(penalty)) {
			throw new IllegalArgumentException("repetition_penalty must be at least 1");
		}

		List<String> context = new ArrayList<>(TextTokenizer.tokenize(request.getPrompt()));
		if (context.isEmpty()) {
			throw new IllegalArgumentException("prompt contains no tokens");
		}
		// Learn only after every option is validated: learning commits, so a request rejected
		//  afterwards would still have changed the model.
		if (Boolean.TRUE.equals(request.getLearn())) {
			learn(request.getPrompt(), context_window);
		}
		Map<String, Long> known = store.indexesOf(new LinkedHashSet<>(context));
		List<String> unknown = new ArrayList<>();
		for (String token : new LinkedHashSet<>(context)) {
			if (!known.containsKey(token)) {
				unknown.add(token);
			}
		}
		List<List<Map<String, Object>>> candidates = include_candidates ? new ArrayList<>() : null;
		if (known.isEmpty()) {
			return new ChatResult("", new ArrayList<>(), ChatResult.StopReason.unknown_prompt, unknown, candidates);
		}

		Random random = temperature > 0.0
				? (request.getRandomSeed() == null ? new Random() : new Random(request.getRandomSeed()))
				: null;
		Map<String, List<ContextEdge>> rows = new HashMap<>();
		List<String> generated = new ArrayList<>();
		ChatResult.StopReason reason = ChatResult.StopReason.max_tokens;

		while (generated.size() < max_tokens) {
			List<String> window = context.subList(Math.max(0, context.size() - context_window), context.size());
			loadMissingRows(window, rows);
			Map<String, Double> distribution = nextTokenDistribution(window, rows, penalty);
			if (distribution.isEmpty()) {
				reason = ChatResult.StopReason.no_continuation;
				break;
			}
			if (candidates != null) {
				candidates.add(topCandidates(distribution, CANDIDATES_PER_STEP));
			}
			String next = random == null ? argmax(distribution) : sample(distribution, temperature, top_k, random);
			generated.add(next);
			context.add(next);
			if (stop_at_sentence_end && SENTENCE_END.contains(next)) {
				reason = ChatResult.StopReason.sentence_end;
				break;
			}
		}
		return new ChatResult(TextTokenizer.detokenize(generated), generated, reason, unknown, candidates);
	}

	private void loadMissingRows(List<String> window, Map<String, List<ContextEdge>> rows) {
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

	/**
	 * Scores candidate next tokens. The token {@code k} positions back from the end of
	 *  {@code window} (k = 1 for the last token) votes with its edge counts at distance
	 *  {@code k}, normalized to sum to one, weighted by {@code 1/k}. Tokens already in the
	 *  window have their score divided by {@code penalty}. Returns a distribution summing to
	 *  one, or an empty map when no voter has edges at its distance.
	 */
	static Map<String, Double> nextTokenDistribution(List<String> window, Map<String, List<ContextEdge>> rows,
			double penalty) {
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
		if (penalty > 1.0) {
			for (String token : new HashSet<>(window)) {
				Double score = scores.get(token);
				if (score != null) {
					scores.put(token, score / penalty);
				}
			}
		}
		double sum = 0.0;
		for (double s : scores.values()) {
			sum += s;
		}
		Map<String, Double> distribution = new HashMap<>();
		if (sum <= 0.0) {
			return distribution;
		}
		for (Map.Entry<String, Double> entry : scores.entrySet()) {
			distribution.put(entry.getKey(), entry.getValue() / sum);
		}
		return distribution;
	}

	/** Most probable token; ties go to the lexicographically smallest token. */
	static String argmax(Map<String, Double> distribution) {
		return ranked(distribution).get(0).getKey();
	}

	/**
	 * Samples from the {@code top_k} most probable tokens after sharpening (temperature < 1)
	 *  or flattening (temperature > 1) the distribution. Iteration order is the ranked order,
	 *  so a fixed seed reproduces the same choice.
	 */
	static String sample(Map<String, Double> distribution, double temperature, int top_k, Random random) {
		List<Map.Entry<String, Double>> ranked = ranked(distribution);
		if (top_k > 0 && ranked.size() > top_k) {
			ranked = ranked.subList(0, top_k);
		}
		// Scale relative to the top probability so the top weight is exactly 1: raising raw
		//  probabilities to 1/temperature underflows to zero for small temperatures.
		double top = ranked.get(0).getValue();
		double[] weights = new double[ranked.size()];
		double total = 0.0;
		for (int i = 0; i < ranked.size(); i++) {
			weights[i] = Math.pow(ranked.get(i).getValue() / top, 1.0 / temperature);
			total += weights[i];
		}
		if (total <= 0.0 || Double.isNaN(total) || Double.isInfinite(total)) {
			return ranked.get(0).getKey();
		}
		double r = random.nextDouble() * total;
		double cumulative = 0.0;
		for (int i = 0; i < ranked.size(); i++) {
			cumulative += weights[i];
			if (r < cumulative) {
				return ranked.get(i).getKey();
			}
		}
		return ranked.get(ranked.size() - 1).getKey();
	}

	private static List<Map.Entry<String, Double>> ranked(Map<String, Double> distribution) {
		List<Map.Entry<String, Double>> entries = new ArrayList<>(distribution.entrySet());
		entries.sort((a, b) -> {
			int byScore = Double.compare(b.getValue(), a.getValue());
			return byScore != 0 ? byScore : a.getKey().compareTo(b.getKey());
		});
		return entries;
	}

	private static List<Map<String, Object>> topCandidates(Map<String, Double> distribution, int n) {
		List<Map<String, Object>> top = new ArrayList<>();
		for (Map.Entry<String, Double> entry : ranked(distribution)) {
			if (top.size() == n) {
				break;
			}
			Map<String, Object> candidate = new LinkedHashMap<>();
			candidate.put("token", entry.getKey());
			candidate.put("probability", entry.getValue());
			top.add(candidate);
		}
		return top;
	}

	private static int orDefault(Integer value, int fallback) {
		return value == null ? fallback : value;
	}
}

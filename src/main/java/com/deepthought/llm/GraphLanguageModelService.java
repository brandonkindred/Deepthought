package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Random;
import java.util.Set;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;

import com.deepthought.api.dto.ChatLlmRequest;
import com.deepthought.llm.transformer.TrainingResult;
import com.deepthought.llm.transformer.TransformerEngine;
import com.deepthought.llm.transformer.TransformerUnavailableException;

/**
 * Front door of the language model endpoints. Owns what every engine shares (validation,
 *  tokenization, sampling, repetition penalty, stop conditions) and delegates next-token
 *  prediction to a {@link LanguageModelEngine}.
 *
 * <h3>Two engines, one corpus</h3>
 * {@code /learn-llm} feeds the same tokens to both engines:
 * <ul>
 * <li>the graph, as {@code PRECEDES} edge counts between {@code Token} nodes. A token's
 *  vector is assembled on demand from its edges and widens when the vocabulary grows: the
 *  elastic vector of the QANA-001 provisional applied to text. Instant, exact and
 *  explainable, but limited to word sequences it has seen;</li>
 * <li>the transformer, as gradient steps on a small decoder-only model whose vocabulary also
 *  grows elastically. It attends over a longer context and generalizes.</li>
 * </ul>
 * {@code /chat-llm} uses the transformer once it has been trained and the graph until then
 *  (or whichever the request names).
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

	public static final String ENGINE_AUTO = "auto";

	private final ElasticVectorStore store;
	private final GraphEngine graph;
	private final TransformerEngine transformer;

	/** Graph engine only. */
	public GraphLanguageModelService(ElasticVectorStore store) {
		this(store, Optional.<TransformerEngine>empty());
	}

	/** @param transformer absent when the transformer is disabled */
	@Autowired
	public GraphLanguageModelService(ElasticVectorStore store, Optional<TransformerEngine> transformer) {
		this.store = store;
		this.graph = new GraphEngine(store);
		this.transformer = transformer.orElse(null);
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
		return learn(text, window, null);
	}

	/**
	 * Learns {@code text} into the graph, then trains the transformer on it (when enabled).
	 *
	 * @param transformer_steps optimizer steps; {@code null} sizes the budget to the text, 0
	 *        only grows the transformer's vocabulary and keeps the text for rehearsal
	 */
	public LearnResult learn(String text, Integer window, Integer transformer_steps) {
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
		if (transformer_steps != null && (transformer_steps < 0 || transformer_steps > TransformerEngine.MAX_STEPS)) {
			throw new IllegalArgumentException("transformer_steps must be between 0 and " + TransformerEngine.MAX_STEPS);
		}

		// The transformer trains first. If it fails (checkpoint unavailable, save refused), the
		//  request fails before the graph commits anything, so a retry can't count the same edges
		//  twice. The reverse failure, the graph commit failing after training, only means a
		//  retry trains on the text once more.
		TrainingResult training = transformer == null ? null : transformer.learn(tokens, transformer_steps);
		Set<String> distinct = new LinkedHashSet<>(tokens);
		List<EdgeUpdate> updates = cooccurrences(tokens, w);
		int new_tokens = store.learn(distinct, updates);
		long dimension = store.dimension();
		log.debug("learned {} tokens ({} new), {} edges, window {}", tokens.size(), new_tokens, updates.size(), w);
		return new LearnResult(tokens.size(), distinct.size(), new_tokens, updates.size(), w, dimension, training);
	}

	/**
	 * Extra transformer training over the replay buffer, without new text.
	 *
	 * @throws IllegalStateException if the transformer is disabled or has nothing to rehearse
	 */
	public TrainingResult train(int steps) {
		if (transformer == null) {
			throw new IllegalStateException("the transformer is disabled (deepthought.transformer.enabled=false)");
		}
		return transformer.rehearse(steps);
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
	 * Continues {@code request.prompt} one token at a time with the selected engine. With
	 *  {@code learn=true} the prompt is learned first, once all options are valid.
	 *
	 * @throws IllegalArgumentException if the prompt is empty or an option is out of range
	 * @throws IllegalStateException if the transformer is requested but unavailable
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
		// Learn only after every option, the engine included, is validated: learning commits, so
		//  a request rejected afterwards would still have changed the model. A named engine must
		//  be usable before this request learns anything; auto is chosen afterwards, so a
		//  transformer trained by this very request is used.
		boolean auto = request.getEngine() == null || request.getEngine().trim().toLowerCase().equals(ENGINE_AUTO);
		LanguageModelEngine engine = auto ? null : selectEngine(request.getEngine());
		if (Boolean.TRUE.equals(request.getLearn())) {
			learn(request.getPrompt(), context_window);
		}
		if (auto) {
			engine = selectEngine(ENGINE_AUTO);
		}
		List<List<Map<String, Object>>> candidates = include_candidates ? new ArrayList<>() : null;
		List<List<Map<String, Object>>> attention = Boolean.TRUE.equals(request.getIncludeAttention())
				? new ArrayList<>() : null;

		DecodingSession opened = engine.open(context, context_window);
		if (auto && engine != graph && !opened.hasContext()) {
			// Every prompt word is new to the transformer; the graph may still know them, for
			//  instance from text learned before the transformer existed or past its max-vocab.
			opened.close();
			engine = graph;
			opened = graph.open(context, context_window);
		}
		try (DecodingSession session = opened) {
			List<String> unknown = session.unknownTokens();
			if (!session.hasContext()) {
				return new ChatResult("", new ArrayList<>(), ChatResult.StopReason.unknown_prompt, unknown,
						candidates, engine.name(), attention);
			}
			Random random = temperature > 0.0
					? (request.getRandomSeed() == null ? new Random() : new Random(request.getRandomSeed()))
					: null;
			List<String> generated = new ArrayList<>();
			ChatResult.StopReason reason = ChatResult.StopReason.max_tokens;

			while (generated.size() < max_tokens) {
				List<String> window = context.subList(Math.max(0, context.size() - context_window), context.size());
				Distribution distribution = session.next().penalize(window, penalty);
				if (distribution.isEmpty()) {
					reason = ChatResult.StopReason.no_continuation;
					break;
				}
				if (candidates != null) {
					candidates.add(topCandidates(distribution, CANDIDATES_PER_STEP));
				}
				if (attention != null) {
					List<Map<String, Object>> step = session.attention();
					attention.add(step == null ? Collections.<Map<String, Object>>emptyList() : step);
				}
				String next = random == null
						? distribution.token(distribution.argmax())
						: sample(distribution, temperature, top_k, random);
				generated.add(next);
				context.add(next);
				session.append(next);
				if (stop_at_sentence_end && SENTENCE_END.contains(next)) {
					reason = ChatResult.StopReason.sentence_end;
					break;
				}
			}
			return new ChatResult(TextTokenizer.detokenize(generated), generated, reason, unknown, candidates,
					engine.name(), attention);
		}
	}

	/**
	 * {@code auto} (or {@code null}): the transformer once it has been trained, the graph
	 *  otherwise, including while the transformer's checkpoint can't be loaded.
	 *
	 * @throws IllegalArgumentException for an unknown engine name
	 * @throws IllegalStateException if the transformer is named but disabled or untrained
	 * @throws TransformerUnavailableException if the transformer is named and its checkpoint
	 *         can't be loaded
	 */
	LanguageModelEngine selectEngine(String name) {
		String requested = name == null ? ENGINE_AUTO : name.trim().toLowerCase();
		if (requested.equals(GraphEngine.NAME)) {
			return graph;
		}
		if (requested.equals(TransformerEngine.NAME)) {
			if (transformer == null) {
				throw new IllegalStateException("the transformer is disabled (deepthought.transformer.enabled=false)");
			}
			if (!transformer.isReady()) {
				throw new IllegalStateException("the transformer has not been trained yet; call /learn-llm first");
			}
			return transformer;
		}
		if (requested.equals(ENGINE_AUTO)) {
			if (transformer == null) {
				return graph;
			}
			try {
				return transformer.isReady() ? transformer : graph;
			} catch (TransformerUnavailableException e) {
				log.warn("transformer unavailable, answering with the graph engine: {}", e.getMessage());
				return graph;
			}
		}
		throw new IllegalArgumentException("engine must be auto, graph or transformer");
	}

	/**
	 * Divides the probability of every token already in {@code window} by {@code penalty} and
	 *  renormalizes. A penalty of 1 returns the distribution unchanged.
	 */
	static Map<String, Double> applyRepetitionPenalty(Map<String, Double> distribution, List<String> window,
			double penalty) {
		if (penalty <= 1.0 || distribution.isEmpty()) {
			return distribution;
		}
		return Distribution.of(distribution).penalize(window, penalty).toMap();
	}

	/** Scales non-negative scores to sum to one; empty when they sum to zero. */
	static Map<String, Double> normalize(Map<String, Double> scores) {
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
		Distribution d = Distribution.of(distribution);
		return d.token(d.argmax());
	}

	static String sample(Map<String, Double> distribution, double temperature, int top_k, Random random) {
		return sample(Distribution.of(distribution), temperature, top_k, random);
	}

	/**
	 * Samples from the {@code top_k} most probable tokens after sharpening (temperature < 1)
	 *  or flattening (temperature > 1) the distribution. Iteration order is the ranked order,
	 *  so a fixed seed reproduces the same choice. Selecting the top k is {@code O(V log k)};
	 *  only {@code top_k = 0} ranks the whole vocabulary.
	 */
	static String sample(Distribution distribution, double temperature, int top_k, Random random) {
		int[] ranked = distribution.top(top_k);
		// Scale relative to the top probability so the top weight is exactly 1: raising raw
		//  probabilities to 1/temperature underflows to zero for small temperatures.
		double top = distribution.probability(ranked[0]);
		double[] weights = new double[ranked.length];
		double total = 0.0;
		for (int i = 0; i < ranked.length; i++) {
			weights[i] = Math.pow(distribution.probability(ranked[i]) / top, 1.0 / temperature);
			total += weights[i];
		}
		if (total <= 0.0 || Double.isNaN(total) || Double.isInfinite(total)) {
			return distribution.token(ranked[0]);
		}
		double r = random.nextDouble() * total;
		double cumulative = 0.0;
		for (int i = 0; i < ranked.length; i++) {
			cumulative += weights[i];
			if (r < cumulative) {
				return distribution.token(ranked[i]);
			}
		}
		return distribution.token(ranked[ranked.length - 1]);
	}

	private static List<Map<String, Object>> topCandidates(Distribution distribution, int n) {
		List<Map<String, Object>> top = new ArrayList<>();
		for (int i : distribution.top(n)) {
			Map<String, Object> candidate = new LinkedHashMap<>();
			candidate.put("token", distribution.token(i));
			candidate.put("probability", distribution.probability(i));
			top.add(candidate);
		}
		return top;
	}

	private static int orDefault(Integer value, int fallback) {
		return value == null ? fallback : value;
	}
}

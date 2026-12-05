package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.ToIntFunction;

/**
 * A next-token distribution backed by arrays: token {@code i} has probability {@code p[i]}.
 *  This replaces a {@code Map<String, Double>}, which at a 10k-word vocabulary cost more per
 *  generated token than the transformer itself: tens of thousands of boxed entries were built,
 *  copied for the repetition penalty and fully sorted, all to pick one token.
 *
 * <h3>Ranking</h3>
 * Tokens rank by probability, descending, with ties going to the lexicographically smaller
 *  token. {@link #argmax} and {@link #top} use this order, so results don't depend on how an
 *  engine happens to number its tokens.
 *
 * Mutable ({@link #penalize}) and not thread-safe; one belongs to one decoding step.
 */
public final class Distribution {

	private final List<String> tokens;
	private final double[] p;
	private final ToIntFunction<String> index;

	private Distribution(List<String> tokens, double[] p, ToIntFunction<String> index) {
		this.tokens = tokens;
		this.p = p;
		this.index = index;
	}

	/**
	 * Wraps {@code probabilities} without copying; the distribution owns the array from now on.
	 *
	 * @param tokens  token of each index (may be a live view; it must not change meanwhile)
	 * @param index   index of a token, or -1 when it is not in the distribution
	 */
	public static Distribution over(List<String> tokens, double[] probabilities, ToIntFunction<String> index) {
		if (tokens.size() < probabilities.length) {
			throw new IllegalArgumentException("fewer tokens than probabilities");
		}
		return new Distribution(tokens, probabilities, index);
	}

	/** Copies a token-to-probability map. */
	public static Distribution of(Map<String, Double> probabilities) {
		List<String> tokens = new ArrayList<>(probabilities.size());
		double[] p = new double[probabilities.size()];
		Map<String, Integer> positions = new java.util.HashMap<>(probabilities.size() * 2);
		for (Map.Entry<String, Double> entry : probabilities.entrySet()) {
			positions.put(entry.getKey(), tokens.size());
			p[tokens.size()] = entry.getValue();
			tokens.add(entry.getKey());
		}
		return new Distribution(tokens, p, token -> {
			Integer i = positions.get(token);
			return i == null ? -1 : i;
		});
	}

	public int size() {
		return p.length;
	}

	/** True when there is nothing to choose: no tokens, or no probability mass. */
	public boolean isEmpty() {
		for (double q : p) {
			if (q > 0.0) {
				return false;
			}
		}
		return true;
	}

	public String token(int i) {
		return tokens.get(i);
	}

	public double probability(int i) {
		return p[i];
	}

	/** Probability of {@code token}, or {@code null} when it is not in the distribution. */
	public Double get(String token) {
		int i = index.applyAsInt(token);
		return i < 0 || i >= p.length ? null : p[i];
	}

	/**
	 * Divides the probability of every token in {@code repeated} by {@code penalty}, then
	 *  renormalizes, in place. A penalty of 1 or less changes nothing.
	 */
	public Distribution penalize(Collection<String> repeated, double penalty) {
		if (penalty <= 1.0 || p.length == 0) {
			return this;
		}
		boolean changed = false;
		for (String token : new HashSet<>(repeated)) {
			int i = index.applyAsInt(token);
			if (i >= 0 && i < p.length) {
				p[i] /= penalty;
				changed = true;
			}
		}
		if (changed) {
			double sum = 0.0;
			for (double q : p) {
				sum += q;
			}
			if (sum > 0.0) {
				for (int i = 0; i < p.length; i++) {
					p[i] /= sum;
				}
			}
		}
		return this;
	}

	/** Index of the most probable token; one linear scan. */
	public int argmax() {
		if (p.length == 0) {
			throw new IllegalStateException("empty distribution");
		}
		int best = 0;
		for (int i = 1; i < p.length; i++) {
			if (better(i, best)) {
				best = i;
			}
		}
		return best;
	}

	/**
	 * Indices of the {@code k} best tokens with non-zero probability, best first ({@code k <= 0}
	 *  means all of them). A bounded heap keeps it at {@code O(V log k)}; only {@code k <= 0}
	 *  sorts everything.
	 */
	public int[] top(int k) {
		int positive = 0;
		for (double q : p) {
			if (q > 0.0) {
				positive++;
			}
		}
		int limit = k <= 0 ? positive : Math.min(k, positive);
		// min-heap on rank: the root is the worst of the best so far
		int[] heap = new int[limit];
		int size = 0;
		for (int i = 0; i < p.length && limit > 0; i++) {
			if (p[i] <= 0.0) {
				continue;
			}
			if (size < limit) {
				heap[size] = i;
				siftUp(heap, size++);
			} else if (better(i, heap[0])) {
				heap[0] = i;
				siftDown(heap, size);
			}
		}
		// pop the worst first, filling from the back: best ends up at index 0
		int[] ranked = new int[size];
		for (int n = size; n > 0; n--) {
			ranked[n - 1] = heap[0];
			heap[0] = heap[n - 1];
			siftDown(heap, n - 1);
		}
		return ranked;
	}

	/** Token-to-probability copy, for tests and diagnostics. */
	public Map<String, Double> toMap() {
		Map<String, Double> map = new LinkedHashMap<>(p.length * 2);
		for (int i = 0; i < p.length; i++) {
			map.put(tokens.get(i), p[i]);
		}
		return map;
	}

	/** Whether index {@code a} ranks above index {@code b}. */
	private boolean better(int a, int b) {
		if (p[a] != p[b]) {
			return p[a] > p[b];
		}
		return tokens.get(a).compareTo(tokens.get(b)) < 0;
	}

	private void siftUp(int[] heap, int i) {
		while (i > 0) {
			int parent = (i - 1) / 2;
			if (!better(heap[parent], heap[i])) {
				break;
			}
			swap(heap, i, parent);
			i = parent;
		}
	}

	private void siftDown(int[] heap, int size) {
		int i = 0;
		while (true) {
			int left = 2 * i + 1;
			if (left >= size) {
				return;
			}
			int worst = left;
			int right = left + 1;
			if (right < size && better(heap[left], heap[right])) {
				worst = right;
			}
			if (!better(heap[i], heap[worst])) {
				return;
			}
			swap(heap, i, worst);
			i = worst;
		}
	}

	private static void swap(int[] heap, int a, int b) {
		int t = heap[a];
		heap[a] = heap[b];
		heap[b] = t;
	}
}

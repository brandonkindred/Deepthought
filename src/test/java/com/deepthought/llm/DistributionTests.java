package com.deepthought.llm;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.testng.annotations.Test;

public class DistributionTests {

	/** Random distribution with plenty of ties and zeros, over shuffled token names. */
	private static Distribution random(Random random, int size) {
		List<String> tokens = new ArrayList<>();
		Map<String, Integer> index = new HashMap<>();
		for (int i = 0; i < size; i++) {
			tokens.add("t" + i);
		}
		java.util.Collections.shuffle(tokens, random);
		double[] p = new double[size];
		double sum = 0.0;
		for (int i = 0; i < size; i++) {
			index.put(tokens.get(i), i);
			p[i] = random.nextInt(5) == 0 ? 0.0 : random.nextInt(8);  // coarse values: many ties
			sum += p[i];
		}
		for (int i = 0; i < size && sum > 0; i++) {
			p[i] /= sum;
		}
		return Distribution.over(tokens, p, t -> index.getOrDefault(t, -1));
	}

	/** Reference ranking: full sort, probability descending, then token ascending, zeros dropped. */
	private static List<String> fullSort(Distribution d) {
		List<Integer> order = new ArrayList<>();
		for (int i = 0; i < d.size(); i++) {
			if (d.probability(i) > 0.0) {
				order.add(i);
			}
		}
		order.sort((a, b) -> {
			int byP = Double.compare(d.probability(b), d.probability(a));
			return byP != 0 ? byP : d.token(a).compareTo(d.token(b));
		});
		List<String> ranked = new ArrayList<>();
		for (int i : order) {
			ranked.add(d.token(i));
		}
		return ranked;
	}

	private static List<String> tokens(Distribution d, int[] indices) {
		List<String> out = new ArrayList<>();
		for (int i : indices) {
			out.add(d.token(i));
		}
		return out;
	}

	@Test(groups = "Regression")
	public void topKIsThePrefixOfTheFullRanking() {
		Random random = new Random(7);
		for (int trial = 0; trial < 300; trial++) {
			Distribution d = random(random, 1 + random.nextInt(60));
			List<String> expected = fullSort(d);
			for (int k : new int[] {0, 1, 2, 3, 5, 17, 100}) {
				List<String> want = k <= 0 ? expected : expected.subList(0, Math.min(k, expected.size()));
				assertEquals(tokens(d, d.top(k)), want, "k=" + k + " trial " + trial);
			}
		}
	}

	@Test(groups = "Regression")
	public void argmaxBreaksTiesTowardTheSmallerToken() {
		Random random = new Random(11);
		for (int trial = 0; trial < 300; trial++) {
			Distribution d = random(random, 1 + random.nextInt(60));
			if (d.isEmpty()) {
				continue;
			}
			assertEquals(d.token(d.argmax()), fullSort(d).get(0));
		}
		Map<String, Double> tie = new HashMap<>();
		tie.put("zebra", 0.5);
		tie.put("apple", 0.5);
		Distribution d = Distribution.of(tie);
		assertEquals(d.token(d.argmax()), "apple");
	}

	@Test(groups = "Regression")
	public void penalizeDividesRepeatedTokensAndRenormalizes() {
		Map<String, Double> map = new HashMap<>();
		map.put("a", 0.5);
		map.put("b", 0.25);
		map.put("c", 0.25);
		Distribution d = Distribution.of(map).penalize(Arrays.asList("a", "a", "unknown"), 2.0);
		// a: 0.25, b: 0.25, c: 0.25 before renormalizing; counted once despite appearing twice
		assertEquals(d.get("a"), 1.0 / 3, 1e-12);
		assertEquals(d.get("b"), 1.0 / 3, 1e-12);
		assertNull(d.get("unknown"));
		double sum = 0.0;
		for (int i = 0; i < d.size(); i++) {
			sum += d.probability(i);
		}
		assertEquals(sum, 1.0, 1e-12);
	}

	@Test(groups = "Regression")
	public void penaltyOfOneChangesNothing() {
		Map<String, Double> map = new HashMap<>();
		map.put("a", 0.75);
		map.put("b", 0.25);
		Distribution d = Distribution.of(map).penalize(Arrays.asList("a"), 1.0);
		assertEquals(d.get("a"), 0.75);
	}

	@Test(groups = "Regression")
	public void zeroMassIsEmpty() {
		assertTrue(Distribution.of(new HashMap<>()).isEmpty());
		Distribution zeros = Distribution.over(Arrays.asList("a", "b"), new double[2], t -> -1);
		assertTrue(zeros.isEmpty());
		assertEquals(zeros.top(5).length, 0);
		assertFalse(Distribution.over(Arrays.asList("a"), new double[] {1.0}, t -> 0).isEmpty());
	}

	/** Seeded sampling must not change when the ranking moves from a full sort to a heap. */
	@Test(groups = "Regression")
	public void seededSamplingMatchesTheFullSortReference() {
		Random random = new Random(3);
		for (int trial = 0; trial < 200; trial++) {
			Distribution d = random(random, 2 + random.nextInt(60));
			if (d.isEmpty()) {
				continue;
			}
			int top_k = random.nextInt(6);
			double temperature = 0.5 + random.nextDouble();
			long seed = random.nextLong();
			String actual = GraphLanguageModelService.sample(d, temperature, top_k, new Random(seed));
			assertEquals(actual, referenceSample(d, temperature, top_k, new Random(seed)), "trial " + trial);
		}
	}

	/** The pre-heap implementation: sort everything, truncate, walk the cumulative weights. */
	private static String referenceSample(Distribution d, double temperature, int top_k, Random random) {
		List<String> ranked = fullSort(d);
		if (top_k > 0 && ranked.size() > top_k) {
			ranked = ranked.subList(0, top_k);
		}
		double top = d.get(ranked.get(0));
		double[] w = new double[ranked.size()];
		double total = 0.0;
		for (int i = 0; i < w.length; i++) {
			w[i] = Math.pow(d.get(ranked.get(i)) / top, 1.0 / temperature);
			total += w[i];
		}
		double r = random.nextDouble() * total;
		double cumulative = 0.0;
		for (int i = 0; i < w.length; i++) {
			cumulative += w[i];
			if (r < cumulative) {
				return ranked.get(i);
			}
		}
		return ranked.get(ranked.size() - 1);
	}
}

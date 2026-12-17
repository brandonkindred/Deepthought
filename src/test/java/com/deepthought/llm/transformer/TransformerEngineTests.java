package com.deepthought.llm.transformer;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNotNull;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

import com.deepthought.llm.DecodingSession;
import com.deepthought.llm.TextTokenizer;

@Test(groups = "Regression")
public class TransformerEngineTests {

	private InMemoryTransformerCheckpointStore store;
	private TransformerEngine engine;

	static TransformerConfig small() {
		return new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, 64, 3L);
	}

	@BeforeMethod
	public void setUp() {
		store = new InMemoryTransformerCheckpointStore();
		engine = new TransformerEngine(small(), store);
	}

	private static List<String> tokens(String text) {
		return TextTokenizer.tokenize(text);
	}

	@Test
	public void untrainedEngineIsNotReadyAndRefusesToDecode() {
		assertFalse(engine.isReady());
		try {
			engine.open(tokens("hello"), 4);
			throw new AssertionError("expected IllegalStateException");
		} catch (IllegalStateException expected) {
			// not trained yet
		}
	}

	@Test
	public void learningTrainsSavesAndBecomesReady() {
		TrainingResult result = engine.learn(tokens("the cat sat on the mat ."), 50);

		assertEquals(result.getSteps(), 50);
		assertEquals(result.getVocabSize(), 6);
		assertEquals(result.getNewTokens(), 6);
		assertTrue(result.getFinalLoss() < result.getInitialLoss());
		assertEquals(result.getReplaySequences(), 1);
		assertTrue(engine.isReady());
		assertEquals(store.saves(), 1);
	}

	@Test
	public void zeroStepsOnlyGrowsTheVocabulary() {
		TrainingResult result = engine.learn(tokens("a b c"), 0);

		assertEquals(result.getSteps(), 0);
		assertNull(result.getInitialLoss());
		assertEquals(result.getVocabSize(), 3);
		assertFalse(engine.isReady());
	}

	/**
	 * Decoding is read-only, so a session that is still generating must not hold up another
	 *  request's readiness check or session. They used to take the write lock and wait for the
	 *  open session to close.
	 */
	@Test(timeOut = 20_000)
	public void concurrentChatsDoNotWaitForEachOther() throws Exception {
		engine.learn(tokens("the quick brown fox jumps over the lazy dog ."), 20);
		java.util.concurrent.ExecutorService other = java.util.concurrent.Executors.newSingleThreadExecutor();
		try (DecodingSession first = engine.open(tokens("the quick"), 4)) {
			first.next();
			java.util.concurrent.Future<String> second = other.submit(() -> {
				assertTrue(engine.isReady());
				try (DecodingSession session = engine.open(tokens("the lazy"), 4)) {
					return session.next().toMap().isEmpty() ? null : "decoded";
				}
			});
			assertEquals(second.get(5, java.util.concurrent.TimeUnit.SECONDS), "decoded");
			first.append("brown");
			first.next();
		} finally {
			other.shutdownNow();
		}
	}

	@Test
	public void theCheckpointLoadsBeforeTheFirstSessionOpens() {
		engine.learn(tokens("the quick brown fox jumps over the lazy dog ."), 20);
		TransformerEngine restarted = new TransformerEngine(small(), store);
		try (DecodingSession session = restarted.open(tokens("the quick"), 4)) {
			assertTrue(session.hasContext());
		}
	}

	private static TransformerConfig smallWithReplay(int capacity) {
		return new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, capacity, 3L);
	}

	/** A lowered replay capacity applies to the buffer restored from an older checkpoint. */
	@Test
	public void restoredReplayBufferShrinksToALoweredCapacity() {
		StringBuilder text = new StringBuilder();
		for (int i = 0; i < 400; i++) {
			text.append("w").append(i % 37).append(' ');
		}
		engine.learn(tokens(text.toString()), 1);
		int saved = engine.replay().size();
		assertTrue(saved > 4, "need more than 4 saved sequences, got " + saved);
		java.util.Set<String> before = new java.util.HashSet<>();
		for (int[] sequence : engine.replay()) {
			before.add(Arrays.toString(sequence));
		}

		TransformerEngine smaller = new TransformerEngine(smallWithReplay(4), store);
		assertTrue(smaller.isReady());
		assertEquals(smaller.replay().size(), 4);
		for (int[] sequence : smaller.replay()) {
			assertTrue(before.contains(Arrays.toString(sequence)), "kept a sequence that was never saved");
		}

		TransformerEngine none = new TransformerEngine(smallWithReplay(0), store);
		assertTrue(none.isReady());
		assertTrue(none.replay().isEmpty());

		TransformerEngine same = new TransformerEngine(small(), store);
		assertTrue(same.isReady());
		assertEquals(same.replay().size(), saved);
	}

	@Test
	public void decodingContinuesALearnedSentence() {
		engine.learn(tokens("the quick brown fox jumps over the lazy dog ."), 200);

		try (DecodingSession session = engine.open(tokens("the quick brown"), 4)) {
			assertTrue(session.hasContext());
			Map<String, Double> next = session.next().toMap();
			assertEquals(best(next), "fox");
			assertEquals(next.values().stream().mapToDouble(Double::doubleValue).sum(), 1.0, 1e-9);
			List<Map<String, Object>> attention = session.attention();
			assertNotNull(attention);
			assertTrue(attention.size() <= TransformerEngine.ATTENTION_TOP);
			session.append("fox");
			assertEquals(best(session.next().toMap()), "jumps");
		}
	}

	@Test
	public void unknownPromptTokensAreReportedAndSkipped() {
		engine.learn(tokens("a b c"), 5);

		try (DecodingSession session = engine.open(tokens("zebra a quark zebra"), 4)) {
			assertEquals(session.unknownTokens(), Arrays.asList("zebra", "quark"));
			assertTrue(session.hasContext());
		}
		try (DecodingSession session = engine.open(tokens("zebra"), 4)) {
			assertFalse(session.hasContext());
		}
	}

	@Test
	public void checkpointSurvivesARestart() {
		engine.learn(tokens("one two three four five ."), 100);
		Map<String, Double> before;
		try (DecodingSession session = engine.open(tokens("one two"), 4)) {
			before = session.next().toMap();
		}

		TransformerEngine restarted = new TransformerEngine(small(), store);

		assertTrue(restarted.isReady());
		try (DecodingSession session = restarted.open(tokens("one two"), 4)) {
			Map<String, Double> after = session.next().toMap();
			assertEquals(best(after), best(before));
			assertEquals(after.get("three"), before.get("three"), 1e-4);
		}
		TrainingResult more = restarted.rehearse(5);
		assertEquals(more.getReplaySequences(), 1, "replay buffer is checkpointed too");
	}

	@Test
	public void laterTextExtendsTheVocabularyWithoutLosingEarlierText() {
		engine.learn(tokens("red apples are sweet ."), 150);
		engine.learn(tokens("green limes are sour ."), 150);

		try (DecodingSession session = engine.open(tokens("red apples are"), 4)) {
			assertEquals(best(session.next().toMap()), "sweet");
		}
		try (DecodingSession session = engine.open(tokens("green limes are"), 4)) {
			assertEquals(best(session.next().toMap()), "sour");
		}
	}

	@Test
	public void aPhraseFromMidTextIsContinuedFromThePromptStart() {
		// "the dog" never opens the text, but a prompt always starts at position 0
		engine.learn(tokens("the cat sat on the mat . the dog sat on the rug ."), 300);

		try (DecodingSession session = engine.open(tokens("the dog sat on the"), 4)) {
			assertEquals(best(session.next().toMap()), "rug");
		}
		try (DecodingSession session = engine.open(tokens("the cat sat on the"), 4)) {
			assertEquals(best(session.next().toMap()), "mat");
		}
	}

	@Test(expectedExceptions = IllegalStateException.class)
	public void rehearsingNothingIsRefused() {
		engine.rehearse(10);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void rejectsTooManySteps() {
		engine.learn(tokens("a b"), TransformerEngine.MAX_STEPS + 1);
	}

	@Test
	public void embeddingIsExposedForKnownTokens() {
		engine.learn(tokens("a b"), 1);

		assertEquals(engine.embedding("a").length, 16);
		assertNull(engine.embedding("zzz"));
	}

	private static String best(Map<String, Double> distribution) {
		return distribution.entrySet().stream().max(Map.Entry.comparingByValue()).get().getKey();
	}

	// ---- KV cache policy ----

	private static TransformerEngine engineWithSlide(int slide) {
		TransformerEngine engine = new TransformerEngine(
				new TransformerConfig(8, 2, 2, 6, 1e-2, 4, 100, 16, 5L, 1, slide), new InMemoryTransformerCheckpointStore());
		engine.learn(tokens("a b c d e a c e b d ."), 10);
		return engine;
	}

	/**
	 * Decodes 20 tokens (block size 6) and checks every distribution against an uncached forward
	 *  pass over the window the policy should be showing the model: after the cache fills, the
	 *  last {@code block_size + 1 - slide} tokens, growing back to {@code block_size}.
	 */
	private static void assertCachedDecodingFollowsPolicy(int slide) {
		TransformerEngine engine = engineWithSlide(slide);
		TransformerModel model = engine.model();
		String[] stream = "c e b d . a b c d e a c e b d . a b c d".split(" ");
		List<String> prompt = tokens("a b c");
		List<Integer> ids = new java.util.ArrayList<>();
		for (String t : prompt) {
			ids.add(model.idOf(t));
		}
		int window = ids.size();
		int reprimes = 0;
		try (DecodingSession session = engine.open(prompt, 4)) {
			for (String next : stream) {
				Map<String, Double> cached = session.next().toMap();
				int[] context = ids.subList(ids.size() - window, ids.size()).stream().mapToInt(Integer::intValue).toArray();
				double[] expected = model.predict(context)[0];
				for (int v = 0; v < expected.length; v++) {
					assertEquals(cached.get(model.tokenOf(v)), expected[v], 1e-12,
							"token " + model.tokenOf(v) + " with " + ids.size() + " ids, window " + window);
				}
				session.append(next);
				ids.add(model.idOf(next));
				if (window == 6) {
					window = 6 + 1 - slide;
					reprimes++;
				} else {
					window++;
				}
			}
		}
		assertTrue(reprimes > 1, "the stream must overflow the cache more than once");
	}

	@Test
	public void slideOfOneReproducesUncachedDecodingExactly() {
		assertCachedDecodingFollowsPolicy(1);
	}

	@Test
	public void largerSlideShortensTheWindowAfterEachOverflow() {
		assertCachedDecodingFollowsPolicy(2);
		assertCachedDecodingFollowsPolicy(6);
	}

	@Test
	public void defaultSlideIsAQuarterOfTheBlock() {
		assertEquals(TransformerConfig.defaults().effectiveCacheSlide(), 8);
		assertEquals(new TransformerConfig(8, 2, 1, 3, 1e-2, 1, 10, 0, 1L).effectiveCacheSlide(), 1);
	}

	@Test
	public void defaultCacheSlideFollowsTheRestoredBlockSize() {
		TransformerEngine original = new TransformerEngine(
				new TransformerConfig(8, 2, 1, 8, 1e-2, 2, 100, 8, 1L), store);
		original.learn(tokens("a b c d"), 2);
		assertEquals(original.cacheSlide(), 2);   // 8 / 4

		// restarted with a larger configured block: the checkpoint's 8 still governs
		TransformerEngine restarted = new TransformerEngine(
				new TransformerConfig(8, 2, 1, 32, 1e-2, 2, 100, 8, 1L), store);

		assertTrue(restarted.isReady());
		assertEquals(restarted.model().blockSize(), 8);
		assertEquals(restarted.cacheSlide(), 2, "not 32 / 4 = 8, which would re-prime from one token");
	}

	@Test
	public void reportedLossIsExactWhenTheSoftmaxIsSampled() {
		TransformerEngine large = new TransformerEngine(
				new TransformerConfig(8, 2, 1, 8, 1e-2, 2, 10_000, 8, 1L, 1, 0, 32), new InMemoryTransformerCheckpointStore());
		StringBuilder text = new StringBuilder();
		for (int i = 0; i < 2000; i++) {
			text.append("w").append(i).append(' ');
		}

		TrainingResult result = large.learn(tokens(text.toString()), 2);

		// an untrained model scores about ln(V) = 7.6 under the full softmax; a sampled loss over
		//  ~40 candidates would read about ln(40) = 3.7
		assertTrue(large.model().mayUseSampledSoftmax());
		assertEquals(result.getInitialLoss(), Math.log(2000), 0.5);
	}
}

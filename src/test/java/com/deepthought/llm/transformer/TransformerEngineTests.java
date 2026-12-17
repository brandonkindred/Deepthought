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
		return new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, 1 << 16, 3L);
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
		assertEquals(result.getReplayTokens(), 7, "the whole text is kept for rehearsal");
		assertNull(result.getValidationLoss(), "too little text to hold any out");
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
		for (int i = 0; i < 8 * TransformerEngine.BLOCK_STRIDE; i++) {
			text.append("w").append(i % 37).append(' ');
		}
		engine.learn(tokens(text.toString()), 1);
		int saved = engine.replay().size();
		assertTrue(saved > 4, "need more than 4 saved blocks, got " + saved);
		java.util.Set<String> before = new java.util.HashSet<>();
		for (int[] sequence : engine.replay()) {
			before.add(Arrays.toString(sequence));
		}

		TransformerEngine smaller = new TransformerEngine(smallWithReplay(4 * TransformerEngine.BLOCK_STRIDE), store);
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

	// ---- replay blocks, held-out text and early stopping ----

	/** {@code count} tokens drawn uniformly from {@code vocab} words: nothing to learn but the words. */
	private static List<String> noise(int count, int vocab, long seed) {
		java.util.Random random = new java.util.Random(seed);
		List<String> words = new java.util.ArrayList<>(count);
		for (int i = 0; i < count; i++) {
			words.add("n" + random.nextInt(vocab));
		}
		return words;
	}

	@Test
	public void replayKeepsTheWholeTextInOverlappingBlocks() {
		List<String> text = noise(5 * TransformerEngine.BLOCK_STRIDE + 40, 30, 1);
		engine.learn(text, 0);

		List<int[]> blocks = engine.replay();
		assertEquals(blocks.size(), 6);
		int block_size = engine.model().blockSize();
		for (int i = 0; i < blocks.size() - 1; i++) {
			assertEquals(blocks.get(i).length, TransformerEngine.BLOCK_STRIDE + block_size,
					"every window starting in a block must fit in it");
			// the overlap repeats the next block's opening tokens
			assertEquals(blocks.get(i)[TransformerEngine.BLOCK_STRIDE], blocks.get(i + 1)[0]);
		}
		int kept = 0;
		for (int[] block : blocks) {
			kept += Math.min(TransformerEngine.BLOCK_STRIDE, block.length);
		}
		assertEquals(kept, text.size(), "every token is kept once, not counting the overlaps");
		assertTrue(engine.validation().isEmpty(), "a small corpus trains on everything");
	}

	/** Windows used to be suffixes of fixed cuts, half as long on average; now they are full length. */
	@Test
	public void trainingWindowsAreFullLengthFromAnyStart() {
		engine.learn(noise(3 * TransformerEngine.BLOCK_STRIDE, 30, 4), 0);
		int[] block = engine.replay().get(0);
		int length = engine.model().blockSize() + 1;
		java.util.Set<Integer> starts = new java.util.HashSet<>();
		for (int i = 0; i < 5000; i++) {
			int[] window = engine.randomWindow(block);
			assertEquals(window.length, length);
			for (int start = 0; start < TransformerEngine.BLOCK_STRIDE; start++) {
				if (Arrays.equals(Arrays.copyOfRange(block, start, start + length), window)) {
					starts.add(start);
					break;
				}
			}
		}
		assertTrue(starts.size() > TransformerEngine.BLOCK_STRIDE * 9 / 10, "only " + starts.size() + " start positions");
		assertTrue(starts.contains(0));
	}

	@Test
	public void aLargeCorpusHoldsSomeTextOutAndCheckpointsIt() {
		List<String> text = noise(160 * TransformerEngine.BLOCK_STRIDE, 30, 2);
		engine.learn(text, 0);

		int held = engine.validation().size();
		assertTrue(held >= 3 && held <= TransformerEngine.VALIDATION_BLOCKS, "held out " + held);
		assertEquals(engine.replay().size() + held, 160);
		java.util.Set<String> trained = new java.util.HashSet<>();
		for (int[] block : engine.replay()) {
			trained.add(Arrays.toString(block));
		}
		for (int[] block : engine.validation()) {
			assertFalse(trained.contains(Arrays.toString(block)), "held-out text must not be trained on");
		}

		TransformerEngine restarted = new TransformerEngine(small(), store);
		assertFalse(restarted.isReady());  // nothing trained yet, but the checkpoint loads
		assertEquals(restarted.validation().size(), held, "held-out blocks survive a restart");
		assertEquals(restarted.replay().size(), engine.replay().size());
	}

	/**
	 * On pure noise the model can only memorize, so held-out loss turns up early. Rehearsal must
	 *  notice, stop, and end on its best weights instead of the overfit ones.
	 */
	@Test
	public void rehearsalStopsEarlyAndKeepsItsBestWeights() {
		engine.learn(noise(160 * TransformerEngine.BLOCK_STRIDE, 30, 3), 0);
		engine.rehearse(400);  // past the untrained start, so the next round can only overfit
		double before = engine.validationLoss();

		TrainingResult result = engine.rehearse(TransformerEngine.MAX_STEPS);

		assertTrue(result.isStoppedEarly(), "ran all " + result.getSteps() + " steps");
		assertTrue(result.getSteps() < TransformerEngine.MAX_STEPS);
		assertTrue(result.getValidationLoss() <= before + 1e-12,
				"held-out loss rose from " + before + " to " + result.getValidationLoss());
		assertEquals(engine.validationLoss(), result.getValidationLoss(), 1e-12,
				"the model ends on the weights the result reports");
	}

	/**
	 * Blocks overlap their neighbours by {@code block_size} tokens, so holding out a block
	 *  doesn't hold out its edges. No validation window may score a token sequence that a
	 *  training block also contains.
	 */
	@Test
	public void heldOutWindowsNeverScoreTrainingText() {
		engine.learn(noise(160 * TransformerEngine.BLOCK_STRIDE, 30, 5), 0);
		List<int[]> windows = engine.validationWindows();
		assertTrue(windows.size() >= 6, "only " + windows.size() + " windows");
		// any 8 consecutive targets found in a training block were trained on (a chance match of
		//  8 tokens from 30 words is about 1 in 6.6e11)
		int k = 8;
		for (int[] window : windows) {
			for (int from = 1; from + k <= window.length; from++) {
				int[] run = Arrays.copyOfRange(window, from, from + k);
				for (int[] block : engine.replay()) {
					assertFalse(contains(block, run), "held-out targets at " + from + " are also trained on");
				}
			}
		}
	}

	private static boolean contains(int[] haystack, int[] needle) {
		outer:
		for (int i = 0; i + needle.length <= haystack.length; i++) {
			for (int j = 0; j < needle.length; j++) {
				if (haystack[i + j] != needle[j]) {
					continue outer;
				}
			}
			return true;
		}
		return false;
	}

	/**
	 * Text posted as many short requests (a sentence each) is one block per request. Such a
	 *  block overlaps nothing, so all of it can be held out; it used to be held out and then
	 *  skipped, leaving no validation at all.
	 */
	@Test
	public void shortSeparateTextsStillValidate() {
		for (int i = 0; i < 700; i++) {
			engine.learn(noise(20, 30, 1000 + i), 0);
		}
		assertTrue(engine.validation().size() >= 8, "held out " + engine.validation().size());
		List<int[]> windows = engine.validationWindows();
		assertEquals(windows.size(), engine.validation().size(), "one window per held-out sentence");
		for (int[] window : windows) {
			assertEquals(window.length, 17, "a 20-token sentence gives a full window");
			for (int from = 1; from + 8 <= window.length; from++) {
				int[] run = Arrays.copyOfRange(window, from, from + 8);
				for (int[] block : engine.replay()) {
					assertFalse(contains(block, run), "a held-out sentence is also trained on");
				}
			}
		}
		assertNotNull(engine.validationLoss());
	}

	/**
	 * The replay budget is in tokens. Short texts are short blocks, so counting every block as a
	 *  full stride filled a "65k-token" buffer with 256 sentences and threw the rest away.
	 */
	@Test
	public void shortTextsFillTheTokenBudgetNotABlockCount() {
		// 600 sentences of 20 tokens (12k) under a 16,384-token budget: counted as full blocks,
		//  the budget held 64 of them
		TransformerEngine short_texts = new TransformerEngine(smallWithReplay(1 << 14), new InMemoryTransformerCheckpointStore());
		for (int i = 0; i < 600; i++) {
			short_texts.learn(noise(20, 30, 5000 + i), 0);
		}
		assertEquals(short_texts.replay().size() + short_texts.validation().size(), 600,
				"every sentence is kept, for training or held out");
		assertTrue(short_texts.validation().size() == TransformerEngine.VALIDATION_BLOCKS,
				"held-out pieces past the cap go back to training");
	}

	/**
	 * A budget smaller than one block still keeps a single block, so there's something to
	 *  rehearse. A restart with the same budget must keep it too.
	 */
	@Test
	public void aBudgetSmallerThanABlockSurvivesARestart() {
		TransformerEngine tiny = new TransformerEngine(smallWithReplay(128), store);
		tiny.learn(noise(3 * TransformerEngine.BLOCK_STRIDE, 30, 7), 5);
		assertEquals(tiny.replay().size(), 1);

		TransformerEngine restarted = new TransformerEngine(smallWithReplay(128), store);
		assertTrue(restarted.isReady());
		assertEquals(restarted.replay().size(), 1, "the lone oversized block is kept on restore");
		assertEquals(restarted.rehearse(5).getSteps(), 5);
	}

	/** Once the budget is full, what is kept stays an even mix of early and late text. */
	@Test
	public void aFullBudgetKeepsAnEvenSampleOfEverythingLearned() {
		TransformerEngine tight = new TransformerEngine(
				new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, 4_000, 3L), new InMemoryTransformerCheckpointStore());
		for (int i = 0; i < 800; i++) {  // 16k tokens through a 4k-token budget
			String half = i < 400 ? "early" : "late";
			java.util.Random random = new java.util.Random(i);
			List<String> words = new java.util.ArrayList<>();
			for (int w = 0; w < 20; w++) {
				words.add(half + random.nextInt(30));
			}
			tight.learn(words, 0);
		}
		int kept = 0;
		int early = 0;
		for (int[] block : tight.replay()) {
			kept += block.length;
			if (tight.model().tokenOf(block[0]).startsWith("early")) {
				early++;
			}
		}
		assertTrue(kept <= 4_000 && kept > 3_800, "kept " + kept + " tokens of a 4,000 budget");
		double share = (double) early / tight.replay().size();
		assertTrue(share > 0.4 && share < 0.6, "early text is " + share + " of the buffer");
	}

	/**
	 * A held-out block's own text runs from block_size to the stride. With a context of 256 or
	 *  more and a fixed 256-token stride that range was empty, so validation silently switched
	 *  off; the stride now grows with the context.
	 */
	@Test
	public void longContextsStillGetFullLeakFreeValidationWindows() {
		for (int block_size : new int[] { 128, 256, 300 }) {
			TransformerEngine wide = new TransformerEngine(
					new TransformerConfig(8, 2, 1, block_size, 1e-2, 2, 1000, 1 << 22, 3L), new InMemoryTransformerCheckpointStore());
			wide.learn(noise(200 * 4 * block_size, 30, block_size), 0);

			List<int[]> windows = wide.validationWindows();
			assertFalse(windows.isEmpty(), "no validation windows at block_size " + block_size);
			assertEquals(windows.size(), 2 * wide.validation().size(), "two windows per held-out block");
			for (int[] window : windows) {
				assertEquals(window.length, block_size + 1);
				for (int from = 1; from + 8 <= window.length; from += 8) {
					int[] run = Arrays.copyOfRange(window, from, from + 8);
					for (int[] block : wide.replay()) {
						assertFalse(contains(block, run), "held-out targets are trained on at block_size " + block_size);
					}
				}
			}
			assertNotNull(wide.validationLoss());
			assertEquals(wide.stride(), Math.max(TransformerEngine.BLOCK_STRIDE, 4 * block_size));
		}
	}

	/**
	 * A sampled-softmax step's own loss covers only its candidates and reads low. When rehearsal
	 *  stops early it skips the exactly-measured last step, so it must measure its final batch
	 *  itself, or final_loss isn't comparable with initial_loss.
	 */
	@Test
	public void anEarlyStopStillReportsFullSoftmaxLoss() {
		TransformerEngine sampled = new TransformerEngine(
				new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 5000, 1 << 16, 3L, 1, 0, 32), store);
		sampled.learn(noise(160 * TransformerEngine.BLOCK_STRIDE, 2000, 6), 0);
		assertTrue(sampled.model().mayUseSampledSoftmax());
		sampled.rehearse(400);

		TrainingResult result = sampled.rehearse(TransformerEngine.MAX_STEPS);

		assertTrue(result.isStoppedEarly());
		// uniform noise over 2,000 words: the full softmax can't do much better than ln(2000) = 7.6,
		//  while ~160 sampled candidates would read near ln(160) = 5.1
		assertTrue(result.getFinalLoss() > Math.log(2000) - 1.0, "final_loss " + result.getFinalLoss()
				+ " is on the sampled scale; initial_loss was " + result.getInitialLoss());
	}

	/** Checkpoints written before held-out text existed end after the replay buffer; they still load. */
	@Test
	public void checkpointsWithoutHeldOutTextStillLoad() throws Exception {
		engine.learn(tokens("the quick brown fox jumps over the lazy dog ."), 20);
		java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream();
		try (java.io.DataOutputStream out = new java.io.DataOutputStream(new java.util.zip.GZIPOutputStream(bytes))) {
			out.writeInt(0x44545446);
			engine.model().write(out);
			out.writeLong(1);
			out.writeInt(1);
			int[] sequence = engine.replay().get(0);
			out.writeInt(sequence.length);
			for (int id : sequence) {
				out.writeInt(id);
			}
		}
		InMemoryTransformerCheckpointStore old = new InMemoryTransformerCheckpointStore();
		old.save(TransformerEngine.MODEL_NAME, bytes.toByteArray());

		TransformerEngine restored = new TransformerEngine(small(), old);
		assertTrue(restored.isReady());
		assertEquals(restored.replay().size(), 1);
		assertTrue(restored.validation().isEmpty());
		assertEquals(restored.rehearse(5).getSteps(), 5);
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
		assertEquals(more.getReplayTokens(), 6, "replay buffer is checkpointed too");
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

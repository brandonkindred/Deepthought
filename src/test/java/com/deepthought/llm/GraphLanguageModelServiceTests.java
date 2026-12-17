package com.deepthought.llm;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertFalse;
import static org.testng.Assert.assertNotNull;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.testng.annotations.BeforeMethod;
import org.testng.annotations.Test;

import com.deepthought.api.dto.ChatLlmRequest;
import com.deepthought.llm.transformer.InMemoryTransformerCheckpointStore;
import com.deepthought.llm.transformer.TransformerConfig;
import com.deepthought.llm.transformer.TransformerCheckpointStore;
import com.deepthought.llm.transformer.TransformerEngine;
import com.deepthought.llm.transformer.TransformerUnavailableException;

@Test(groups = "Regression")
public class GraphLanguageModelServiceTests {

	private InMemoryElasticVectorStore store;
	private GraphLanguageModelService service;

	@BeforeMethod
	public void setUp() {
		store = new InMemoryElasticVectorStore();
		service = new GraphLanguageModelService(store);
	}

	private static ChatLlmRequest greedy(String prompt) {
		ChatLlmRequest request = new ChatLlmRequest(prompt);
		request.setTemperature(0.0);
		return request;
	}

	// ---- learn ----

	@Test
	public void learnIndexesTokensInOrderOfFirstAppearance() {
		LearnResult result = service.learn("the cat sat on the mat", 2);

		assertEquals(result.getTokenCount(), 6);
		assertEquals(result.getUniqueTokens(), 5);
		assertEquals(result.getNewTokens(), 5);
		assertEquals(result.getDimension(), 5);
		assertEquals(store.indexes.get("the"), Long.valueOf(0));
		assertEquals(store.indexes.get("mat"), Long.valueOf(4));
	}

	@Test
	public void learnCountsCooccurrencesPerDistance() {
		service.learn("a b c a b", 3);

		// a->b: distance 1 twice; a->c distance 2; b->a distance 2; a->a distance 3
		assertEquals(store.edges.get("a").get("b"), new long[] { 2, 0, 0 });
		assertEquals(store.edges.get("a").get("c"), new long[] { 0, 1, 0 });
		assertEquals(store.edges.get("a").get("a"), new long[] { 0, 0, 1 });
		assertEquals(store.edges.get("b").get("a"), new long[] { 0, 1, 0 });
	}

	@Test
	public void tokensOutsideTheWindowGetNoEdge() {
		service.learn("a b c d", 1);

		assertFalse(store.edges.get("a").containsKey("c"));
		assertFalse(store.edges.containsKey("d"));
	}

	@Test
	public void relearningStrengthensEdgesAndOnlyIndexesNewTokens() {
		service.learn("a b", 1);
		LearnResult second = service.learn("a b c", 1);

		assertEquals(second.getNewTokens(), 1);
		assertEquals(second.getDimension(), 3);
		assertEquals(store.edges.get("a").get("b"), new long[] { 2 });
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void learnRejectsBlankText() {
		service.learn("   ", null);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void learnRejectsOversizedWindow() {
		service.learn("a b", GraphLanguageModelService.MAX_WINDOW + 1);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void learnRejectsTextWithoutTokens() {
		service.learn("   \t  \n", 2);
	}

	// ---- vector ----

	@Test
	public void vectorPlacesEdgeWeightsAtTargetIndicesAndZerosElsewhere() {
		service.learn("a b c d", 2);   // a=0 b=1 c=2 d=3; a->b d1, a->c d2

		TokenVectorResult result = service.vector("a", 0, "none", true);

		assertEquals(result.getIndex(), 0);
		assertEquals(result.getDimension(), 4);
		assertEquals(result.getIndices(), new long[] { 1, 2 });
		assertEquals(result.getValues(), new double[] { 1.0, 0.5 });
		assertEquals(result.getNeighbors(), Arrays.asList("b", "c"));
		assertEquals(result.getDense(), new double[] { 0.0, 1.0, 0.5, 0.0 });
	}

	@Test
	public void vectorGrowsWithTheVocabularyWithoutRewritingEdges() {
		service.learn("a b", 1);
		assertEquals(service.vector("a", 0, "none", false).getDimension(), 2);

		service.learn("x y z", 1);
		TokenVectorResult wider = service.vector("a", 0, "none", true);

		assertEquals(wider.getDimension(), 5);
		assertEquals(wider.getDense(), new double[] { 0.0, 1.0, 0.0, 0.0, 0.0 });
	}

	@Test
	public void vectorAtOffsetUsesRawCountsAtThatDistance() {
		service.learn("a b c a c", 2);

		TokenVectorResult result = service.vector("a", 1, "none", false);

		assertEquals(result.getNeighbors(), Arrays.asList("b", "c"));
		assertEquals(result.getValues(), new double[] { 1.0, 1.0 });
	}

	@Test
	public void vectorNormalizes() {
		service.learn("a b a b a c", 1);

		TokenVectorResult result = service.vector("A", 0, "L1", false);

		assertEquals(result.getToken(), "a");
		assertEquals(result.getValues(), new double[] { 2.0 / 3.0, 1.0 / 3.0 });
	}

	@Test
	public void vectorReturnsNullForUnknownToken() {
		service.learn("a b", 1);
		assertNull(service.vector("zebra", 0, "none", false));
	}

	@Test
	public void vectorOfTokenWithNoOutgoingEdgesIsAllZeros() {
		service.learn("a b", 1);

		TokenVectorResult result = service.vector("b", 0, "none", true);

		assertEquals(result.getNonZero(), 0);
		assertEquals(result.getDense(), new double[] { 0.0, 0.0 });
	}

	@Test
	public void vectorToleratesALearnCommittingBetweenItsReads() {
		// Another request learns "a z" while this one reads a's vector: the new edge points
		//  at index 2, which a dimension read before the edges (2) would not cover.
		InMemoryElasticVectorStore racing = new InMemoryElasticVectorStore() {
			private boolean raced = false;

			@Override
			public java.util.Map<String, java.util.List<ContextEdge>> outgoingEdges(java.util.Collection<String> sources) {
				if (!raced) {
					raced = true;
					new GraphLanguageModelService(this).learn("a z", 1);
				}
				return super.outgoingEdges(sources);
			}
		};
		GraphLanguageModelService racing_service = new GraphLanguageModelService(racing);
		racing_service.learn("a b", 1);

		TokenVectorResult result = racing_service.vector("a", 0, "none", false);

		assertEquals(result.getDimension(), 3);
		assertEquals(result.getNeighbors(), Arrays.asList("b", "z"));
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void vectorRejectsMultiTokenInput() {
		service.vector("two words", 0, "none", false);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void vectorRejectsUnknownNormalization() {
		service.vector("a", 0, "softmax", false);
	}

	// ---- chat ----

	@Test
	public void greedyChatReproducesALearnedSentence() {
		service.learn("the quick brown fox jumps over the lazy dog .", 4);

		ChatResult result = service.chat(greedy("the quick"));

		assertEquals(result.getReply(), "brown fox jumps over the lazy dog.");
		assertEquals(result.getStopReason(), ChatResult.StopReason.sentence_end);
		assertTrue(result.getUnknownTokens().isEmpty());
		assertEquals(result.getEngine(), "graph");
	}

	@Test
	public void longerContextDisambiguatesTheNextToken() {
		// After "the" alone, "cat" and "dog" are tied; the token two back decides.
		service.learn("red the cat . blue the dog .", 2);

		assertEquals(service.chat(greedy("red the")).getTokens().get(0), "cat");
		assertEquals(service.chat(greedy("blue the")).getTokens().get(0), "dog");
	}

	@Test
	public void unknownPromptReturnsEmptyReply() {
		service.learn("a b c", 2);

		ChatResult result = service.chat(greedy("zebra quantum"));

		assertEquals(result.getReply(), "");
		assertEquals(result.getStopReason(), ChatResult.StopReason.unknown_prompt);
		assertEquals(result.getUnknownTokens(), Arrays.asList("zebra", "quantum"));
	}

	@Test
	public void stopsWhenNoContextTokenHasAnEdge() {
		service.learn("a b", 1);

		ChatResult result = service.chat(greedy("a"));

		assertEquals(result.getTokens(), Arrays.asList("b"));
		assertEquals(result.getStopReason(), ChatResult.StopReason.no_continuation);
	}

	@Test
	public void respectsMaxTokens() {
		service.learn("a b a b a b a b", 1);
		ChatLlmRequest request = greedy("a");
		request.setMaxTokens(3);
		request.setRepetitionPenalty(1.0);

		ChatResult result = service.chat(request);

		assertEquals(result.getTokens(), Arrays.asList("b", "a", "b"));
		assertEquals(result.getStopReason(), ChatResult.StopReason.max_tokens);
	}

	@Test
	public void candidatesListTopChoicesPerStep() {
		service.learn("a b . a c . a b .", 1);
		ChatLlmRequest request = greedy("a");
		request.setMaxTokens(1);
		request.setIncludeCandidates(true);

		List<List<Map<String, Object>>> candidates = service.chat(request).getCandidates();

		assertEquals(candidates.size(), 1);
		assertEquals(candidates.get(0).get(0).get("token"), "b");
		assertEquals((Double) candidates.get(0).get(0).get("probability"), 2.0 / 3.0, 1e-12);
	}

	@Test
	public void seededSamplingIsReproducible() {
		service.learn("a b . a c . a d . b a . c a . d a .", 2);
		ChatLlmRequest request = new ChatLlmRequest("a");
		request.setTemperature(1.0);
		request.setRandomSeed(42L);
		request.setStopAtSentenceEnd(false);
		request.setMaxTokens(20);

		assertEquals(service.chat(request).getTokens(), service.chat(request).getTokens());
	}

	@Test
	public void readsEachContextTokenRowOnce() {
		service.learn("the quick brown fox jumps over the lazy dog .", 4);

		service.chat(greedy("the quick"));

		// one query per step at most, and only for tokens not yet loaded
		assertTrue(store.outgoing_edge_queries <= 9, "queries: " + store.outgoing_edge_queries);
	}

	@Test
	public void chatLearnsThePromptWhenAsked() {
		ChatLlmRequest request = greedy("x y");
		request.setLearn(true);

		service.chat(request);

		assertEquals(store.edges.get("x").get("y")[0], 1L);
	}

	@Test
	public void rejectedChatDoesNotLearnThePrompt() {
		ChatLlmRequest request = new ChatLlmRequest("x y");
		request.setLearn(true);
		request.setMaxTokens(0);

		try {
			service.chat(request);
		} catch (IllegalArgumentException expected) {
			// rejected, as it should be
		}

		assertTrue(store.indexes.isEmpty());
		assertTrue(store.edges.isEmpty());
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void chatRejectsEmptyPrompt() {
		service.chat(new ChatLlmRequest(" "));
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void chatRejectsNegativeTemperature() {
		ChatLlmRequest request = new ChatLlmRequest("a");
		request.setTemperature(-1.0);
		service.chat(request);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void chatRejectsTooManyTokens() {
		ChatLlmRequest request = new ChatLlmRequest("a");
		request.setMaxTokens(GraphLanguageModelService.MAX_TOKENS + 1);
		service.chat(request);
	}

	// ---- scoring ----

	@Test
	public void distributionWeightsVotersByInverseDistance() {
		Map<String, List<ContextEdge>> rows = new HashMap<>();
		rows.put("x", Arrays.asList(new ContextEdge("p", 0, 0, 1, new long[] { 0, 1 })));  // votes p at distance 2
		rows.put("y", Arrays.asList(new ContextEdge("q", 1, 0, 1, new long[] { 1 })));     // votes q at distance 1

		Map<String, Double> distribution = GraphEngine.nextTokenDistribution(Arrays.asList("x", "y"), rows);

		assertEquals(distribution.get("q"), 1.0 / 1.5, 1e-12);
		assertEquals(distribution.get("p"), 0.5 / 1.5, 1e-12);
	}

	@Test
	public void repetitionPenaltyDemotesTokensInTheWindow() {
		Map<String, List<ContextEdge>> rows = new HashMap<>();
		rows.put("a", Arrays.asList(
				new ContextEdge("a", 0, 0, 1, new long[] { 1 }),
				new ContextEdge("b", 1, 0, 1, new long[] { 1 })));

		Map<String, Double> distribution = GraphLanguageModelService.applyRepetitionPenalty(
				GraphEngine.nextTokenDistribution(Arrays.asList("a"), rows), Arrays.asList("a"), 2.0);

		assertEquals(distribution.get("b"), 2.0 / 3.0, 1e-12);
	}

	@Test
	public void tinyTemperatureStillSamplesAmongTies() {
		Map<String, Double> distribution = new HashMap<>();
		distribution.put("a", 0.5);
		distribution.put("b", 0.5);
		Random random = new Random(3);

		int a = 0;
		for (int i = 0; i < 1000; i++) {
			if (GraphLanguageModelService.sample(distribution, 0.0001, 0, random).equals("a")) {
				a++;
			}
		}

		assertTrue(a > 400 && a < 600, "a chosen " + a + " of 1000");
	}

	@Test
	public void tinyTemperaturePicksTheClearFavourite() {
		Map<String, Double> distribution = new HashMap<>();
		distribution.put("a", 0.4);
		distribution.put("b", 0.6);

		assertEquals(GraphLanguageModelService.sample(distribution, 0.0001, 0, new Random(5)), "b");
	}

	@Test
	public void samplingNeverLeavesTopK() {
		Map<String, Double> distribution = new HashMap<>();
		distribution.put("a", 0.5);
		distribution.put("b", 0.3);
		distribution.put("c", 0.2);
		Random random = new Random(1);

		for (int i = 0; i < 200; i++) {
			assertNotNull(GraphLanguageModelService.sample(distribution, 1.0, 2, random));
			assertFalse(GraphLanguageModelService.sample(distribution, 1.0, 2, random).equals("c"));
		}
	}

	// ---- engines ----

	private GraphLanguageModelService withTransformer() {
		TransformerEngine engine = new TransformerEngine(
				new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, 1 << 16, 3L), new InMemoryTransformerCheckpointStore());
		return new GraphLanguageModelService(store, java.util.Optional.of(engine));
	}

	/** A checkpoint store whose behaviour each test sets: healthy, broken bytes, unreachable, or refusing saves. */
	private static final class FaultyCheckpointStore extends InMemoryTransformerCheckpointStore {
		volatile byte[] junk;
		volatile boolean unreachable;
		volatile boolean refuse_saves;

		@Override
		public byte[] load(String name) {
			if (unreachable) {
				throw new IllegalStateException("connection refused");
			}
			return junk != null ? junk : super.load(name);
		}

		@Override
		public void save(String name, byte[] checkpoint) {
			if (refuse_saves) {
				throw new IllegalStateException("write refused");
			}
			super.save(name, checkpoint);
		}
	}

	private GraphLanguageModelService withTransformer(TransformerCheckpointStore checkpoints) {
		TransformerEngine engine = new TransformerEngine(new TransformerConfig(16, 2, 2, 16, 1e-2, 4, 1000, 1 << 16, 3L),
				checkpoints);
		return new GraphLanguageModelService(store, java.util.Optional.of(engine));
	}

	@Test
	public void autoAnswersWithTheGraphWhileTheCheckpointIsUnreadable() {
		FaultyCheckpointStore checkpoints = new FaultyCheckpointStore();
		checkpoints.junk = new byte[] { 1, 2, 3 };
		GraphLanguageModelService both = withTransformer(checkpoints);
		new GraphLanguageModelService(store).learn("the cat sat on the mat .", 2);

		ChatResult result = both.chat(greedy("the cat"));
		assertEquals(result.getEngine(), "graph");
		assertEquals(result.getReply(), "sat on the mat.");

		ChatLlmRequest pinned = greedy("the cat");
		pinned.setEngine("transformer");
		try {
			both.chat(pinned);
			throw new AssertionError("a pinned transformer should report the broken checkpoint");
		} catch (TransformerUnavailableException expected) {
			// 503, not a 400 or a silently empty model
		}
	}

	@Test
	public void autoAnswersWithTheGraphWhileTheStoreIsDownAndRecoversAfter() {
		FaultyCheckpointStore checkpoints = new FaultyCheckpointStore();
		GraphLanguageModelService both = withTransformer(checkpoints);
		checkpoints.unreachable = true;
		new GraphLanguageModelService(store).learn("the quick brown fox jumps over the lazy dog .", 4);
		assertEquals(both.chat(greedy("the quick")).getEngine(), "graph");

		checkpoints.unreachable = false;
		both.learn("the quick brown fox jumps over the lazy dog .", 4, 200);
		assertEquals(both.chat(greedy("the quick")).getEngine(), "transformer", "the load is retried once the store is back");
	}

	@Test
	public void aFailedTransformerStepLeavesTheGraphUntouched() {
		FaultyCheckpointStore checkpoints = new FaultyCheckpointStore();
		GraphLanguageModelService both = withTransformer(checkpoints);

		checkpoints.junk = new byte[] { 1, 2, 3 };
		try {
			both.learn("the cat sat on the mat .", 2, 5);
			throw new AssertionError("learn should fail while the checkpoint is unreadable");
		} catch (TransformerUnavailableException expected) {
			// nothing committed
		}
		assertEquals(store.dimension(), 0L);
		assertTrue(store.edges.isEmpty());

		checkpoints.junk = null;
		checkpoints.refuse_saves = true;
		try {
			both.learn("the cat sat on the mat .", 2, 5);
			throw new AssertionError("learn should fail when the checkpoint can't be saved");
		} catch (IllegalStateException expected) {
			// nothing committed
		}
		assertEquals(store.dimension(), 0L, "a retry must not count the same edges twice");

		checkpoints.refuse_saves = false;
		both.learn("the cat sat on the mat .", 2, 5);
		assertEquals(store.edges.get("the").get("cat")[0], 1L);
	}

	@Test
	public void autoFallsBackToTheGraphForWordsOnlyTheGraphKnows() {
		GraphLanguageModelService both = withTransformer();
		both.learn("the quick brown fox jumps over the lazy dog .", 4, 50);
		// learned before the transformer existed: only the graph has these words
		new GraphLanguageModelService(store).learn("cat sat on the mat .", 2);

		ChatResult result = both.chat(greedy("cat sat"));

		assertEquals(result.getEngine(), "graph");
		assertEquals(result.getReply(), "on the mat.");
		assertTrue(result.getUnknownTokens().isEmpty(), "unknown tokens come from the engine that answered");
	}

	@Test
	public void aRejectedEngineLearnsNothing() {
		ChatLlmRequest disabled = greedy("a b c");
		disabled.setEngine("transformer");
		disabled.setLearn(true);
		try {
			service.chat(disabled);
			throw new AssertionError("a disabled transformer should be rejected");
		} catch (IllegalStateException expected) {
			// 409
		}
		assertEquals(store.dimension(), 0L);

		GraphLanguageModelService both = withTransformer();
		ChatLlmRequest untrained = greedy("a");
		untrained.setEngine("transformer");
		untrained.setLearn(true);
		try {
			both.chat(untrained);
			throw new AssertionError("an untrained transformer should be rejected");
		} catch (IllegalStateException expected) {
			// 409
		}
		assertEquals(store.dimension(), 0L);
	}

	@Test
	public void autoUsesATransformerTrainedByTheSameRequest() {
		GraphLanguageModelService both = withTransformer();
		ChatLlmRequest request = greedy("the quick brown fox jumps over the lazy dog .");
		request.setLearn(true);
		request.setMaxTokens(1);

		assertEquals(both.chat(request).getEngine(), "transformer");
	}

	@Test
	public void learnTrainsTheTransformerOnTheSameText() {
		GraphLanguageModelService both = withTransformer();

		LearnResult result = both.learn("the cat sat on the mat .", 2, 10);

		assertNotNull(result.getTransformer());
		assertEquals(result.getTransformer().getSteps(), 10);
		assertEquals(result.getTransformer().getVocabSize(), 6);
		assertEquals(store.edges.get("the").get("cat")[0], 1L, "the graph still learns");
	}

	@Test
	public void graphOnlyServiceReportsNoTransformerTraining() {
		assertNull(service.learn("a b", 1).getTransformer());
	}

	@Test
	public void autoUsesTheTransformerOnceTrained() {
		GraphLanguageModelService both = withTransformer();
		both.learn("the quick brown fox jumps over the lazy dog .", 4, 0);
		assertEquals(both.chat(greedy("the quick")).getEngine(), "graph", "untrained transformer falls back");

		both.learn("the quick brown fox jumps over the lazy dog .", 4, 200);
		ChatResult result = both.chat(greedy("the quick"));

		assertEquals(result.getEngine(), "transformer");
		assertEquals(result.getReply(), "brown fox jumps over the lazy dog.");
	}

	@Test
	public void requestCanPinTheGraphEngine() {
		GraphLanguageModelService both = withTransformer();
		both.learn("a b c .", 2, 20);
		ChatLlmRequest request = greedy("a");
		request.setEngine("graph");

		assertEquals(both.chat(request).getEngine(), "graph");
	}

	@Test(expectedExceptions = IllegalStateException.class)
	public void requestingAnUntrainedTransformerConflicts() {
		GraphLanguageModelService both = withTransformer();
		both.learn("a b c", 2, 0);
		ChatLlmRequest request = greedy("a");
		request.setEngine("transformer");
		both.chat(request);
	}

	@Test(expectedExceptions = IllegalStateException.class)
	public void requestingADisabledTransformerConflicts() {
		service.learn("a b c", 2);
		ChatLlmRequest request = greedy("a");
		request.setEngine("transformer");
		service.chat(request);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void unknownEngineIsRejectedBeforeLearning() {
		ChatLlmRequest request = greedy("x y");
		request.setEngine("gpt-9");
		request.setLearn(true);
		try {
			service.chat(request);
		} finally {
			assertTrue(store.edges.isEmpty());
		}
	}

	@Test
	public void transformerRepliesCanIncludeAttention() {
		GraphLanguageModelService both = withTransformer();
		both.learn("a b c d .", 2, 30);
		ChatLlmRequest request = greedy("a b");
		request.setMaxTokens(2);
		request.setIncludeAttention(true);

		ChatResult result = both.chat(request);

		assertEquals(result.getAttention().size(), result.getTokens().size());
		assertTrue(result.getAttention().get(0).get(0).containsKey("weight"));
	}

	@Test
	public void trainRehearsesWithoutNewText() {
		GraphLanguageModelService both = withTransformer();
		both.learn("a b c", 2, 1);

		assertEquals(both.train(7).getSteps(), 7);
	}

	@Test(expectedExceptions = IllegalStateException.class)
	public void trainWithoutTransformerConflicts() {
		service.train(5);
	}
}

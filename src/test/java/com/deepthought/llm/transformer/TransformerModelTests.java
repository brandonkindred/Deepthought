package com.deepthought.llm.transformer;

import static org.testng.Assert.assertEquals;
import static org.testng.Assert.assertNull;
import static org.testng.Assert.assertTrue;

import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.testng.annotations.Test;

@Test(groups = "Regression")
public class TransformerModelTests {

	private static TransformerConfig tiny() {
		return new TransformerConfig(8, 2, 2, 6, 1e-2, 4, 100, 16, 7L);
	}

	private static TransformerModel modelWith(String... tokens) {
		TransformerModel model = new TransformerModel(tiny());
		model.addTokens(Arrays.asList(tokens));
		return model;
	}

	/**
	 * Compares every analytic gradient with a central finite difference. This is the test
	 *  that keeps the hand-written backward pass honest.
	 */
	@Test
	public void analyticGradientsMatchFiniteDifferences() {
		TransformerModel model = modelWith("a", "b", "c", "d", "e");
		int[] sequence = { 0, 3, 1, 4, 2, 2, 0 };
		// move LayerNorm gains/biases away from 1/0 so their gradients are exercised generically
		java.util.Random random = new java.util.Random(11);
		for (TransformerModel.Param p : model.parameters()) {
			for (int i = 0; i < p.w.length; i++) {
				p.w[i] += random.nextGaussian() * 0.1;
			}
		}
		model.accumulateGradients(sequence);

		double eps = 1e-5;
		double worst = 0.0;
		String worst_at = "";
		for (TransformerModel.Param p : model.parameters()) {
			for (int i = 0; i < p.w.length; i++) {
				double original = p.w[i];
				p.w[i] = original + eps;
				double plus = model.loss(sequence);
				p.w[i] = original - eps;
				double minus = model.loss(sequence);
				p.w[i] = original;
				double numeric = (plus - minus) / (2 * eps);
				double analytic = p.g[i];
				double error = Math.abs(numeric - analytic) / Math.max(1e-6, Math.abs(numeric) + Math.abs(analytic));
				if (Math.abs(numeric - analytic) > 1e-7 && error > worst) {
					worst = error;
					worst_at = p.name + "[" + i + "] numeric=" + numeric + " analytic=" + analytic;
				}
			}
		}
		assertTrue(worst < 1e-4, "worst relative gradient error " + worst + " at " + worst_at);
	}

	@Test
	public void trainingDrivesLossDownAndMemorizesASequence() {
		TransformerModel model = modelWith("the", "cat", "sat", "on", "mat", ".");
		int[] sequence = { 0, 1, 2, 3, 0, 4, 5 };
		List<int[]> batch = new ArrayList<>();
		batch.add(sequence);

		double first = model.trainStep(batch);
		double last = first;
		for (int i = 0; i < 300; i++) {
			last = model.trainStep(batch);
		}

		assertTrue(last < first / 10, "loss " + first + " -> " + last);
		double[] next = model.nextTokenProbabilities(new int[] { 0, 1, 2, 3, 0 });  // the cat sat on the
		assertEquals(argmax(next), 4);  // mat
		assertEquals(model.trainedSteps(), 301);
	}

	@Test
	public void attentionIsCausalAndSumsToOne() {
		TransformerModel model = modelWith("a", "b", "c");
		double[][] prediction = model.predict(new int[] { 0, 1, 2, 1 });

		double sum = 0.0;
		for (double w : prediction[1]) {
			sum += w;
		}
		assertEquals(prediction[1].length, 4);
		assertEquals(sum, 1.0, 1e-9);
		assertEquals(Arrays.stream(prediction[0]).sum(), 1.0, 1e-9);
	}

	@Test
	public void onlyTheLastBlockSizeTokensAreAttended() {
		TransformerModel model = modelWith("a", "b", "c");
		int[] long_context = { 2, 2, 2, 0, 1, 2, 0, 1, 2 };   // 9 > block size 6
		int[] tail = Arrays.copyOfRange(long_context, 3, 9);
		assertEquals(model.predict(long_context)[0], model.predict(tail)[0]);
	}

	@Test
	public void growingTheVocabularyKeepsExistingEmbeddings() {
		TransformerModel model = modelWith("a", "b");
		double[] before = model.embedding("a");

		int added = model.addTokens(Arrays.asList("b", "c", "d"));

		assertEquals(added, 2);
		assertEquals(model.vocabSize(), 4);
		assertEquals(model.embedding("a"), before);
		assertEquals(model.idOf("d"), 3);
		assertNull(model.embedding("zebra"));
	}

	@Test
	public void vocabularyStopsAtMaxVocab() {
		TransformerModel model = new TransformerModel(new TransformerConfig(8, 2, 1, 4, 1e-2, 1, 3, 0, 1L));
		model.addTokens(Arrays.asList("a", "b", "c", "d", "e"));

		assertEquals(model.vocabSize(), 3);
		assertEquals(model.idOf("d"), -1);
	}

	@Test
	public void checkpointRoundTripPreservesPredictions() throws Exception {
		TransformerModel model = modelWith("x", "y", "z");
		List<int[]> batch = new ArrayList<>();
		batch.add(new int[] { 0, 1, 2, 0, 1, 2 });
		for (int i = 0; i < 20; i++) {
			model.trainStep(batch);
		}
		ByteArrayOutputStream bytes = new ByteArrayOutputStream();
		model.write(new DataOutputStream(bytes));

		TransformerModel restored = TransformerModel.read(
				new DataInputStream(new ByteArrayInputStream(bytes.toByteArray())), TransformerConfig.defaults());

		assertEquals(restored.vocabulary(), model.vocabulary());
		assertEquals(restored.trainedSteps(), 20);
		assertEquals(restored.config().getDModel(), 8, "shape comes from the checkpoint");
		double[] a = model.nextTokenProbabilities(new int[] { 0, 1 });
		double[] b = restored.nextTokenProbabilities(new int[] { 0, 1 });
		for (int i = 0; i < a.length; i++) {
			assertEquals(b[i], a[i], 1e-4);   // weights are saved as 32-bit floats
		}
	}

	private static int argmax(double[] values) {
		int best = 0;
		for (int i = 1; i < values.length; i++) {
			if (values[i] > values[best]) {
				best = i;
			}
		}
		return best;
	}

	// ---- parallel training ----

	private static TransformerModel threaded(int threads, String... tokens) {
		TransformerModel model = new TransformerModel(new TransformerConfig(8, 2, 2, 6, 1e-2, 4, 100, 16, 7L, threads));
		model.addTokens(Arrays.asList(tokens));
		return model;
	}

	private static List<int[]> batchOf(int size, int vocab, long seed) {
		java.util.Random random = new java.util.Random(seed);
		List<int[]> batch = new ArrayList<>();
		for (int b = 0; b < size; b++) {
			int[] seq = new int[2 + random.nextInt(6)];   // uneven lengths, so slices differ in work
			for (int i = 0; i < seq.length; i++) {
				seq[i] = random.nextInt(vocab);
			}
			batch.add(seq);
		}
		return batch;
	}

	@Test
	public void parallelGradientsEqualSerialGradients() {
		TransformerModel serial = threaded(1, "a", "b", "c", "d", "e");
		TransformerModel parallel = threaded(4, "a", "b", "c", "d", "e");
		List<int[]> batch = batchOf(7, 5, 3);   // 7 items over 4 workers: uneven slices

		double serial_loss = serial.trainStep(batch);
		double parallel_loss = parallel.trainStep(batch);

		assertEquals(parallel_loss, serial_loss, 1e-12);
		for (int i = 0; i < serial.parameters().size(); i++) {
			double[] s = serial.parameters().get(i).g;
			double[] p = parallel.parameters().get(i).g;
			for (int j = 0; j < s.length; j++) {
				assertEquals(p[j], s[j], 1e-12, serial.parameters().get(i).name + "[" + j + "]");
			}
		}
	}

	@Test
	public void parallelTrainingIsDeterministicForAThreadCount() {
		TransformerModel first = threaded(3, "a", "b", "c", "d");
		TransformerModel second = threaded(3, "a", "b", "c", "d");

		for (int step = 0; step < 20; step++) {
			List<int[]> batch = batchOf(6, 4, step);
			assertEquals(Double.doubleToLongBits(first.trainStep(batch)),
					Double.doubleToLongBits(second.trainStep(batch)));
		}
		for (int i = 0; i < first.parameters().size(); i++) {
			assertEquals(first.parameters().get(i).w, second.parameters().get(i).w);
		}
	}

	@Test
	public void workerBuffersFollowVocabularyGrowth() {
		TransformerModel serial = threaded(1, "a", "b");
		TransformerModel parallel = threaded(2, "a", "b");
		serial.trainStep(batchOf(4, 2, 1));
		parallel.trainStep(batchOf(4, 2, 1));

		serial.addTokens(Arrays.asList("c", "d", "e"));
		parallel.addTokens(Arrays.asList("c", "d", "e"));
		double s = serial.trainStep(batchOf(4, 5, 2));
		double p = parallel.trainStep(batchOf(4, 5, 2));

		assertEquals(p, s, 1e-9);
	}

	@Test
	public void moreThreadsThanSequencesIsFine() {
		TransformerModel model = threaded(16, "a", "b", "c");
		List<int[]> batch = new ArrayList<>();
		batch.add(new int[] { 0, 1, 2 });
		batch.add(new int[] { 2 });   // no prediction: skipped, not a worker

		assertTrue(model.trainStep(batch) > 0.0);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void negativeThreadsAreRejected() {
		new TransformerConfig(8, 2, 1, 4, 1e-2, 1, 10, 0, 1L, -1);
	}

	// ---- KV cache ----

	private static TransformerModel trainedTiny() {
		TransformerModel model = modelWith("a", "b", "c", "d", "e");
		for (int step = 0; step < 15; step++) {
			model.trainStep(Arrays.asList(new int[] { 0, 3, 1, 4, 2, 2, 0 }, new int[] { 4, 4, 1, 0 }));
		}
		return model;
	}

	@Test
	public void extendingTheCacheMatchesAFullForwardPass() {
		TransformerModel model = trainedTiny();
		int[] tokens = { 2, 0, 4, 1, 3, 3 };   // exactly block_size 6
		TransformerModel.KVCache cache = model.newCache();

		double[] probs = model.prime(cache, new int[] { tokens[0] });
		for (int n = 1; n <= tokens.length; n++) {
			double[][] full = model.predict(Arrays.copyOf(tokens, n));
			assertEquals(probs, full[0], "distribution after " + n + " tokens");
			assertEquals(cache.attention(), full[1], "attention after " + n + " tokens");
			assertEquals(cache.length(), n);
			if (n < tokens.length) {
				probs = model.extend(cache, tokens[n]);
			}
		}
		assertTrue(cache.isFull());
	}

	@Test
	public void primingALongContextKeepsTheLastBlock() {
		TransformerModel model = trainedTiny();
		int[] context = { 0, 1, 2, 3, 4, 0, 1, 2, 3 };
		TransformerModel.KVCache cache = model.newCache();

		assertEquals(model.prime(cache, context), model.predict(context)[0]);
		assertEquals(cache.length(), 6);
	}

	@Test(expectedExceptions = IllegalStateException.class)
	public void extendingAFullCacheIsRefused() {
		TransformerModel model = trainedTiny();
		TransformerModel.KVCache cache = model.newCache();
		model.prime(cache, new int[] { 0, 1, 2, 3, 4, 0 });
		model.extend(cache, 1);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void cacheSlideBeyondTheBlockIsRejected() {
		new TransformerConfig(8, 2, 1, 4, 1e-2, 1, 10, 0, 1L, 0, 5);
	}

	// ---- checkpoint format ----

	@Test
	public void checkpointKeepsTokensLongerThanWriteUtfAllows() throws Exception {
		StringBuilder huge = new StringBuilder();
		for (int i = 0; i < 70_000; i++) {
			huge.append('a');
		}
		TransformerModel model = modelWith(huge.toString(), "naïve", "日本", "x");
		ByteArrayOutputStream bytes = new ByteArrayOutputStream();
		model.write(new DataOutputStream(bytes));

		TransformerModel restored = TransformerModel.read(
				new DataInputStream(new ByteArrayInputStream(bytes.toByteArray())), tiny());

		assertEquals(restored.vocabulary(), model.vocabulary());
		assertEquals(restored.idOf("日本"), 2);
	}

	@Test
	public void versionOneCheckpointsStillLoad() throws Exception {
		TransformerModel model = modelWith("x", "y", "z");
		ByteArrayOutputStream bytes = new ByteArrayOutputStream();
		DataOutputStream out = new DataOutputStream(bytes);
		// the version 1 layout, as the first release wrote it
		out.writeInt(1);
		out.writeInt(8);
		out.writeInt(2);
		out.writeInt(2);
		out.writeInt(6);
		out.writeLong(0);
		out.writeInt(3);
		for (String token : model.vocabulary()) {
			out.writeUTF(token);
		}
		for (TransformerModel.Param p : model.parameters()) {
			out.writeUTF(p.name);
			out.writeInt(p.w.length);
			for (double w : p.w) {
				out.writeFloat((float) w);
			}
		}

		TransformerModel restored = TransformerModel.read(
				new DataInputStream(new ByteArrayInputStream(bytes.toByteArray())), tiny());

		assertEquals(restored.vocabulary(), Arrays.asList("x", "y", "z"));
		assertEquals(restored.nextTokenProbabilities(new int[] { 0, 1 })[2],
				model.nextTokenProbabilities(new int[] { 0, 1 })[2], 1e-4);
	}
}

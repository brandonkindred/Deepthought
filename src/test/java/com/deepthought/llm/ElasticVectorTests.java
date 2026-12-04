package com.deepthought.llm;

import static org.testng.Assert.assertEquals;

import java.util.HashMap;
import java.util.Map;

import org.testng.annotations.Test;

@Test(groups = "Regression")
public class ElasticVectorTests {

	private static ElasticVector vector(long dimension, double... pairs) {
		Map<Long, Double> components = new HashMap<>();
		for (int i = 0; i < pairs.length; i += 2) {
			components.put((long) pairs[i], pairs[i + 1]);
		}
		return ElasticVector.of(dimension, components);
	}

	@Test
	public void sortsComponentsAndFillsMissingIndicesWithZero() {
		ElasticVector v = vector(6, 4, 0.4, 1, 0.1, 3, 0.3);

		assertEquals(v.getIndices(), new long[] { 1, 3, 4 });
		assertEquals(v.getValues(), new double[] { 0.1, 0.3, 0.4 });
		assertEquals(v.toDense(), new double[] { 0.0, 0.1, 0.0, 0.3, 0.4, 0.0 });
		assertEquals(v.get(2), 0.0);
	}

	@Test
	public void dropsZeroComponents() {
		assertEquals(vector(3, 0, 0.0, 2, 1.0).getNonZeroCount(), 1);
	}

	@Test(expectedExceptions = IllegalArgumentException.class)
	public void rejectsIndexOutsideDimension() {
		vector(3, 3, 1.0);
	}

	@Test
	public void dotAndCosineWalkOnlySharedIndices() {
		ElasticVector a = vector(5, 0, 1.0, 2, 2.0);
		ElasticVector b = vector(5, 2, 3.0, 4, 4.0);

		assertEquals(a.dot(b), 6.0, 1e-12);
		assertEquals(a.cosine(b), 6.0 / (Math.sqrt(5) * 5.0), 1e-12);
		assertEquals(a.cosine(ElasticVector.empty(5)), 0.0);
	}

	@Test
	public void normalizes() {
		ElasticVector v = vector(4, 0, 3.0, 1, 1.0);

		assertEquals(v.normalizeL1().getValues(), new double[] { 0.75, 0.25 });
		assertEquals(v.normalizeL2().norm(), 1.0, 1e-12);
	}
}

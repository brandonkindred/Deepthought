package com.deepthought.llm;

import java.util.Arrays;
import java.util.Map;
import java.util.TreeMap;

/**
 * Immutable sparse vector over the vocabulary of the graph language model.
 *
 * A token's vector is not stored anywhere as an array. Its non-zero components live on the
 *  token's outgoing edges, one edge per connected token, and the component's position is the
 *  connected token's {@code vector_index}. Building the vector means gathering those edges,
 *  sorting them by index and placing them into a vector as wide as the vocabulary. Every
 *  index without an edge is zero, so only the non-zero entries are ever held in memory;
 *  {@link #toDense()} materializes the full-width form on request.
 */
public final class ElasticVector {

	private final long dimension;
	private final long[] indices;
	private final double[] values;

	private ElasticVector(long dimension, long[] indices, double[] values) {
		this.dimension = dimension;
		this.indices = indices;
		this.values = values;
	}

	/**
	 * Builds a vector from index/value pairs in any order. Pairs with the same index are
	 *  summed; zero components are dropped.
	 *
	 * @throws IllegalArgumentException if an index falls outside {@code [0, dimension)}
	 */
	public static ElasticVector of(long dimension, Map<Long, Double> components) {
		if (dimension < 0) {
			throw new IllegalArgumentException("dimension cannot be negative");
		}
		TreeMap<Long, Double> sorted = new TreeMap<>();
		for (Map.Entry<Long, Double> entry : components.entrySet()) {
			long index = entry.getKey();
			if (index < 0 || index >= dimension) {
				throw new IllegalArgumentException("index " + index + " is outside dimension " + dimension);
			}
			double value = entry.getValue() == null ? 0.0 : entry.getValue();
			sorted.merge(index, value, Double::sum);
		}
		sorted.values().removeIf(v -> v == 0.0);

		long[] indices = new long[sorted.size()];
		double[] values = new double[sorted.size()];
		int i = 0;
		for (Map.Entry<Long, Double> entry : sorted.entrySet()) {
			indices[i] = entry.getKey();
			values[i] = entry.getValue();
			i++;
		}
		return new ElasticVector(dimension, indices, values);
	}

	public static ElasticVector empty(long dimension) {
		return new ElasticVector(dimension, new long[0], new double[0]);
	}

	/** Width of the full vector: the size of the vocabulary when the vector was built. */
	public long getDimension() {
		return dimension;
	}

	/** Number of non-zero components, i.e. the number of edges the vector was built from. */
	public int getNonZeroCount() {
		return indices.length;
	}

	/** Indices of the non-zero components, in ascending order. */
	public long[] getIndices() {
		return indices.clone();
	}

	/** Values of the non-zero components, aligned with {@link #getIndices()}. */
	public double[] getValues() {
		return values.clone();
	}

	/** Value at {@code index}; zero where the token has no edge. */
	public double get(long index) {
		int position = Arrays.binarySearch(indices, index);
		return position >= 0 ? values[position] : 0.0;
	}

	public double sum() {
		double total = 0.0;
		for (double v : values) {
			total += v;
		}
		return total;
	}

	public double norm() {
		double total = 0.0;
		for (double v : values) {
			total += v * v;
		}
		return Math.sqrt(total);
	}

	/** Returns this vector divided by the sum of its components (a distribution when all are non-negative). */
	public ElasticVector normalizeL1() {
		return scale(sum());
	}

	/** Returns this vector divided by its Euclidean length. */
	public ElasticVector normalizeL2() {
		return scale(norm());
	}

	private ElasticVector scale(double divisor) {
		if (divisor == 0.0) {
			return this;
		}
		double[] scaled = new double[values.length];
		for (int i = 0; i < values.length; i++) {
			scaled[i] = values[i] / divisor;
		}
		return new ElasticVector(dimension, indices, scaled);
	}

	/** Dot product, walking only the non-zero components of both vectors. */
	public double dot(ElasticVector other) {
		double total = 0.0;
		int i = 0;
		int j = 0;
		while (i < indices.length && j < other.indices.length) {
			if (indices[i] == other.indices[j]) {
				total += values[i] * other.values[j];
				i++;
				j++;
			} else if (indices[i] < other.indices[j]) {
				i++;
			} else {
				j++;
			}
		}
		return total;
	}

	/** Cosine similarity; zero when either vector is empty. */
	public double cosine(ElasticVector other) {
		double denominator = norm() * other.norm();
		return denominator == 0.0 ? 0.0 : dot(other) / denominator;
	}

	/**
	 * Materializes the full-width vector: every index without an edge is zero.
	 *
	 * @throws IllegalStateException if the dimension does not fit in a Java array
	 */
	public double[] toDense() {
		if (dimension > Integer.MAX_VALUE - 8) {
			throw new IllegalStateException("dimension " + dimension + " is too large for a dense vector");
		}
		double[] dense = new double[(int) dimension];
		for (int i = 0; i < indices.length; i++) {
			dense[(int) indices[i]] = values[i];
		}
		return dense;
	}
}

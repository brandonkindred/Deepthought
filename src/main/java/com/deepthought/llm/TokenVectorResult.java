package com.deepthought.llm;

import java.util.List;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/**
 * A token's elastic vector as assembled from its edges. The sparse form lists only indices
 *  that have an edge; every other index in {@code [0, dimension)} is zero.
 */
@JsonInclude(JsonInclude.Include.NON_NULL)
public final class TokenVectorResult {

	private final String token;
	private final long index;
	private final int offset;
	private final String normalize;
	private final ElasticVector vector;
	private final List<String> neighbors;
	private final boolean include_dense;

	public TokenVectorResult(String token, long index, int offset, String normalize, ElasticVector vector,
			List<String> neighbors, boolean include_dense) {
		this.token = token;
		this.index = index;
		this.offset = offset;
		this.normalize = normalize;
		this.vector = vector;
		this.neighbors = neighbors;
		this.include_dense = include_dense;
	}

	@Schema(description = "Token the vector belongs to", example = "cat")
	@JsonProperty("token")
	public String getToken() {
		return token;
	}

	@Schema(description = "The token's own position in every vector", example = "7")
	@JsonProperty("index")
	public long getIndex() {
		return index;
	}

	@Schema(description = "0 for the distance-decayed weight; d for raw counts at exactly d positions ahead", example = "0")
	@JsonProperty("offset")
	public int getOffset() {
		return offset;
	}

	@Schema(description = "Normalization applied: none, l1 or l2", example = "none")
	@JsonProperty("normalize")
	public String getNormalize() {
		return normalize;
	}

	@Schema(description = "Full width of the vector (vocabulary size)", example = "1042")
	@JsonProperty("dimension")
	public long getDimension() {
		return vector.getDimension();
	}

	@Schema(description = "Number of non-zero components (edges)", example = "5")
	@JsonProperty("non_zero")
	public int getNonZero() {
		return vector.getNonZeroCount();
	}

	@Schema(description = "Indices of non-zero components, ascending")
	@JsonProperty("indices")
	public long[] getIndices() {
		return vector.getIndices();
	}

	@Schema(description = "Values of non-zero components, aligned with indices")
	@JsonProperty("values")
	public double[] getValues() {
		return vector.getValues();
	}

	@Schema(description = "Token at each non-zero index, aligned with indices")
	@JsonProperty("tokens")
	public List<String> getNeighbors() {
		return neighbors;
	}

	@Schema(description = "Full-width vector with zeros where no edge exists; only when dense=true")
	@JsonProperty("dense")
	public double[] getDense() {
		return include_dense ? vector.toDense() : null;
	}
}

package com.deepthought.llm;

import com.deepthought.llm.transformer.TrainingResult;
import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** Outcome of learning one piece of text. */
@JsonInclude(JsonInclude.Include.NON_NULL)
public final class LearnResult {

	private final int token_count;
	private final int unique_tokens;
	private final int new_tokens;
	private final int edges_updated;
	private final int window;
	private final long dimension;
	private final TrainingResult transformer;

	public LearnResult(int token_count, int unique_tokens, int new_tokens, int edges_updated, int window, long dimension) {
		this(token_count, unique_tokens, new_tokens, edges_updated, window, dimension, null);
	}

	public LearnResult(int token_count, int unique_tokens, int new_tokens, int edges_updated, int window, long dimension,
			TrainingResult transformer) {
		this.transformer = transformer;
		this.token_count = token_count;
		this.unique_tokens = unique_tokens;
		this.new_tokens = new_tokens;
		this.edges_updated = edges_updated;
		this.window = window;
		this.dimension = dimension;
	}

	@Schema(description = "Tokens in the text", example = "12")
	@JsonProperty("token_count")
	public int getTokenCount() {
		return token_count;
	}

	@Schema(description = "Distinct tokens in the text", example = "9")
	@JsonProperty("unique_tokens")
	public int getUniqueTokens() {
		return unique_tokens;
	}

	@Schema(description = "Tokens seen for the first time; each widened every vector by one", example = "3")
	@JsonProperty("new_tokens")
	public int getNewTokens() {
		return new_tokens;
	}

	@Schema(description = "Distinct PRECEDES edges created or strengthened", example = "38")
	@JsonProperty("edges_updated")
	public int getEdgesUpdated() {
		return edges_updated;
	}

	@Schema(description = "Co-occurrence window used, in tokens", example = "4")
	@JsonProperty("window")
	public int getWindow() {
		return window;
	}

	@Schema(description = "Vocabulary size after learning: the width of every token vector", example = "1042")
	@JsonProperty("dimension")
	public long getDimension() {
		return dimension;
	}

	@Schema(description = "Transformer training on this text; absent when the transformer is disabled")
	@JsonProperty("transformer")
	public TrainingResult getTransformer() {
		return transformer;
	}
}

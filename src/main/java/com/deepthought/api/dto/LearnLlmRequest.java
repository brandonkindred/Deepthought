package com.deepthought.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** Request body for {@code POST /learn-llm}. */
public class LearnLlmRequest {

	@Schema(description = "Text to learn from", example = "The cat sat on the mat. The dog sat on the rug.", required = true)
	private String text;

	@Schema(description = "How many following tokens each token is linked to (1-16)", example = "4", defaultValue = "4")
	private Integer window;

	@Schema(description = "Transformer optimizer steps (0-5000); omit to size the budget to the text, 0 to skip training", example = "64")
	private Integer transformer_steps;

	public LearnLlmRequest() {}

	public LearnLlmRequest(String text, Integer window) {
		this.text = text;
		this.window = window;
	}

	@JsonProperty("text")
	public String getText() {
		return text;
	}

	public void setText(String text) {
		this.text = text;
	}

	@JsonProperty("window")
	public Integer getWindow() {
		return window;
	}

	public void setWindow(Integer window) {
		this.window = window;
	}

	@JsonProperty("transformer_steps")
	public Integer getTransformerSteps() {
		return transformer_steps;
	}

	@JsonProperty("transformer_steps")
	public void setTransformerSteps(Integer transformer_steps) {
		this.transformer_steps = transformer_steps;
	}
}

package com.deepthought.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** Request body for {@code POST /learn-llm}. */
public class LearnLlmRequest {

	@Schema(description = "Text to learn from", example = "The cat sat on the mat. The dog sat on the rug.", required = true)
	private String text;

	@Schema(description = "How many following tokens each token is linked to (1-16)", example = "4", defaultValue = "4")
	private Integer window;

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
}

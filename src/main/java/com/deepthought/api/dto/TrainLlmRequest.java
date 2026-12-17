package com.deepthought.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** Request body for {@code POST /train-llm}. */
public class TrainLlmRequest {

	@Schema(description = "Optimizer steps over the replay buffer (1-5000)", example = "200", required = true)
	private Integer steps;

	public TrainLlmRequest() {}

	public TrainLlmRequest(Integer steps) {
		this.steps = steps;
	}

	@JsonProperty("steps")
	public Integer getSteps() {
		return steps;
	}

	public void setSteps(Integer steps) {
		this.steps = steps;
	}
}

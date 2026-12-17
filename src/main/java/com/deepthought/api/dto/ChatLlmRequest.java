package com.deepthought.api.dto;

import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** Request body for {@code POST /chat-llm}. Every field but {@code prompt} is optional. */
public class ChatLlmRequest {

	@Schema(description = "Prompt to continue", example = "the cat", required = true)
	private String prompt;

	@Schema(description = "Maximum tokens to generate (1-500)", example = "40", defaultValue = "40")
	private Integer max_tokens;

	@Schema(description = "Graph engine: how many trailing tokens vote on the next token (1-16), match the learning window. Both engines: the span the repetition penalty looks back over", example = "4", defaultValue = "4")
	private Integer context_window;

	@Schema(description = "Sampling temperature; 0 picks the most probable token every step", example = "0.7", defaultValue = "0.7")
	private Double temperature;

	@Schema(description = "Sample only among the k most probable tokens (0 = no limit)", example = "40", defaultValue = "40")
	private Integer top_k;

	@Schema(description = "Divides the score of tokens already in the context window (1 = off)", example = "1.3", defaultValue = "1.3")
	private Double repetition_penalty;

	@Schema(description = "Stop after emitting . ! or ?", example = "true", defaultValue = "true")
	private Boolean stop_at_sentence_end;

	@Schema(description = "PRNG seed for reproducible sampling", example = "42")
	private Long random_seed;

	@Schema(description = "Also learn the prompt text before replying", example = "false", defaultValue = "false")
	private Boolean learn;

	@Schema(description = "Return the top candidates considered at each step", example = "false", defaultValue = "false")
	private Boolean include_candidates;

	@Schema(description = "auto (transformer once trained, else graph), transformer or graph", example = "auto", defaultValue = "auto")
	private String engine;

	@Schema(description = "Return, per step, the context tokens the transformer attended to most (empty lists for the graph engine)", example = "false", defaultValue = "false")
	private Boolean include_attention;

	public ChatLlmRequest() {}

	public ChatLlmRequest(String prompt) {
		this.prompt = prompt;
	}

	@JsonProperty("prompt")
	public String getPrompt() { return prompt; }
	public void setPrompt(String prompt) { this.prompt = prompt; }

	@JsonProperty("max_tokens")
	public Integer getMaxTokens() { return max_tokens; }
	@JsonProperty("max_tokens")
	public void setMaxTokens(Integer max_tokens) { this.max_tokens = max_tokens; }

	@JsonProperty("context_window")
	public Integer getContextWindow() { return context_window; }
	@JsonProperty("context_window")
	public void setContextWindow(Integer context_window) { this.context_window = context_window; }

	@JsonProperty("temperature")
	public Double getTemperature() { return temperature; }
	public void setTemperature(Double temperature) { this.temperature = temperature; }

	@JsonProperty("top_k")
	public Integer getTopK() { return top_k; }
	@JsonProperty("top_k")
	public void setTopK(Integer top_k) { this.top_k = top_k; }

	@JsonProperty("repetition_penalty")
	public Double getRepetitionPenalty() { return repetition_penalty; }
	@JsonProperty("repetition_penalty")
	public void setRepetitionPenalty(Double repetition_penalty) { this.repetition_penalty = repetition_penalty; }

	@JsonProperty("stop_at_sentence_end")
	public Boolean getStopAtSentenceEnd() { return stop_at_sentence_end; }
	@JsonProperty("stop_at_sentence_end")
	public void setStopAtSentenceEnd(Boolean stop_at_sentence_end) { this.stop_at_sentence_end = stop_at_sentence_end; }

	@JsonProperty("random_seed")
	public Long getRandomSeed() { return random_seed; }
	@JsonProperty("random_seed")
	public void setRandomSeed(Long random_seed) { this.random_seed = random_seed; }

	@JsonProperty("learn")
	public Boolean getLearn() { return learn; }
	public void setLearn(Boolean learn) { this.learn = learn; }

	@JsonProperty("include_candidates")
	public Boolean getIncludeCandidates() { return include_candidates; }
	@JsonProperty("include_candidates")
	public void setIncludeCandidates(Boolean include_candidates) { this.include_candidates = include_candidates; }

	@JsonProperty("engine")
	public String getEngine() { return engine; }
	public void setEngine(String engine) { this.engine = engine; }

	@JsonProperty("include_attention")
	public Boolean getIncludeAttention() { return include_attention; }
	@JsonProperty("include_attention")
	public void setIncludeAttention(Boolean include_attention) { this.include_attention = include_attention; }
}

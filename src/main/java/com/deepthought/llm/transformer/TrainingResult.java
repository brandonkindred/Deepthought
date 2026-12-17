package com.deepthought.llm.transformer;

import com.fasterxml.jackson.annotation.JsonInclude;
import com.fasterxml.jackson.annotation.JsonProperty;

import io.swagger.v3.oas.annotations.media.Schema;

/** What one round of transformer training did. */
@JsonInclude(JsonInclude.Include.NON_NULL)
public final class TrainingResult {

	private final int steps;
	private final Double initial_loss;
	private final Double final_loss;
	private final int vocab_size;
	private final int new_tokens;
	private final long parameters;
	private final long trained_steps;
	private final int replay_tokens;
	private final Double validation_loss;
	private final boolean stopped_early;
	private final long millis;

	public TrainingResult(int steps, Double initial_loss, Double final_loss, int vocab_size, int new_tokens,
			long parameters, long trained_steps, int replay_tokens, Double validation_loss, boolean stopped_early,
			long millis) {
		this.steps = steps;
		this.initial_loss = initial_loss;
		this.final_loss = final_loss;
		this.vocab_size = vocab_size;
		this.new_tokens = new_tokens;
		this.parameters = parameters;
		this.trained_steps = trained_steps;
		this.replay_tokens = replay_tokens;
		this.validation_loss = validation_loss;
		this.stopped_early = stopped_early;
		this.millis = millis;
	}

	@Schema(description = "Optimizer steps run in this round", example = "64")
	@JsonProperty("steps")
	public int getSteps() { return steps; }

	@Schema(description = "Mean cross-entropy of the first step's batch (nats per token); absent when no steps ran", example = "4.81")
	@JsonProperty("initial_loss")
	public Double getInitialLoss() { return initial_loss; }

	@Schema(description = "Mean cross-entropy of the last step's batch (nats per token); absent when no steps ran", example = "0.42")
	@JsonProperty("final_loss")
	public Double getFinalLoss() { return final_loss; }

	@Schema(description = "Tokens the transformer can read and emit", example = "1042")
	@JsonProperty("vocab_size")
	public int getVocabSize() { return vocab_size; }

	@Schema(description = "Tokens that received an embedding in this round", example = "3")
	@JsonProperty("new_tokens")
	public int getNewTokens() { return new_tokens; }

	@Schema(description = "Trainable parameters after this round", example = "167000")
	@JsonProperty("parameters")
	public long getParameters() { return parameters; }

	@Schema(description = "Optimizer steps over the model's lifetime", example = "1280")
	@JsonProperty("trained_steps")
	public long getTrainedSteps() { return trained_steps; }

	@Schema(description = "Tokens of learned text kept for rehearsal, so new text doesn't erase old", example = "131072")
	@JsonProperty("replay_tokens")
	public int getReplayTokens() { return replay_tokens; }

	@Schema(description = "Full-softmax loss on held-out text with the weights the round ended on (nats per token); "
			+ "only /train-llm measures it, once enough text has been learned to hold some out", example = "5.61")
	@JsonProperty("validation_loss")
	public Double getValidationLoss() { return validation_loss; }

	@Schema(description = "True when /train-llm stopped before running every requested step because held-out loss "
			+ "had stopped improving", example = "false")
	@JsonProperty("stopped_early")
	public boolean isStoppedEarly() { return stopped_early; }

	@Schema(description = "Wall-clock training time", example = "850")
	@JsonProperty("millis")
	public long getMillis() { return millis; }
}

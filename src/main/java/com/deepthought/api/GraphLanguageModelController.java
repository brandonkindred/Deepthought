package com.deepthought.api;

import java.util.HashMap;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestMethod;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.ResponseBody;
import org.springframework.web.bind.annotation.ResponseStatus;
import org.springframework.web.bind.annotation.RestController;

import com.deepthought.api.dto.ChatLlmRequest;
import com.deepthought.api.dto.LearnLlmRequest;
import com.deepthought.api.dto.TrainLlmRequest;
import com.deepthought.llm.ChatResult;
import com.deepthought.llm.GraphLanguageModelService;
import com.deepthought.llm.LearnResult;
import com.deepthought.llm.TokenVectorResult;
import com.deepthought.llm.transformer.TrainingResult;
import com.deepthought.llm.transformer.TransformerUnavailableException;

import io.swagger.v3.oas.annotations.Operation;
import io.swagger.v3.oas.annotations.media.Schema;

/**
 * Endpoints for the language model: learn from raw text (into the graph and the transformer),
 *  chat against what was learned, keep training the transformer, and inspect any token's
 *  elastic vector. Lives beside the reinforcement-learning endpoints and shares their
 *  {@code Token} nodes, but uses its own {@code PRECEDES} edges, so neither model changes the
 *  other's weights.
 */
@RestController
public class GraphLanguageModelController {
	private static final Logger log = LoggerFactory.getLogger(GraphLanguageModelController.class);

	@Autowired
	private GraphLanguageModelService graph_language_model;

	@Operation(summary = "Learn from text",
			description = "Tokenizes the text, gives each new token a vector index and strengthens a PRECEDES edge "
					+ "from every token to each of the next `window` tokens. Each edge stores counts per distance; "
					+ "tokens that never appear near each other get no edge.",
			tags = { "Graph Language Model" })
	@RequestMapping(value = "/learn-llm", method = RequestMethod.POST,
			consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
	public @ResponseBody LearnResult learn(@RequestBody LearnLlmRequest request) {
		if (request == null) {
			throw new IllegalArgumentException("request body is required");
		}
		return graph_language_model.learn(request.getText(), request.getWindow(), request.getTransformerSteps());
	}

	@Operation(summary = "Keep training the transformer",
			description = "Runs more optimizer steps over the transformer's replay buffer (a uniform sample of every "
					+ "text learned so far) without adding new text. Use it when a reply still reads undertrained.",
			tags = { "Graph Language Model" })
	@RequestMapping(value = "/train-llm", method = RequestMethod.POST,
			consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
	public @ResponseBody TrainingResult train(@RequestBody TrainLlmRequest request) {
		if (request == null || request.getSteps() == null) {
			throw new IllegalArgumentException("steps is required");
		}
		return graph_language_model.train(request.getSteps());
	}

	@Operation(summary = "Continue a prompt",
			description = "Predicts one token at a time. engine=transformer runs the decoder-only transformer over the "
					+ "last block_size tokens; engine=graph lets each of the last `context_window` tokens vote with its "
					+ "PRECEDES edge counts. engine=auto (default) uses the transformer once it has been trained.",
			tags = { "Graph Language Model" })
	@RequestMapping(value = "/chat-llm", method = RequestMethod.POST,
			consumes = MediaType.APPLICATION_JSON_VALUE, produces = MediaType.APPLICATION_JSON_VALUE)
	public @ResponseBody ChatResult chat(@RequestBody ChatLlmRequest request) {
		if (request == null) {
			throw new IllegalArgumentException("request body is required");
		}
		return graph_language_model.chat(request);
	}

	@Operation(summary = "Get a token's elastic vector",
			description = "Gathers the token's outgoing edges, sorts them by target index and places them into a "
					+ "vocabulary-wide vector. Indices without an edge are zero; the sparse form lists only the rest.",
			tags = { "Graph Language Model" })
	@RequestMapping(value = "/vector-llm", method = RequestMethod.GET, produces = MediaType.APPLICATION_JSON_VALUE)
	public @ResponseBody TokenVectorResult vector(
			@Schema(description = "Token to assemble the vector for", example = "cat", required = true)
			@RequestParam(value = "token") String token,
			@Schema(description = "0 for distance-decayed weights; d for raw counts at exactly d tokens ahead", example = "0")
			@RequestParam(value = "offset", required = false, defaultValue = "0") int offset,
			@Schema(description = "none, l1 or l2", example = "none")
			@RequestParam(value = "normalize", required = false, defaultValue = "none") String normalize,
			@Schema(description = "Also return the full-width vector with explicit zeros", example = "false")
			@RequestParam(value = "dense", required = false, defaultValue = "false") boolean dense) {
		TokenVectorResult result = graph_language_model.vector(token, offset, normalize, dense);
		if (result == null) {
			throw new UnknownTokenException(token);
		}
		return result;
	}

	@ExceptionHandler(IllegalArgumentException.class)
	@ResponseStatus(HttpStatus.BAD_REQUEST)
	@ResponseBody
	public Map<String, String> handleIllegalArgument(IllegalArgumentException e) {
		log.debug("rejecting graph language model request: {}", e.getMessage());
		return error(e.getMessage());
	}

	@ExceptionHandler(IllegalStateException.class)
	@ResponseStatus(HttpStatus.CONFLICT)
	@ResponseBody
	public Map<String, String> handleIllegalState(IllegalStateException e) {
		log.debug("graph language model not ready: {}", e.getMessage());
		return error(e.getMessage());
	}

	@ExceptionHandler(TransformerUnavailableException.class)
	@ResponseStatus(HttpStatus.SERVICE_UNAVAILABLE)
	@ResponseBody
	public Map<String, String> handleTransformerUnavailable(TransformerUnavailableException e) {
		log.warn("transformer unavailable: {}", e.getMessage(), e);
		return error(e.getMessage());
	}

	@ExceptionHandler(UnknownTokenException.class)
	@ResponseStatus(HttpStatus.NOT_FOUND)
	@ResponseBody
	public Map<String, String> handleUnknownToken(UnknownTokenException e) {
		return error(e.getMessage());
	}

	private static Map<String, String> error(String message) {
		Map<String, String> body = new HashMap<>();
		body.put("error", message);
		return body;
	}
}

@ResponseStatus(HttpStatus.NOT_FOUND)
class UnknownTokenException extends RuntimeException {
	private static final long serialVersionUID = 1L;

	public UnknownTokenException(String token) {
		super("token '" + token + "' has not been learned");
	}
}

package com.deepthought.config;

import org.neo4j.ogm.session.SessionFactory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

import com.deepthought.llm.transformer.Neo4jTransformerCheckpointStore;
import com.deepthought.llm.transformer.TransformerCheckpointStore;
import com.deepthought.llm.transformer.TransformerConfig;
import com.deepthought.llm.transformer.TransformerEngine;

/**
 * Wires the transformer behind {@code /chat-llm}. Every setting has a default, so nothing
 *  needs configuring; set {@code deepthought.transformer.enabled=false} to serve the graph
 *  engine alone. Shape settings only apply to a model trained from scratch: a saved checkpoint
 *  keeps the shape it was trained with.
 */
@Configuration
@ConditionalOnProperty(name = "deepthought.transformer.enabled", havingValue = "true", matchIfMissing = true)
public class TransformerConfiguration {
	private static Logger log = LoggerFactory.getLogger(TransformerConfiguration.class);

	@Bean
	public TransformerConfig transformerConfig(
			@Value("${deepthought.transformer.d-model:64}") int d_model,
			@Value("${deepthought.transformer.heads:4}") int heads,
			@Value("${deepthought.transformer.layers:2}") int layers,
			@Value("${deepthought.transformer.block-size:32}") int block_size,
			@Value("${deepthought.transformer.learning-rate:0.003}") double learning_rate,
			@Value("${deepthought.transformer.batch-size:8}") int batch_size,
			@Value("${deepthought.transformer.max-vocab:50000}") int max_vocab,
			@Value("${deepthought.transformer.replay-tokens:" + TransformerConfig.DEFAULT_REPLAY_TOKENS + "}") int replay_tokens,
			@Value("${deepthought.transformer.replay-capacity:}") String legacy_replay_capacity,
			@Value("${deepthought.transformer.seed:1234}") long seed,
			@Value("${deepthought.transformer.threads:0}") int threads,
			@Value("${deepthought.transformer.cache-slide:0}") int cache_slide,
			@Value("${deepthought.transformer.sampled-softmax:1024}") int sampled_softmax) {
		if (!legacy_replay_capacity.trim().isEmpty()) {
			// counted 33-token sequences; reading it as tokens would shrink the buffer 33-fold
			log.warn("deepthought.transformer.replay-capacity is no longer read; set deepthought.transformer.replay-tokens "
					+ "(tokens, default {}) instead", TransformerConfig.DEFAULT_REPLAY_TOKENS);
		}
		return new TransformerConfig(d_model, heads, layers, block_size, learning_rate, batch_size, max_vocab,
				replay_tokens, seed, threads, cache_slide, sampled_softmax);
	}

	@Bean
	public TransformerCheckpointStore transformerCheckpointStore(SessionFactory session_factory) {
		return new Neo4jTransformerCheckpointStore(session_factory);
	}

	@Bean
	public TransformerEngine transformerEngine(TransformerConfig config, TransformerCheckpointStore store) {
		return new TransformerEngine(config, store);
	}
}

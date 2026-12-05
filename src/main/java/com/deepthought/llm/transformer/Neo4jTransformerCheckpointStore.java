package com.deepthought.llm.transformer;

import java.util.Base64;
import java.util.HashMap;
import java.util.Map;

import org.neo4j.ogm.session.Session;
import org.neo4j.ogm.session.SessionFactory;
import org.neo4j.ogm.transaction.Transaction;

/**
 * Saves the transformer in the same database as the graph it was trained beside:
 * <pre>
 * (:TransformerModel {name, checkpoint, bytes, vocab_size, trained_steps, updated_at})
 * </pre>
 * The checkpoint is Base64 text so it survives every OGM/driver parameter conversion. A
 *  64-wide model with a 10k-word vocabulary is about 4 MB of text. Last writer wins: two
 *  application instances training at once each keep their own in-memory copy and overwrite
 *  each other's saves.
 */
public class Neo4jTransformerCheckpointStore implements TransformerCheckpointStore {

	private static final String LOAD =
			"MATCH (m:TransformerModel {name: $name}) RETURN m.checkpoint AS checkpoint";

	private static final String SAVE =
			"MERGE (m:TransformerModel {name: $name}) "
			+ "SET m.checkpoint = $checkpoint, m.bytes = $bytes, m.updated_at = timestamp()";

	private final SessionFactory session_factory;

	public Neo4jTransformerCheckpointStore(SessionFactory session_factory) {
		this.session_factory = session_factory;
	}

	@Override
	public byte[] load(String name) {
		Map<String, Object> params = new HashMap<>();
		params.put("name", name);
		Session session = session_factory.openSession();
		for (Map<String, Object> row : session.query(LOAD, params, true).queryResults()) {
			Object checkpoint = row.get("checkpoint");
			if (checkpoint instanceof String) {
				return Base64.getDecoder().decode((String) checkpoint);
			}
		}
		return null;
	}

	@Override
	public void save(String name, byte[] checkpoint) {
		Map<String, Object> params = new HashMap<>();
		params.put("name", name);
		params.put("checkpoint", Base64.getEncoder().encodeToString(checkpoint));
		params.put("bytes", checkpoint.length);
		Session session = session_factory.openSession();
		try (Transaction tx = session.beginTransaction()) {
			session.query(SAVE, params);
			tx.commit();
		}
	}
}

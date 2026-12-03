package com.deepthought.llm;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicBoolean;

import org.neo4j.ogm.model.Result;
import org.neo4j.ogm.session.Session;
import org.neo4j.ogm.session.SessionFactory;
import org.neo4j.ogm.transaction.Transaction;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Component;

/**
 * Neo4j-backed {@link ElasticVectorStore}.
 *
 * Graph layout:
 * <pre>
 * (:VectorSpace {name: 'llm', dimension})          one per model; holds the next free index
 * (:Token {value, vector_index})                   shared with the rest of Deepthought
 * (:Token)-[:PRECEDES {offsets, count, weight}]->(:Token)
 * </pre>
 *
 * {@code Token} nodes are the same nodes the reinforcement-learning endpoints use, so one
 *  word is one node across every model. The language model only adds the
 *  {@code vector_index} property and its own {@code PRECEDES} edges; it never reads or
 *  writes {@code HAS_RELATED_TOKEN}.
 */
@Component
public class Neo4jElasticVectorStore implements ElasticVectorStore {
	private static final Logger log = LoggerFactory.getLogger(Neo4jElasticVectorStore.class);

	/** Name of the {@code VectorSpace} node that owns index assignment for this model. */
	public static final String VECTOR_SPACE = "llm";

	/** Edge updates sent per Cypher statement. */
	private static final int BATCH_SIZE = 2000;

	/**
	 * Assigns the next free indexes to tokens that have none and returns how many it
	 *  assigned. Writing to the VectorSpace node first takes its write lock, which Neo4j
	 *  holds until the transaction ends, so concurrent learners queue here instead of handing
	 *  out the same index twice. The count is taken under that lock, so two learners that
	 *  share new tokens can't both report them as new.
	 */
	private static final String ENSURE_INDEXED =
			"MERGE (vs:VectorSpace {name: $space}) "
			+ "ON CREATE SET vs.dimension = 0 "
			+ "SET vs.writes = coalesce(vs.writes, 0) + 1 "
			+ "WITH vs "
			+ "UNWIND $values AS v "
			+ "MERGE (t:Token {value: v}) "
			+ "WITH vs, collect(CASE WHEN t.vector_index IS NULL THEN t END) AS fresh "
			+ "WITH vs, fresh, vs.dimension AS base "
			+ "SET vs.dimension = base + size(fresh) "
			+ "FOREACH (i IN range(0, size(fresh) - 1) | "
			+ "  FOREACH (t IN [fresh[i]] | SET t.vector_index = base + i)) "
			+ "RETURN size(fresh) AS fresh";

	private static final String INDEXES_OF =
			"UNWIND $values AS v "
			+ "MATCH (t:Token {value: v}) WHERE t.vector_index IS NOT NULL "
			+ "RETURN t.value AS value, min(t.vector_index) AS index";

	private static final String ACCUMULATE =
			"UNWIND $updates AS u "
			+ "MATCH (a:Token {value: u.source}) WHERE a.vector_index IS NOT NULL "
			+ "MATCH (b:Token {value: u.target}) WHERE b.vector_index IS NOT NULL "
			+ "MERGE (a)-[r:PRECEDES]->(b) "
			+ "ON CREATE SET r.count = 0, r.weight = 0.0, r.offsets = [] "
			+ "WITH r, u, CASE WHEN size(r.offsets) > size(u.offsets) "
			+ "  THEN size(r.offsets) ELSE size(u.offsets) END AS width "
			+ "SET r.offsets = [i IN range(0, width - 1) | coalesce(r.offsets[i], 0) + coalesce(u.offsets[i], 0)], "
			+ "    r.count = r.count + u.count, "
			+ "    r.weight = r.weight + u.weight";

	private static final String DIMENSION =
			"MATCH (vs:VectorSpace {name: $space}) RETURN vs.dimension AS dimension";

	private static final String OUTGOING_EDGES =
			"UNWIND $sources AS s "
			+ "MATCH (a:Token {value: s})-[r:PRECEDES]->(b:Token) "
			+ "WHERE b.vector_index IS NOT NULL "
			+ "RETURN s AS source, b.value AS target, b.vector_index AS index, "
			+ "  r.weight AS weight, r.count AS count, r.offsets AS offsets "
			+ "ORDER BY source, index";

	@Autowired
	private Session session;

	@Autowired
	private SessionFactory session_factory;

	private final AtomicBoolean schema_ready = new AtomicBoolean(false);

	/**
	 * Runs in its own session and transaction rather than joining a Spring-managed one,
	 *  because the schema must be in place before the transaction starts: Neo4j aborts any
	 *  transaction that began before a constraint was created. Index assignment first writes
	 *  to the {@code VectorSpace} node, taking its write lock until commit, so concurrent
	 *  learns queue there.
	 */
	@Override
	public int learn(Collection<String> values, Collection<EdgeUpdate> updates) {
		List<String> distinct = new ArrayList<>(new LinkedHashSet<>(values));
		if (distinct.isEmpty()) {
			return 0;
		}
		ensureSchema();
		Session write_session = session_factory.openSession();
		try (Transaction tx = write_session.beginTransaction()) {
			Map<String, Object> params = new HashMap<>();
			params.put("space", VECTOR_SPACE);
			params.put("values", distinct);
			int fresh = 0;
			for (Map<String, Object> row : write_session.query(ENSURE_INDEXED, params).queryResults()) {
				fresh = (int) toLong(row.get("fresh"));
			}
			accumulate(write_session, updates);
			tx.commit();
			return fresh;
		}
	}

	@Override
	public Map<String, Long> indexesOf(Collection<String> values) {
		return indexesOf(session, values);
	}

	private static Map<String, Long> indexesOf(Session session, Collection<String> values) {
		Map<String, Long> indexes = new HashMap<>();
		if (values.isEmpty()) {
			return indexes;
		}
		Map<String, Object> params = new HashMap<>();
		params.put("values", new ArrayList<>(new LinkedHashSet<>(values)));
		for (Map<String, Object> row : session.query(INDEXES_OF, params).queryResults()) {
			indexes.put((String) row.get("value"), toLong(row.get("index")));
		}
		return indexes;
	}

	private static void accumulate(Session session, Collection<EdgeUpdate> updates) {
		List<Map<String, Object>> batch = new ArrayList<>(Math.min(updates.size(), BATCH_SIZE));
		for (EdgeUpdate update : updates) {
			Map<String, Object> row = new HashMap<>();
			row.put("source", update.getSource());
			row.put("target", update.getTarget());
			row.put("offsets", toList(update.getOffsets()));
			row.put("count", update.count());
			row.put("weight", update.weight());
			batch.add(row);
			if (batch.size() == BATCH_SIZE) {
				writeBatch(session, batch);
				batch = new ArrayList<>(BATCH_SIZE);
			}
		}
		if (!batch.isEmpty()) {
			writeBatch(session, batch);
		}
	}

	private static void writeBatch(Session session, List<Map<String, Object>> batch) {
		Map<String, Object> params = new HashMap<>();
		params.put("updates", batch);
		session.query(ACCUMULATE, params);
	}

	@Override
	public long dimension() {
		Map<String, Object> params = new HashMap<>();
		params.put("space", VECTOR_SPACE);
		for (Map<String, Object> row : session.query(DIMENSION, params, true).queryResults()) {
			Object dimension = row.get("dimension");
			return dimension == null ? 0L : toLong(dimension);
		}
		return 0L;
	}

	@Override
	public Map<String, List<ContextEdge>> outgoingEdges(Collection<String> sources) {
		Map<String, List<ContextEdge>> edges = new LinkedHashMap<>();
		if (sources.isEmpty()) {
			return edges;
		}
		Map<String, Object> params = new HashMap<>();
		params.put("sources", new ArrayList<>(new LinkedHashSet<>(sources)));
		Result result = session.query(OUTGOING_EDGES, params, true);
		for (Map<String, Object> row : result.queryResults()) {
			String source = (String) row.get("source");
			ContextEdge edge = new ContextEdge(
					(String) row.get("target"),
					toLong(row.get("index")),
					toDouble(row.get("weight")),
					toLong(row.get("count")),
					toLongArray(row.get("offsets")));
			edges.computeIfAbsent(source, k -> new ArrayList<>()).add(edge);
		}
		return edges;
	}

	/**
	 * Prepares the schema the language model depends on. Runs once per JVM, lazily, so the
	 *  application can still start while Neo4j is down. Neo4j refuses schema changes inside
	 *  a transaction that also writes data, so every statement here runs in its own session
	 *  and auto-commit transaction.
	 *
	 * <ol>
	 * <li>A uniqueness constraint on {@code VectorSpace(name)}. Without it, two first-ever
	 *  learns running at once could each {@code MERGE} their own {@code VectorSpace} node,
	 *  lock different nodes and hand out the same indexes. With it, Neo4j serializes the
	 *  {@code MERGE} itself.</li>
	 * <li>The {@code VectorSpace} node, created up front so later {@code MERGE}s only match.</li>
	 * <li>An index on {@code Token(value)}. Optional: without it lookups are only slower.</li>
	 * </ol>
	 *
	 * {@code synchronized} so that concurrent first requests in this JVM wait for the schema
	 *  instead of racing past it.
	 */
	private synchronized void ensureSchema() {
		if (schema_ready.get()) {
			return;
		}
		if (!runSchema(
				// Neo4j 4.1-4.4
				"CREATE CONSTRAINT vector_space_name IF NOT EXISTS ON (vs:VectorSpace) ASSERT vs.name IS UNIQUE",
				// Neo4j 5+
				"CREATE CONSTRAINT vector_space_name IF NOT EXISTS FOR (vs:VectorSpace) REQUIRE vs.name IS UNIQUE")) {
			log.warn("could not create a uniqueness constraint on :VectorSpace(name); concurrent first "
					+ "learns from separate application instances could assign duplicate vector indexes");
		}
		Map<String, Object> params = new HashMap<>();
		params.put("space", VECTOR_SPACE);
		session_factory.openSession().query(
				"MERGE (vs:VectorSpace {name: $space}) ON CREATE SET vs.dimension = 0", params);
		if (!runSchema("CREATE INDEX token_value IF NOT EXISTS FOR (t:Token) ON (t.value)")) {
			log.warn("could not create an index on :Token(value); lookups will scan");
		}
		schema_ready.set(true);
	}

	/** Runs the first statement Neo4j accepts; returns whether any succeeded. */
	private boolean runSchema(String... alternatives) {
		for (String statement : alternatives) {
			try {
				session_factory.openSession().query(statement, new HashMap<>());
				return true;
			} catch (RuntimeException e) {
				log.debug("schema statement rejected: {} ({})", statement, e.getMessage());
			}
		}
		return false;
	}

	private static List<Long> toList(long[] values) {
		List<Long> list = new ArrayList<>(values.length);
		for (long v : values) {
			list.add(v);
		}
		return list;
	}

	private static long toLong(Object value) {
		return value == null ? 0L : ((Number) value).longValue();
	}

	private static double toDouble(Object value) {
		return value == null ? 0.0 : ((Number) value).doubleValue();
	}

	/** OGM may hand back a Neo4j list as a List, an Object[] or a primitive array. */
	private static long[] toLongArray(Object value) {
		if (value == null) {
			return new long[0];
		}
		if (value instanceof long[]) {
			return (long[]) value;
		}
		if (value instanceof Collection) {
			Collection<?> collection = (Collection<?>) value;
			long[] array = new long[collection.size()];
			int i = 0;
			for (Object o : collection) {
				array[i++] = toLong(o);
			}
			return array;
		}
		if (value.getClass().isArray()) {
			int length = java.lang.reflect.Array.getLength(value);
			long[] array = new long[length];
			for (int i = 0; i < length; i++) {
				array[i] = toLong(java.lang.reflect.Array.get(value, i));
			}
			return array;
		}
		throw new IllegalStateException("unexpected offsets type " + value.getClass());
	}
}

# Graph Language Model (`/learn-llm`, `/chat-llm`, `/vector-llm`)

A language model whose parameters live in Neo4j instead of a dense weight matrix. It
applies the elastic feature vectors of the QANA-001 provisional to text. Words are nodes,
vector data lives on edges, and a token's vector is assembled from its edges when needed.

## Graph layout

```
(:VectorSpace {name: 'llm', dimension})                     next free vector index
(:Token {value, vector_index})                              shared with /rl
(:Token)-[:PRECEDES {offsets, count, weight}]->(:Token)     vector data
```

- **Token nodes** are the same nodes the reinforcement-learning endpoints use, so one word
  is one node across every model. The language model adds only the `vector_index`
  property and its own `PRECEDES` edges. It never reads or writes `HAS_RELATED_TOKEN`, so
  the two models can't corrupt each other's weights.
- **`vector_index`** is assigned once, in order of first appearance, and never changes.
  It is the token's position in every vector.
- **`PRECEDES` edges** exist only between tokens that occurred within `window` positions
  of each other. `offsets[d-1]` counts how often the target came exactly `d` tokens
  after the source. `weight = Σ offsets[d-1] / d` is the distance-decayed summary.

## Assembling a token's vector

1. Gather the token's outgoing `PRECEDES` edges.
2. Sort them by the target's `vector_index`.
3. Place each edge's value at that index of a vector `dimension` wide.
4. Every index without an edge is 0.

`ElasticVector` holds only the non-zero entries (sorted indices + values). `toDense()`
materializes the full width with the zeros filled in. When a new word is learned,
`dimension` grows by one, and every vector widens with it without any edge being
rewritten.

## Generating text (`/chat-llm`)

To predict the next token, each of the last `context_window` tokens votes with its edge
counts at exactly its distance from the position being predicted. The token right
before the gap uses `offsets[0]`, the one two back uses `offsets[1]`, and so on. Each
vote is normalized per voter, weighted by `1/distance` and summed. Tokens already in
the window are divided by `repetition_penalty`. The result is sampled with
`temperature`/`top_k`, or the argmax is taken when `temperature` is 0.

Each step reads only the edges of the context tokens. The whole vocabulary is never
read, so per-step cost depends on how connected those few nodes are, not on model
size. `include_candidates=true` returns the top 5 choices per step for inspection.

## Concurrency and transactions

`/learn-llm` runs in one transaction, which the Neo4j store opens itself. It writes to the
`VectorSpace` node first, taking that node's write lock until commit. Concurrent learns
therefore run one at a time. They can't hand out duplicate indexes or create duplicate
edges (verified with 12 parallel requests). Learning throughput is serialized as a result.

Before the first learn, the store prepares the schema, each statement in its own
auto-commit transaction:

1. A uniqueness constraint on `VectorSpace(name)`. Without it, two first-ever learns
   could each create their own `VectorSpace` node and assign overlapping indexes.
2. The `VectorSpace` node itself.
3. An index on `Token(value)`.

The schema has to be in place before the learn transaction opens. Neo4j rejects schema
changes in a transaction that also writes data, and it aborts any transaction that
started before a constraint was created.

`/vector-llm` reads a token's edges before reading `dimension`. The dimension only grows,
and an index is assigned before any edge pointing at it commits. So the dimension always
covers every loaded edge, even if another learn commits between the two reads.

## What this is, and what it isn't

This is a count-based skip-gram language model. It learns instantly, explains every
prediction, and needs no GPU. It has no attention and no learned dense embeddings,
and it doesn't generalize to unseen word combinations, so its output reads like a
good n-gram model, not a transformer. The graph is the substrate. Learned dense
embeddings or LLM hidden states could later be stored the same way (one edge per
non-zero component), and these endpoints are the first step toward that.

## Examples

```bash
curl -XPOST localhost:18080/learn-llm -H 'Content-Type: application/json' \
  -d '{"text":"The cat sat on the mat. The dog sat on the rug.","window":4}'

curl -XPOST localhost:18080/chat-llm -H 'Content-Type: application/json' \
  -d '{"prompt":"the cat","temperature":0,"include_candidates":true}'

curl 'localhost:18080/vector-llm?token=cat&dense=true'
```

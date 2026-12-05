# Graph Language Model (`/learn-llm`, `/chat-llm`, `/train-llm`, `/vector-llm`)

A language model with two engines trained on the same text:

- **Graph engine.** Parameters live in Neo4j instead of a dense weight matrix. It applies
  the elastic feature vectors of the QANA-001 provisional to text. Words are nodes, vector
  data lives on edges, and a token's vector is assembled from its edges when needed.
- **Transformer engine.** A small GPT-style decoder-only transformer, written in plain Java
  (no GPU, no native code, no ML library). Its vocabulary grows the same way the graph's
  vectors do. It's trained on CPU at learn time and checkpointed in Neo4j.

`/chat-llm` generates with the transformer once it has been trained and with the graph until
then. A request can pin either one with `engine`.

## Design

```
                      ┌──────────────── GraphLanguageModelService ────────────────┐
 /learn-llm ─────────►│ tokenize ─┬─► ElasticVectorStore.learn  (PRECEDES edges)  │
                      │           └─► TransformerEngine.learn   (AdamW steps)     │
 /train-llm ─────────►│               TransformerEngine.rehearse (replay buffer)  │
                      │                                                           │
 /chat-llm ──────────►│ validate ─► selectEngine ─► DecodingSession loop:         │
                      │   next() ─► repetition penalty ─► temperature/top_k ─►    │
                      │   append()     (shared by every engine)                   │
                      └───────────────────────────────────────────────────────────┘
                               ▲                              ▲
                     GraphEngine (edge votes)      TransformerEngine (attention)
```

- **`LanguageModelEngine`** turns a context into a next-token distribution and nothing else.
  `open(prompt)` returns a **`DecodingSession`** (`next`, `append`, `attention`,
  `unknownTokens`). Validation, sampling, the repetition penalty, stop conditions and the
  response shape live once, in the service. Every engine gets them for free, and a third
  engine (a remote LLM, a retrieval-augmented one) is one class.
- **`GraphEngine`** is the original edge-voting model, moved behind the interface unchanged.
- **`TransformerEngine`** owns a `TransformerModel`, a replay buffer and a
  `TransformerCheckpointStore`. Training takes its write lock. A decoding session holds the
  read lock until it is closed, so a reply comes from one consistent model.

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

## Transformer engine

### Model

| | default | property |
|---|---|---|
| width (`d_model`) | 64 | `deepthought.transformer.d-model` |
| heads | 4 | `deepthought.transformer.heads` |
| layers | 2 | `deepthought.transformer.layers` |
| context (`block_size`) | 32 tokens | `deepthought.transformer.block-size` |
| learning rate (AdamW) | 0.003 | `deepthought.transformer.learning-rate` |
| batch | 8 sequences | `deepthought.transformer.batch-size` |
| vocabulary cap | 50,000 | `deepthought.transformer.max-vocab` |
| replay buffer | 1,024 sequences | `deepthought.transformer.replay-capacity` |
| training threads | one per core (`0`) | `deepthought.transformer.threads` |
| KV-cache slide | `block_size / 4` (`0`) | `deepthought.transformer.cache-slide` |

Pre-LayerNorm blocks (causal multi-head self-attention, then a 4x GELU MLP), learned
positional embeddings, and an output layer tied to the token embeddings plus a bias. That
comes to about 100k parameters plus 65 per vocabulary word. Gradients are clipped to global
norm 1. Set `deepthought.transformer.enabled=false` to serve the graph engine alone. Shape
settings only apply to a model trained from scratch, since a checkpoint keeps its own shape.

The backward pass is hand-written. `TransformerModelTests.analyticGradientsMatchFiniteDifferences`
checks every parameter's gradient against a central finite difference. Breaking one line of
the attention backward pass makes it fail, so it isn't a rubber stamp.

### Elastic vocabulary

A new word gets a new embedding row, which is also a new output row because the layers are
tied. Existing rows aren't touched. This mirrors the graph, where a new word widens every
vector by one without rewriting an edge. The transformer's vocabulary is its own list,
stored in its checkpoint and ordered by first appearance. It doesn't reuse the graph's
`vector_index`, so tokens learned before the transformer existed don't leave holes.

### Learning

`/learn-llm` runs the graph learn first. Then it cuts the token stream into
`block_size + 1` sequences and runs `transformer_steps` AdamW steps. When the field is
omitted, the budget is 16 per sequence, clamped to 32–256. Each batch draws about 75% from
the new text and 25% from the replay buffer. The buffer is a reservoir sample, so it stays a
uniform sample of everything ever learned, and that keeps new text from erasing old.

Every training sequence is cut at a random starting point. Positions are absolute and a
prompt always starts at position 0, so without this a phrase from the middle of a text
(`"the dog"`) would only ever be seen at its original position. A prompt starting with it
would then be continued as if it were the text's opening words.
`aPhraseFromMidTextIsContinuedFromThePromptStart` fails without the random cut.

`/train-llm {"steps": n}` runs more steps over the replay buffer alone, for when replies
still read undertrained. The model and the buffer are checkpointed after every round.

### Persistence

```
(:TransformerModel {name: 'llm', checkpoint, bytes, updated_at})
```

`checkpoint` is a Base64 string of a gzipped binary. It holds the shape, vocabulary, weights
(as 32-bit floats) and the replay buffer. Adam's moment estimates aren't saved, so a
reloaded model re-warms its optimizer over a few steps. The checkpoint is loaded lazily on
first use, so the application still starts while Neo4j is down. **Last writer wins:** two
application instances that train concurrently each keep their own in-memory model and
overwrite each other's saves.

### Generating

A session primes a **KV cache** from the prompt: one batched forward pass over the last
`block_size` known tokens, keeping every layer's keys and values. After that, each generated
token runs through the network as a single position that attends to the cached keys and
values. It costs O(layers · d² + context · d + vocab · d) instead of a full forward pass over
the window. `extend` performs the same arithmetic in the same order as the full pass, so
its output is bit-identical (`extendingTheCacheMatchesAFullForwardPass`).

**Positions are absolute,** so once the window is full, a new token shifts every position
and invalidates the cache. Rebuilding on every token past `block_size` would cost as much as
having no cache. Instead, when the cache is full the session re-primes it from the last
`block_size + 1 − slide` tokens and then extends one token at a time until it fills again.

- `cache-slide=1` reproduces uncached decoding exactly: every prediction sees the last
  `block_size` tokens. The cache then only pays off for the first `block_size` tokens.
- The default, `block_size / 4` (8), lets every prediction see 25–32 tokens instead of
  exactly 32, and amortizes each rebuild over 8 tokens.

`slideOfOneReproducesUncachedDecodingExactly` and
`largerSlideShortensTheWindowAfterEachOverflow` check every step against an uncached
forward pass over the window the policy should be showing.

Milliseconds per generated token (default model, 200 tokens, 4-core cloud VM):

| vocabulary | uncached | cache, slide 1 | cache, slide 8 (default) | speedup |
|---:|---:|---:|---:|---:|
| 50 | 2.00 | 1.83 | 0.24 | 8.5× |
| 2,000 | 2.16 | 1.96 | 0.32 | 6.7× |
| 10,000 | 2.55 | 2.53 | 0.76 | 3.4× |

At large vocabularies the output layer (vocab × d per token), which no cache can skip,
dominates. Prompt tokens the transformer has never seen are dropped and listed in
`unknown_tokens`. With `include_attention=true`, each step also reports the context tokens
that the last layer's attention (averaged over heads) weighted most. That's the
transformer's answer to the graph's "which edges voted".

### Cost

Training is CPU-bound. Each step spreads its batch over worker threads, one contiguous
slice per worker (at most one per sequence, so batch size caps the useful thread count).
Each worker runs forward and backward into its own gradient buffers while only reading the
weights. The buffers are then summed in worker order, and clipping and AdamW run once on
the total. The slices, the order of accumulation and the order of the sum are all fixed, so
a step is deterministic for a given thread count. Different thread counts differ only in
floating-point rounding (`parallelGradientsEqualSerialGradients` checks to 1e-12). Each
extra worker holds one gradient copy, about 8 bytes × parameters, which is 6 MB at a
10k-word vocabulary.

Milliseconds per step for the default model (batch 8) on a 4-core cloud VM:

| vocabulary | 1 thread | 4 threads | speedup |
|---:|---:|---:|---:|
| 50 | 45 | 23 | 2.0× |
| 2,000 | 85 | 38 | 2.3× |
| 10,000 | 335 | 105 | 3.2× |

Speedup grows with the vocabulary because the per-sequence output layer dominates more of
each step. With a small vocabulary, thread hand-off and the serial optimizer step take a
larger share. At 10k words the 256-step cap is about 27 s.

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

The graph engine is a count-based skip-gram model. It learns instantly, explains every
prediction with raw counts, and can't generalize to word combinations it hasn't seen.

The transformer adds attention and learned dense embeddings over a 32-token context, so it
can combine what it has seen. It is still a ~100k-parameter model trained only on what
`/learn-llm` has been given. Expect fluent recall and recombination of that corpus, not
general knowledge or instruction following. Getting that would take a pretrained model, and
a remote or ONNX-backed `LanguageModelEngine` is the natural next engine.

## Examples

```bash
curl -XPOST localhost:18080/learn-llm -H 'Content-Type: application/json' \
  -d '{"text":"The cat sat on the mat. The dog sat on the rug.","window":4}'

curl -XPOST localhost:18080/train-llm -H 'Content-Type: application/json' -d '{"steps":200}'

curl -XPOST localhost:18080/chat-llm -H 'Content-Type: application/json' \
  -d '{"prompt":"the cat","temperature":0,"include_attention":true}'

curl -XPOST localhost:18080/chat-llm -H 'Content-Type: application/json' \
  -d '{"prompt":"the cat","temperature":0,"engine":"graph","include_candidates":true}'

curl 'localhost:18080/vector-llm?token=cat&dense=true'
```

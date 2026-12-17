# Graph Language Model (`/learn-llm`, `/chat-llm`, `/train-llm`, `/vector-llm`)

A language model with two engines trained on the same text:

- **Graph engine.** Parameters live in Neo4j instead of a dense weight matrix. It applies
  the elastic feature vectors of the QANA-001 provisional to text. Words are nodes, vector
  data lives on edges, and a token's vector is assembled from its edges when needed.
- **Transformer engine.** A small GPT-style decoder-only transformer, written in plain Java
  (no GPU, no native code, no ML library). Its vocabulary grows the same way the graph's
  vectors do. It's trained on CPU at learn time and checkpointed in Neo4j.

`/chat-llm` generates with the transformer once it has been trained and with the graph until
then. A request can pin either one with `engine`. With the default `auto`, the graph also
answers when the transformer knows none of the prompt's words (text learned before the
transformer existed, or past its `max-vocab`), and while its checkpoint can't be loaded.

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
| replay buffer | 1,048,576 tokens | `deepthought.transformer.replay-tokens` |
| compute threads | one per core (`0`) | `deepthought.transformer.threads` |
| KV-cache slide | `block_size / 4` (`0`) | `deepthought.transformer.cache-slide` |
| sampled-softmax negatives | 1,024 (`0` = full softmax) | `deepthought.transformer.sampled-softmax` |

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

`/learn-llm` trains the transformer first and commits the graph learn after. If training or
the checkpoint save fails, the request fails before the graph has changed, so a retry can't
count the same edges twice. (If the graph commit is what fails, a retry only trains the
transformer on that text once more.) Training cuts the token stream into blocks that start
every 256 tokens (or every `4 × block_size`, for contexts over 64) and run `block_size` tokens
into the next one, then runs
`transformer_steps` AdamW steps. When the field is omitted, the budget is 16 steps per
`block_size` new tokens, clamped to 32–256. Each batch draws about 75% from the new text and
25% from the replay buffer.

The replay buffer keeps up to `replay-tokens` of learned text: about a million by default,
which is about 4.7 MB in memory and 1.7 MB in the gzipped checkpoint (1.6 bytes per token).
The budget counts tokens kept, not blocks, so a corpus posted one sentence at a time fills it
as fully as one posted in large requests. Once more text than that has been learned, each new
block is admitted with probability budget ÷ tokens seen and evicts random blocks until it
fits. The buffer stays a near-uniform sample of everything ever learned, which keeps new text
from erasing old. It used to hold 1,024 sequences of 33 tokens, about 34k tokens. On Tiny
Shakespeare (226k training tokens) that was a seventh of the text, and rehearsal memorized
that seventh: held-out perplexity went from 581 to 1,914 over 14k `/train-llm` steps.

Every training window is `block_size + 1` tokens starting at a random one of its block's
first 256 positions; the overlap keeps it full length everywhere but at the end of the text.
Positions are absolute and a prompt always starts at position 0, so without the random start
a phrase from the middle of a text (`"the dog"`) would only ever be seen at its original
position, and a prompt starting with it would be continued as if it were the text's opening
words (`aPhraseFromMidTextIsContinuedFromThePromptStart`). Windows used to be random suffixes
of fixed 33-token cuts, 17 tokens on average, so each step now sees about twice the text.

`/train-llm {"steps": n}` runs up to `n` more steps over the replay buffer alone, for when
replies still read undertrained.

**Held-out text and early stopping.** Once the replay buffer holds 16 blocks (16 texts, or
about 4k tokens of long text), one new block in 16 is held out instead of trained on; a small
corpus trains on everything. `/train-llm` measures the full-softmax loss on
fixed windows of held-out text before it starts and every 200 steps. Only the part of a block
that no other block repeats is held out: all of a short text posted on its own, or a long
text's block minus the `block_size` tokens it shares with each neighbour. So no held-out target
is ever a training target, and text posted a sentence at a time is validated too. The held-out
set is a 32-piece reservoir; a piece that loses its place is trained on rather than dropped.
Each piece gets a window at its start, and one at its end when two fit without overlapping.
`/train-llm` keeps the best weights, stops once three checks in a row fail to improve (`stopped_early: true`), and ends on
the best weights, which can be the ones it started with, so more rehearsal never makes
held-out text less likely. The response's `validation_loss` is that loss for the weights it
ended on. `/learn-llm` doesn't stop early: new text should be learned even if it moves the
held-out loss. The model, the replay buffer and the held-out blocks are checkpointed after
every round.

### Persistence

```
(:TransformerModel {name: 'llm', checkpoint, bytes, updated_at})
```

`checkpoint` is a Base64 string of a gzipped binary. It holds the shape, vocabulary, weights
(as 32-bit floats), the replay buffer and the held-out blocks. Checkpoints from before
held-out text existed load with none. Adam's moment estimates aren't saved, so a
reloaded model re-warms its optimizer over a few steps. The checkpoint is loaded lazily on
first use, so the application still starts while Neo4j is down. If it can't be loaded (the
store is unreachable, or the bytes aren't a checkpoint this version reads), nothing is
overwritten. Requests that need the transformer get **503** and the load is retried on the
next one; `engine=auto` chats answer with the graph meanwhile. **Last writer wins:** two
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

(Model forward pass only. At large vocabularies the output layer, vocab × d per token,
dominates because no cache can skip it; see [Large vocabularies](#large-vocabularies).) Prompt tokens the transformer has never seen are dropped and listed in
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
larger share. These numbers use the full softmax; with the default sampled softmax a 10k-word
step takes about 45 ms, so the 256-step cap is about 12 s.

### Large vocabularies

Everything else in the network costs about `24·d²` per position; the output layer costs
`vocab · d`. At 64 wide they cross near 1,500 words, and at 10k words profiling put the
output layer at about 90% of a training step. Four changes keep it in check.

**Word-major kernel.** The output layer loops over words outside and positions inside,
so each embedding row is read once per sequence rather than once per position (at 10k
words the matrix is 5 MB and no longer fits in cache). The backward pass computes each
logit's gradient on the fly and folds it straight into the hidden-state and embedding
gradients, so the `vocab × positions` gradient matrix is never stored. Dot products use four
accumulators to break the floating-point add chain.

**Sampled softmax in training.** Each step scores only the batch's target words plus
`sampled-softmax` (default 1,024) words drawn uniformly from the vocabulary, instead of all of
them. With a uniform proposal the usual `log Q` correction is the same for every candidate and
cancels out of the softmax. The gradient is a biased but consistent estimate of the full one.
When the candidates would cover half the vocabulary or more, the step uses the full softmax,
so small vocabularies train exactly as before. Generation always uses the full softmax, and
when sampling is in play, the loss `/learn-llm` and `/train-llm` report for the first and last
steps is the exact full-softmax loss, so the numbers stay comparable.

Measured on a 4-core VM, training for the same wall-clock time (exact loss, lower is better):

| vocabulary | full softmax: steps, loss | sampled (1,024): steps, loss |
|---:|---:|---:|
| 10,000 | 381, 4.58 | 1,189, 4.28 |
| 30,000 | 133, 6.13 | 847, 4.99 |

At an equal step count (10k words, 381 steps) sampling still came out ahead (4.50 vs 4.58),
so the noisier gradient costs nothing here that more steps don't buy back. Set
`sampled-softmax=0` to train with the exact gradient.
`sampledSoftmaxGradientsMatchFiniteDifferences` checks the sampled gradient against finite
differences of the sampled loss.

**Parallel decoding.** A decoding step has one position, so the batch-level threads used in
training don't apply. Instead, once the layer exceeds about a million multiply-adds (16k words
at 64 wide), its words are split into fixed chunks of 1,024 and shared among the compute
threads. Each chunk computes its logits, its max and `exp(logit − max)` in one pass while
the chunk is still in cache, and the chunks are then rescaled to the global max and combined
in order. Chunk boundaries don't depend on the thread count, so the probabilities are
bit-identical with one thread or many (`parallelOutputLayerIsBitIdenticalToSerial`). Work on a
pool thread (a training worker) never fans out again, so the bounded pool can't deadlock.
`threads=1` keeps decoding on the request thread, which suits a server answering many chats
at once.

**Array-backed distributions.** `DecodingSession.next()` returns a `Distribution`, a
probability array plus the engine's own token list, instead of a `Map<String, Double>`. At 10k
words the old path cost more than the transformer: it boxed every probability, copied the map
for the repetition penalty, and fully sorted the vocabulary for each of argmax, `top_k` and
`include_candidates`. Now the penalty edits the array in place, argmax is one scan, and top-k
selection uses a bounded heap in `O(vocab · log k)`. The ranking is unchanged (probability
descending, ties to the smaller token), so seeded sampling picks the same tokens it used to
(`seededSamplingMatchesTheFullSortReference`).

End to end through `GraphLanguageModelService` (default model, 4-core VM; "after" is the middle of
three runs, "before" a single run of the previous commit;
chat is 200 tokens with repetition penalty 1.3, train is a 30-step `/train-llm` round):

| vocabulary | train ms/step, before → after | chat ms/token greedy, before → after | sampled (`top_k` 40), before → after |
|---:|---:|---:|---:|
| 2,000 | 35 → 29 | 1.15 → 0.41 | 0.85 → 0.40 |
| 10,000 | 88 → 46 | 3.07 → 1.24 | 3.94 → 0.89 |
| 30,000 | 230 → 69 | 11.2 → 1.58 | 11.2 → 1.83 |
| 50,000 (the `max-vocab` cap) | 496 → 107 | 24.7 → 2.59 | 21.9 → 2.23 |

Decoding gains above 16k words come from the parallel layer; below that they come from the
plumbing and the fused kernel. The VM is noisy, so read differences under about 20% as noise.

### Benchmark: Tiny Shakespeare

All of Shakespeare's plays (1.1 MB), split 90/10 at a line break: 226k training tokens, a
12,132-word vocabulary (5,773 words seen once). Validation words missing from training (4.7%)
are dropped, and every model predicts the same 12,800 positions with 1–32 tokens of context.
Default model, 4-core VM, one run each.

| model | perplexity | top-1 | top-5 |
|---|---:|---:|---:|
| unigram | 419 | 9.2% | 22.5% |
| bigram (0.8 interpolated with unigram) | 215 | 16.6% | 32.6% |
| graph engine (0.9, with unigram 0.1 so unseen words aren't impossible) | 219 | 14.7% | 32.6% |
| **before:** corpus posted in 11 `/learn-llm` requests | 581 | 9.0% | 20.3% |
| **before:** then 10 min of `/train-llm` | 1,914 | 7.4% | 17.6% |
| **after:** corpus posted in 11 `/learn-llm` requests | 540 | 11.5% | 23.5% |
| **after:** then 10 min of `/train-llm` (24 requests, every one stopped early) | 246 | 15.4% | 32.5% |

Before, the 1,024-sequence replay buffer held a seventh of the text and rehearsal memorized
it. After, the buffer holds all of it, and early stopping keeps each `/train-llm` request from
ending worse than it began. Held-out loss stopped improving after about 10k rehearsal steps;
from then on each `/train-llm` request ran the minimum 600 steps (about 20 s) to confirm it and
returned the weights unchanged. The transformer now reaches a bigram model's accuracy, though
not its perplexity; at this size (0.9M parameters, a word-level vocabulary half made of words
seen once) that is about what the data supports. Generation runs at about 1 ms per token.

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

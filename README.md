# Two-Tower Neural Retrieval + ANN Index + Learned Ranker

The retrieval architecture used by large-scale recommenders (YouTube, Pinterest),
implemented in NumPy with hand-derived gradients, over 4,000 users and a
6,000-item catalogue.

## Architecture
```
user_id, age_band --> embeddings --> MLP --> u  (L2-normalised)
                                                 score = <u, v>
item_id, genre, year --> embeddings --> MLP --> v
```
- **Sampled softmax over in-batch negatives** with **logQ popularity correction**
- **IVF-style ANN index** (k-means centroids, `nprobe` probing) over the frozen item tower
- **Second-stage ranker** (gradient boosting) re-scores the retrieved candidates
- Chronological **leave-one-out** evaluation — a random split leaks future behaviour

## Two bugs found and fixed by measurement
1. **Tower collapse.** Plain SGD drove mean pairwise item cosine to **0.99** — every item embedded to the same point. Switching to Adam fixed it.
2. **Dense Adam on sparse embeddings.** Updating the whole embedding table every batch pushed untouched rows along stale momentum — roughly 3,600 spurious updates per real one. Replaced with **true sparse Adam** (per-row step counters, only rows in the batch).

A third issue was in the *data*: the first generator weighted popularity so
heavily that a popularity ranker matched every personalised model. The dataset,
not the model, was the ceiling.

## Results (Recall@20, chronological leave-one-out)
| Model | Recall@20 | NDCG@20 | MRR@20 | Coverage | Pop-bias | Diversity |
|---|---|---|---|---|---|---|
| Popularity baseline | 0.0070 | 0.0025 | 0.0013 | 0.004 | 0.996 | 0.214 |
| Item-kNN (co-occurrence) | 0.0057 | 0.0024 | 0.0015 | 0.998 | 0.646 | 0.741 |
| Two-tower (ANN) | 0.0065 | 0.0022 | 0.0010 | 0.995 | 0.530 | 0.581 |
| Two-tower (exact) | 0.0073 | 0.0027 | 0.0015 | 0.995 | 0.538 | 0.580 |
| **Two-tower + ranker** | **0.0115** | **0.0088** | **0.0081** | 0.999 | 0.559 | 0.663 |
| *Oracle (true latent affinity)* | *0.0127* | *0.0044* | *0.0022* | — | 0.508 | 0.709 |

- **3.5× random** (0.0033), **1.6× the popularity baseline**
- **90% of the oracle ceiling** — the oracle row is what makes the absolute numbers interpretable rather than just small
- NDCG and MRR **exceed** the oracle: the learned ranker exploits popularity signal the pure-affinity oracle ignores
- Catalogue coverage 0.004 → **0.999** and popularity bias 0.996 → 0.559: the model escapes the head of the catalogue instead of recommending bestsellers to everyone

## Run
```
python main.py
```

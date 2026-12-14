"""
Two-tower neural retrieval model, implemented in NumPy with hand-derived gradients.

Architecture (the standard YouTube / Pinterest retrieval design):

    user_id ──► embedding ──┐                 item_id ──► embedding ──┐
    age band ─► embedding ──┼─► MLP ─► u      genre ───► embedding ──┼─► MLP ─► v
                            │   (tower)       year ────► scalar ─────┘  (tower)
                                               score = <u, v>

Trained with **sampled softmax over in-batch negatives** and **logQ popularity
correction**, which is what keeps a two-tower model from collapsing onto
head items. Serving uses an ANN index over the frozen item tower.
"""
from __future__ import annotations

import numpy as np


def xavier(rng, shape):
    return rng.normal(0, np.sqrt(2.0 / sum(shape)), shape)


class Tower:
    """Embedding concat -> Linear -> ReLU -> Linear -> L2 normalise."""

    def __init__(self, cardinalities: list[int], emb_dims: list[int],
                 n_scalar: int, hidden: int, out: int, rng):
        self.cards, self.dims = cardinalities, emb_dims
        self.E = [xavier(rng, (c, d)) * 0.5 for c, d in zip(cardinalities, emb_dims)]
        d_in = sum(emb_dims) + n_scalar
        self.W1, self.b1 = xavier(rng, (d_in, hidden)), np.zeros(hidden)
        self.W2, self.b2 = xavier(rng, (hidden, out)), np.zeros(out)
        self.n_scalar = n_scalar
        # Adam state. Plain SGD on L2-normalised towers collapses every item
        # onto one point (mean pairwise cosine 0.99) -- Adam's per-parameter
        # scaling is what keeps the embedding space from degenerating.
        self._m: dict = {}
        self._v: dict = {}
        self._t = 0

    def forward(self, ids: np.ndarray, scalars: np.ndarray):
        parts = [E[ids[:, i]] for i, E in enumerate(self.E)]
        if self.n_scalar:
            parts.append(scalars)
        x = np.concatenate(parts, axis=1)
        h = x @ self.W1 + self.b1
        a = np.maximum(h, 0.0)
        z = a @ self.W2 + self.b2
        n = np.linalg.norm(z, axis=1, keepdims=True)
        n = np.clip(n, 1e-8, None)
        out = z / n
        self.cache = (ids, x, h, a, z, n, out)
        return out

    def _adam(self, key, param, grad, lr, b1=0.9, b2=0.999, eps=1e-8):
        m = self._m.setdefault(key, np.zeros_like(param))
        v = self._v.setdefault(key, np.zeros_like(param))
        m *= b1
        m += (1 - b1) * grad
        v *= b2
        v += (1 - b2) * grad * grad
        mh = m / (1 - b1 ** self._t)
        vh = v / (1 - b2 ** self._t)
        param -= lr * mh / (np.sqrt(vh) + eps)

    def backward(self, dout, lr, wd=1e-6):
        ids, x, h, a, z, n, out = self.cache
        self._t += 1
        # d(z/||z||)
        dz = (dout - out * (dout * out).sum(1, keepdims=True)) / n
        gW2 = a.T @ dz
        gb2 = dz.sum(0)
        da = dz @ self.W2.T
        dh = da * (h > 0)
        gW1 = x.T @ dh
        gb1 = dh.sum(0)
        dx = dh @ self.W1.T

        self._adam("W2", self.W2, gW2 + wd * self.W2, lr)
        self._adam("b2", self.b2, gb2, lr)
        self._adam("W1", self.W1, gW1 + wd * self.W1, lr)
        self._adam("b1", self.b1, gb1, lr)

        off = 0
        for i, E in enumerate(self.E):
            d = self.dims[i]
            self._sparse_adam(i, E, ids[:, i], dx[:, off:off + d], lr)
            off += d

    def _sparse_adam(self, i, E, rows, grad, lr, b1=0.9, b2=0.999, eps=1e-8):
        """True sparse Adam: only rows that appear in this batch are touched.

        A dense Adam step over the whole embedding table keeps nudging rows
        with zero gradient along their stale momentum -- with 3k users and
        ~4k steps, each row would get ~3.6k spurious updates for every real
        one, and retrieval quality collapses.
        """
        key = f"E{i}"
        m = self._m.setdefault(key, np.zeros_like(E))
        v = self._v.setdefault(key, np.zeros_like(E))
        t = self._v.setdefault(key + "_t", np.zeros(len(E)))

        uniq, inv = np.unique(rows, return_inverse=True)
        g = np.zeros((len(uniq), E.shape[1]))
        np.add.at(g, inv, grad)

        t[uniq] += 1.0
        tc = t[uniq][:, None]
        m[uniq] = b1 * m[uniq] + (1 - b1) * g
        v[uniq] = b2 * v[uniq] + (1 - b2) * g * g
        mh = m[uniq] / (1 - b1 ** tc)
        vh = v[uniq] / (1 - b2 ** tc)
        E[uniq] -= lr * mh / (np.sqrt(vh) + eps)


class TwoTowerModel:
    def __init__(self, n_users, n_items, n_age, n_genre, dim=48, hidden=96, seed=0):
        rng = np.random.default_rng(seed)
        self.user_tower = Tower([n_users, n_age], [40, 6], 0, hidden, dim, rng)
        self.item_tower = Tower([n_items, n_genre], [40, 6], 1, hidden, dim, rng)
        self.dim = dim
        self.n_items = n_items

    # ---------------------------------------------------------------- train #
    def train_step(self, u_ids, u_scal, i_ids, i_scal, logq, lr, temp=0.07):
        U = self.user_tower.forward(u_ids, u_scal)          # (B, d)
        V = self.item_tower.forward(i_ids, i_scal)          # (B, d)
        B = len(U)

        logits = U @ V.T / temp
        # logQ correction: subtract the log sampling probability of each
        # in-batch negative, otherwise popular items are over-penalised.
        logits = logits - logq[None, :]

        logits -= logits.max(1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(1, keepdims=True)
        loss = -np.log(np.clip(np.diag(P), 1e-12, None)).mean()

        dlogits = P.copy()
        dlogits[np.arange(B), np.arange(B)] -= 1.0
        dlogits /= B * temp

        dU = dlogits @ V
        dV = dlogits.T @ U
        self.user_tower.backward(dU, lr)
        self.item_tower.backward(dV, lr)
        return float(loss)

    # ---------------------------------------------------------------- serve #
    def embed_items(self, ids, scalars, batch=512):
        out = np.zeros((len(ids), self.dim))
        for s in range(0, len(ids), batch):
            out[s:s + batch] = self.item_tower.forward(ids[s:s + batch],
                                                       scalars[s:s + batch])
        return out

    def embed_users(self, ids, scalars, batch=512):
        out = np.zeros((len(ids), self.dim))
        for s in range(0, len(ids), batch):
            out[s:s + batch] = self.user_tower.forward(ids[s:s + batch],
                                                       scalars[s:s + batch])
        return out


# --------------------------------------------------------------------------- #
class ANNIndex:
    """IVF-style approximate nearest neighbour index.

    Items are clustered with k-means; a query probes only the `nprobe` closest
    centroids. Trades a little recall for a large latency win — the same
    trade-off FAISS IVF makes.
    """

    def __init__(self, vectors: np.ndarray, n_clusters: int = 40,
                 iters: int = 12, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.vectors = vectors
        n = len(vectors)
        self.centroids = vectors[rng.choice(n, n_clusters, replace=False)].copy()
        for _ in range(iters):
            assign = (vectors @ self.centroids.T).argmax(1)
            for c in range(n_clusters):
                m = assign == c
                if m.any():
                    v = vectors[m].mean(0)
                    self.centroids[c] = v / max(1e-9, np.linalg.norm(v))
        self.assign = (vectors @ self.centroids.T).argmax(1)
        self.lists = {c: np.flatnonzero(self.assign == c)
                      for c in range(n_clusters)}

    def search(self, q: np.ndarray, k: int = 50, nprobe: int = 6,
               exclude: set[int] | None = None):
        probes = np.argsort(-(self.centroids @ q))[:nprobe]
        cand = np.concatenate([self.lists[int(c)] for c in probes
                               if len(self.lists[int(c)])])
        if exclude:
            cand = cand[~np.isin(cand, list(exclude))]
        if len(cand) == 0:
            return np.array([], dtype=int), np.array([])
        sims = self.vectors[cand] @ q
        top = np.argsort(-sims)[:k]
        return cand[top], sims[top]

    def exact(self, q, k=50, exclude=None):
        sims = self.vectors @ q
        if exclude:
            sims[list(exclude)] = -np.inf
        top = np.argpartition(-sims, k)[:k]
        return top[np.argsort(-sims[top])]

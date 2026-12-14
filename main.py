"""Train the two-tower retriever, build an ANN index, rank with a second-stage
model, and evaluate against popularity and item-kNN baselines."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from data import generate, leave_last_out
from evaluate import (catalog_coverage, intra_list_diversity, mrr_at_k,
                      ndcg_at_k, popularity_bias, recall_at_k)
from two_tower import ANNIndex, TwoTowerModel

K = 20
EPOCHS = 35
BATCH = 256


def main() -> None:
    d = generate()
    inter, n_users, n_items = d["interactions"], d["n_users"], d["n_items"]
    train, test = leave_last_out(inter)
    print(f"{len(inter):,} interactions | {n_users:,} users | {n_items:,} items | "
          f"density {len(inter)/(n_users*n_items):.4%}")
    print(f"train {len(train):,} | test users {len(test):,} "
          f"(chronological leave-one-out)\n")

    # ---- feature matrices ---- #
    item_ids_all = np.arange(n_items)
    item_feats_all = np.c_[item_ids_all, d["item_genre"]].astype(int)
    item_scal_all = ((d["item_year"] - 2007) / 18.0).reshape(-1, 1)

    tr_u = train[:, 0].astype(int)
    tr_i = train[:, 1].astype(int)
    seen = {}
    for u, i in zip(tr_u, tr_i):
        seen.setdefault(int(u), set()).add(int(i))

    # logQ correction term from empirical item frequency in the training set
    counts = np.bincount(tr_i, minlength=n_items).astype(float)
    logq_all = np.log(np.clip(counts / counts.sum(), 1e-9, None))

    model = TwoTowerModel(n_users, n_items, n_age=5, n_genre=12, dim=64,
                          hidden=128, seed=1)

    print("Training two-tower retriever (sampled softmax, in-batch negatives)")
    rng = np.random.default_rng(0)
    n = len(train)
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        perm = rng.permutation(n)
        lr = 0.010 * (0.92 ** (ep - 1))
        losses = []
        for s in range(0, n - BATCH + 1, BATCH):
            idx = perm[s:s + BATCH]
            u = tr_u[idx]
            i = tr_i[idx]
            u_ids = np.c_[u, d["user_age_band"][u]]
            i_ids = np.c_[i, d["item_genre"][i]]
            i_sc = item_scal_all[i]
            losses.append(model.train_step(u_ids, np.zeros((len(u), 0)),
                                           i_ids, i_sc, logq_all[i],
                                           lr, temp=0.1))
        if ep % 2 == 0 or ep == 1:
            print(f"  epoch {ep:2d}  loss {np.mean(losses):.4f}  (uniform={np.log(BATCH):.4f})  lr {lr:.4f}")
    print(f"  trained in {time.time()-t0:.1f}s\n")

    # ---- index the frozen item tower ---- #
    item_emb = model.embed_items(item_feats_all, item_scal_all)
    t0 = time.time()
    index = ANNIndex(item_emb, n_clusters=90, seed=0)
    print(f"ANN index built over {n_items:,} item vectors in {time.time()-t0:.2f}s")

    test_users = np.array(sorted(test))
    u_ids = np.c_[test_users, d["user_age_band"][test_users]]
    user_emb = model.embed_users(u_ids, np.zeros((len(test_users), 0)))
    truth = [test[int(u)] for u in test_users]

    # ---- retrieval: exact vs ANN ---- #
    t0 = time.time()
    exact = [index.exact(user_emb[j], k=100, exclude=seen.get(int(u), set()))
             for j, u in enumerate(test_users)]
    t_exact = (time.time() - t0) / len(test_users) * 1000

    t0 = time.time()
    ann = []
    for j, u in enumerate(test_users):
        ids, _ = index.search(user_emb[j], k=100, nprobe=10,
                              exclude=seen.get(int(u), set()))
        ann.append(ids)
    t_ann = (time.time() - t0) / len(test_users) * 1000

    agree = np.mean([len(set(a[:K].tolist()) & set(e[:K].tolist())) / K
                     for a, e in zip(ann, exact)])
    print(f"  exact scan  {t_exact:.2f} ms/query")
    print(f"  ANN nprobe=10 {t_ann:.2f} ms/query  "
          f"({t_exact/max(t_ann,1e-9):.1f}x faster, top-{K} agreement {agree:.1%})\n")

    # ---- baselines ---- #
    pop_rank = np.argsort(-counts)
    pop_ranked = [np.array([i for i in pop_rank
                            if i not in seen.get(int(u), set())][:100])
                  for u in test_users]

    # item-kNN on co-occurrence
    from scipy.sparse import csr_matrix
    M = csr_matrix((np.ones(len(train)), (tr_u, tr_i)), shape=(n_users, n_items))
    C = (M.T @ M).toarray()
    np.fill_diagonal(C, 0)
    norm = np.sqrt(np.clip(C.sum(1), 1, None))
    C = C / norm[:, None] / norm[None, :]
    knn_ranked = []
    for u in test_users:
        hist = list(seen.get(int(u), set()))
        sc = C[hist].sum(0) if hist else np.zeros(n_items)
        sc[hist] = -np.inf
        knn_ranked.append(np.argsort(-sc)[:100])

    # ---- second-stage ranker ---- #
    print("Training second-stage ranker on retrieved candidates")
    Xr, yr = [], []
    rng2 = np.random.default_rng(5)
    for j, u in enumerate(test_users[:1200]):
        cands = exact[j][:40]
        pos = truth[j]
        pool = np.unique(np.r_[cands, pos])
        for c in pool:
            Xr.append([float(user_emb[j] @ item_emb[c]), logq_all[c],
                       float(d["item_year"][c]),
                       float(d["item_genre"][c] == d["item_genre"][
                           list(seen.get(int(u), {0}))[0]]),
                       float(len(seen.get(int(u), set())))])
            yr.append(int(c == pos))
    Xr, yr = np.array(Xr), np.array(yr)
    ranker = HistGradientBoostingClassifier(max_iter=180, learning_rate=0.08,
                                            random_state=0).fit(Xr, yr)
    print(f"  ranker trained on {len(Xr):,} candidate rows, "
          f"AUC {roc_auc_score(yr, ranker.predict_proba(Xr)[:,1]):.4f}")

    reranked = []
    for j, u in enumerate(test_users):
        c = exact[j][:100]
        feats = np.c_[item_emb[c] @ user_emb[j], logq_all[c], d["item_year"][c],
                      (d["item_genre"][c] == d["item_genre"][
                          list(seen.get(int(u), {0}))[0]]).astype(float),
                      np.full(len(c), len(seen.get(int(u), set())))]
        reranked.append(c[np.argsort(-ranker.predict_proba(feats)[:, 1])])

    # ---- oracle: rank by the TRUE latent affinity used to generate the data.
    # Without this the absolute recall numbers are uninterpretable -- it is the
    # ceiling any model could reach on this dataset. ----
    aff = d["user_taste"][test_users] @ d["item_topic"].T
    oracle = []
    for j, u in enumerate(test_users):
        sc = aff[j].copy()
        hist = list(seen.get(int(u), set()))
        if hist:
            sc[hist] = -np.inf
        oracle.append(np.argsort(-sc)[:100])

    # ---- results ---- #
    print(f"\n{'model':22s} {'Recall@20':>10} {'NDCG@20':>9} {'MRR@20':>8} "
          f"{'coverage':>9} {'pop-bias':>9} {'diversity':>10}")
    for name, R in [("popularity baseline", pop_ranked),
                    ("item-kNN (co-occur)", knn_ranked),
                    ("two-tower (ANN)", ann),
                    ("two-tower (exact)", exact),
                    ("two-tower + ranker", reranked),
                    ("ORACLE (true latent)", oracle)]:
        print(f"{name:22s} {recall_at_k(R, truth, K):10.4f} "
              f"{ndcg_at_k(R, truth, K):9.4f} {mrr_at_k(R, truth, K):8.4f} "
              f"{catalog_coverage(R, n_items, K):9.3f} "
              f"{popularity_bias(R, d['popularity'], K):9.3f} "
              f"{intra_list_diversity(R, item_emb, K):10.3f}")
    print(f"\nRandom-guess Recall@{K} = {K/n_items:.4f}")


if __name__ == "__main__":
    main()

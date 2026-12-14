"""Implicit-feedback interaction data with latent taste structure and popularity bias."""
from __future__ import annotations

import numpy as np

N_USERS, N_ITEMS, N_TOPICS = 4000, 6000, 12
GENRES = ["action", "drama", "comedy", "thriller", "scifi", "romance",
          "documentary", "animation"]


def generate(seed: int = 3):
    rng = np.random.default_rng(seed)

    # latent taste simplex per user, latent topic mix per item
    # low concentration -> users have sharp, distinguishable tastes
    user_taste = rng.dirichlet(np.ones(N_TOPICS) * 0.20, N_USERS)
    item_topic = rng.dirichlet(np.ones(N_TOPICS) * 0.16, N_ITEMS)

    # popularity follows a power law, as catalogues always do
    pop = rng.pareto(1.1, N_ITEMS) + 1.0
    pop = pop / pop.sum()

    # side features
    item_genre = item_topic.argmax(1)
    item_year = rng.integers(1990, 2026, N_ITEMS)
    user_age_band = rng.integers(0, 5, N_USERS)

    affinity = user_taste @ item_topic.T                     # (U, I)
    # Taste is the dominant driver and popularity only a mild prior. An earlier
    # version weighted popularity so heavily that a popularity ranker matched
    # every personalised model -- the dataset, not the model, was the ceiling.
    logpop = np.log(pop + 1e-12)
    logpop = (logpop - logpop.mean()) / logpop.std()
    score = affinity * 26.0 + logpop[None, :] * 0.55
    prob = 1.0 / (1.0 + np.exp(-(score - 3.0)))

    interactions = []
    for u in range(N_USERS):
        n = int(np.clip(rng.negative_binomial(5, 0.12), 6, 200))
        p = prob[u] / prob[u].sum()
        items = rng.choice(N_ITEMS, size=min(n, N_ITEMS), replace=False, p=p)
        ts = np.sort(rng.uniform(0, 365, len(items)))
        for it, t in zip(items, ts):
            interactions.append((u, int(it), float(t)))

    inter = np.array(interactions)
    return dict(interactions=inter, n_users=N_USERS, n_items=N_ITEMS,
                item_genre=item_genre, item_year=item_year,
                user_age_band=user_age_band, popularity=pop,
                user_taste=user_taste, item_topic=item_topic)


def leave_last_out(inter: np.ndarray):
    """Chronological leave-one-out: the newest interaction of each user is the
    test item. Random splits leak future behaviour and overstate recall."""
    order = np.lexsort((inter[:, 2], inter[:, 0]))
    inter = inter[order]
    train, test = [], {}
    uids = inter[:, 0].astype(int)
    bounds = np.r_[0, np.flatnonzero(np.diff(uids)) + 1, len(uids)]
    for a, b in zip(bounds[:-1], bounds[1:]):
        rows = inter[a:b]
        if len(rows) < 3:
            train.append(rows)
            continue
        train.append(rows[:-1])
        test[int(rows[0, 0])] = int(rows[-1, 1])
    return np.vstack(train), test

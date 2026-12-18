import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool


PAIR_FEATURES = ["content_cos", "als_cos", "log_shows_left", "log_shows_right",
                 "rate_left", "rate_right", "like_rate_diff"]


def fit_relevance(rel_train_features, seed):
    rel_model = CatBoostClassifier(
        iterations=180,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        thread_count=4,
        allow_writing_files=False,
        verbose=False,
    )
    rel_model.fit(
        rel_train_features[PAIR_FEATURES],
        rel_train_features["verdict"],
    )
    return rel_model


def examples(known, labels, pairs, batch=256):
    anchors = known.loc[known.y == 1, ["u", "i"]].rename(columns={"i": "src"})
    labels = labels[["u", "i", "y"]].rename(columns={"i": "dst"})
    edges = pairs[["src", "dst"]].assign(edge=pairs.index.to_numpy(dtype=np.int32))
    blocks = []
    for start in range(0, int(anchors.u.max()) + 1, batch):
        selected = anchors[anchors.u.between(start, start + batch - 1)]
        ratings = labels[labels.u.between(start, start + batch - 1)]
        block = selected.merge(edges, on="src").merge(ratings, on=["u", "dst"])
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def fit_attractiveness(pairs, train, seed):
    features = pairs.loc[train.edge, PAIR_FEATURES + ["rel"]].reset_index(drop=True)
    mask = train.u % 5 != 0
    X_train, X_val = features[mask], features[~mask]
    y_train_bin, y_val_bin = train.y[mask], train.y[~mask]
    train_pool_pw = Pool(data=X_train, label=y_train_bin)
    val_pool_pw = Pool(data=X_val,  label=y_val_bin)

    model_pw = CatBoostClassifier(
        loss_function='Logloss', eval_metric='AUC',
        iterations=500, learning_rate=0.05, depth=6,
        l2_leaf_reg=3.0, random_seed=seed, verbose=False,
        early_stopping_rounds=50, thread_count=4, allow_writing_files=False,
    )
    model_pw.fit(train_pool_pw, eval_set=val_pool_pw, use_best_model=True)
    return model_pw


def groups(examples, pairs):
    keys = ["u", "src"]
    stats = examples.groupby(keys).y.agg(["min", "max"])
    mixed = stats[stats["min"] != stats["max"]]
    df = examples.merge(mixed[[]], left_on=keys, right_index=True)
    df = df.join(pairs[["rel", "attr"]], on="edge")
    truth = df[df.y == 1].groupby(keys).dst.agg(set).to_dict()
    orders = {}
    for score in ["rel", "attr"]:
        order = df.sort_values([score, "dst"], ascending=[False, True])
        orders[score] = order.groupby(keys).dst.agg(list).to_dict()
        assert orders[score].keys() == truth.keys()
    return df, truth, orders


def recommend(known, pairs, popularity, limit, scores):
    n = len(popularity)
    edges = pairs.sort_values("src")
    ends = np.r_[0, np.cumsum(np.bincount(edges.src, minlength=n))]
    dst = edges.dst.to_numpy()
    values = {s: edges[s].to_numpy() for s in scores}
    result = {s: {} for s in scores}
    popular = {}
    for u, g in known.groupby("u", sort=False):
        allowed = np.ones(n, dtype=bool)
        allowed[g.i] = False
        popular[u] = popularity[allowed[popularity]][:limit].tolist()
        anchors = g.i.values[g.y.values == 1]
        if len(anchors) == 0:
            for score in scores:
                result[score][u] = []
            continue
        idx = np.concatenate([np.arange(ends[i], ends[i+1]) for i in anchors])
        idx = idx[allowed[dst[idx]]]
        ids, inverse = np.unique(dst[idx], return_inverse=True)
        for score in scores:
            best = np.zeros(len(ids))
            np.maximum.at(best, inverse, values[score][idx])
            result[score][u] = ids[np.lexsort((ids, -best))[:limit]].tolist()
    return popular, result

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from .content_als import ContentALS


def normalize_rows(matrix, eps=1e-12):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)


def cosine_for_pairs(left_idx, right_idx, embeddings):
    return np.sum(embeddings[left_idx] * embeddings[right_idx], axis=1)


def text_vectors(text, dim, seed):
    tfidf = TfidfVectorizer(
        token_pattern=r"(?u)\b[а-яёa-z]{4,}\b", min_df=3, max_df=0.15,
        max_features=45000, sublinear_tf=True, dtype=np.float32
    ).fit_transform(text.str.lower().str.replace("ё", "е"))
    svd = TruncatedSVD(dim, n_iter=6, random_state=seed)
    return tfidf, normalize_rows(svd.fit_transform(tfidf))


def fit_vectors(history, meta, params, seed):
    lead = meta.title + " " + meta.title + " " + meta.content.str[:450]
    _, content = text_vectors(lead, 96, seed)
    likes = history[history.y == 1]
    matrix = sp.csr_matrix(
        (np.ones(len(likes), dtype=np.float32), (likes.u, likes.i)),
        shape=(history.u.max() + 1, len(meta))
    )
    model = ContentALS(**params, random_state=seed)
    model.fit(matrix, content, verbose=False)
    return content, normalize_rows(model.get_item_factors(content))


def retrieve(index, embeddings, batch_size=384):
    neighbors = []
    for start in range(0, len(embeddings), batch_size):
        block = embeddings[start:start + batch_size]
        indices = index.kneighbors(block, return_distance=False)
        for source, ids in enumerate(indices, start):
            neighbors.append(ids[ids != source][:index.n_neighbors - 1])
    return np.asarray(neighbors, dtype=np.int32)


def candidates(content_index, als_index, content, als):
    blocks = []
    for index, vectors in [(content_index, content), (als_index, als)]:
        ids = retrieve(index, vectors)
        blocks.append(pd.DataFrame({
            "src": np.repeat(np.arange(len(ids), dtype=np.int32), ids.shape[1]),
            "dst": ids.ravel()
        }))
    return pd.concat(blocks).drop_duplicates().sort_values(["src", "dst"], ignore_index=True)


def add_pair_features(pairs, history, content, als):
    stats = history.groupby("i").y.agg(["size", "sum"]).reindex(range(len(content)))
    shows = stats["size"].to_numpy()
    rate = (stats["sum"].to_numpy() + 20 * history.y.mean()) / (shows + 20)
    left, right = pairs.src.to_numpy(), pairs.dst.to_numpy()
    for col, vectors in [("content_cos", content), ("als_cos", als)]:
        pairs[col] = np.concatenate([
            cosine_for_pairs(left[s:s+50000], right[s:s+50000], vectors)
            for s in range(0, len(left), 50000)
        ])
    for side, idx in [("left", left), ("right", right)]:
        pairs["log_shows_" + side] = np.log1p(shows[idx]).astype("float32")
        pairs["rate_" + side] = rate[idx].astype("float32")
    pairs["like_rate_diff"] = pairs.rate_left - pairs.rate_right
    return pairs


def weak_labels(pairs, meta, seed):
    X, E = text_vectors(meta.content.str[450:3450], 80, seed)
    valid = X.getnnz(axis=1) >= 12
    lex, latent = [], []
    for start in range(0, len(pairs), 10000):
        block = pairs.iloc[start:start+10000]
        a, b = block.src.values, block.dst.values
        lex.append(np.asarray(X[a].multiply(X[b]).sum(axis=1)).ravel())
        latent.append(cosine_for_pairs(a, b, E))
    mask = valid[pairs.src] & valid[pairs.dst]
    return mask, np.concatenate(lex), np.concatenate(latent)

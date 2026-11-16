"""Near-duplicate check (analysis plan section 5; thresholds confirmed 16 Nov 2026).

Step 1: 64-bit perceptual hash (pHash); pairs with Hamming distance <= 8 are candidates.
Step 2: a candidate is confirmed when cosine similarity of frozen ImageNet
        ConvNeXt-Tiny embeddings is >= 0.95.
Confirmed pairs are merged into clusters (union-find); clusters are the
resampling unit in the bootstrap for datasets without patient IDs.

Thresholds are fixed before any model result and must not be tuned.
"""

import numpy as np
import pandas as pd

HAMMING_MAX = 8
COSINE_MIN = 0.95


def phash_bits(image, hash_size=8):
    """Return a 64-element boolean array (imagehash pHash)."""
    import imagehash
    return imagehash.phash(image.convert("RGB"), hash_size=hash_size).hash.flatten()


def hamming_candidates(ids, bits, max_dist=HAMMING_MAX, other_ids=None, other_bits=None):
    """All pairs with Hamming distance <= max_dist.

    Within one set if other_* is None; otherwise across the two sets
    (e.g. training set vs external set).
    """
    A = np.asarray(bits, dtype=np.uint8)
    B = A if other_bits is None else np.asarray(other_bits, dtype=np.uint8)
    ids_b = ids if other_ids is None else other_ids
    # Hamming distance via matrix products on 0/1 arrays.
    d = A @ (1 - B).T + (1 - A) @ B.T
    if other_bits is None:
        i, j = np.where(np.triu(d <= max_dist, k=1))
    else:
        i, j = np.where(d <= max_dist)
    return pd.DataFrame({"id_a": np.asarray(ids)[i], "id_b": np.asarray(ids_b)[j],
                         "hamming": d[i, j].astype(int)})


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def confirm(candidates, embeddings, min_cos=COSINE_MIN):
    """Add cosine similarity and a confirmed flag. embeddings: dict id -> vector."""
    c = candidates.copy()
    c["cosine"] = [cosine(embeddings[a], embeddings[b]) for a, b in zip(c.id_a, c.id_b)]
    c["confirmed"] = c["cosine"] >= min_cos
    return c


def clusters(ids, confirmed_pairs):
    """Union-find over confirmed pairs. Returns Series id -> cluster id (smallest member)."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in confirmed_pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return pd.Series({i: find(i) for i in ids}, name="cluster_id")

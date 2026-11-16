import numpy as np
import pytest

from p4 import dedupe as D


def _img(seed, size=128):
    from PIL import Image
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((size, size))


def test_phash_finds_resized_copy_not_unrelated():
    pytest.importorskip("imagehash")
    a, b, c = _img(1), _img(1, 200), _img(2)
    bits = [D.phash_bits(x) for x in (a, b, c)]
    pairs = D.hamming_candidates(["a", "b", "c"], bits)
    got = {(r.id_a, r.id_b) for r in pairs.itertuples()}
    assert ("a", "b") in got
    assert ("a", "c") not in got and ("b", "c") not in got


def test_hamming_threshold_boundary():
    x = np.zeros(64, bool)
    y = x.copy(); y[:8] = True    # distance 8 -> candidate
    z = x.copy(); z[:9] = True    # distance 9 -> not
    p = D.hamming_candidates(["x", "y", "z"], [x, y, z])
    got = {(r.id_a, r.id_b, r.hamming) for r in p.itertuples()}
    assert ("x", "y", 8) in got
    assert not any(a == "x" and b == "z" for a, b, _ in got)


def test_cross_set_candidates():
    x = np.zeros(64, bool); y = x.copy(); y[0] = True
    p = D.hamming_candidates(["t1"], [x], other_ids=["e1"], other_bits=[y])
    assert list(p.itertuples(index=False)) == [("t1", "e1", 1)]


def test_confirm_and_clusters():
    import pandas as pd
    cand = pd.DataFrame({"id_a": ["a", "b", "d"], "id_b": ["b", "c", "e"], "hamming": [2, 3, 5]})
    emb = {"a": [1, 0], "b": [1, 0.01], "c": [1, 0.02], "d": [1, 0], "e": [0, 1]}
    conf = D.confirm(cand, emb)
    assert list(conf.confirmed) == [True, True, False]
    cl = D.clusters(list("abcde"), conf.loc[conf.confirmed, ["id_a", "id_b"]].values)
    assert cl["a"] == cl["b"] == cl["c"] == "a"
    assert cl["d"] == "d" and cl["e"] == "e"

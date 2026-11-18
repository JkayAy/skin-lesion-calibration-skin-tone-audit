import pandas as pd
from scripts.merge_external_clusters import merge, conflict_ids


def test_merge_unions_and_maps_prefix():
    ids = ["aaaaaaaa11", "bbbbbbbb22", "cccccccc33", "dddddddd44"]
    ours = pd.DataFrame({"image_id": ids, "cluster_id": ["aaaaaaaa11", "aaaaaaaa11", "cccccccc33", "dddddddd44"]})
    ext = [["x_f1_1_bbbbbbbb", "y_f2_2_cccccccc"], ["z_f1_3_eeeeeeee"]]
    cl, info = merge(ours, ext, ids)
    c = dict(zip(cl.image_id, cl.cluster_id))
    assert c["aaaaaaaa11"] == c["bbbbbbbb22"] == c["cccccccc33"] != c["dddddddd44"]
    assert info["external_names_unmapped"] == 1 and info["external_clusters_used"] == 1


def test_conflicts():
    cl = pd.DataFrame({"image_id": list("abc"), "cluster_id": ["a", "a", "c"]})
    lab = pd.DataFrame({"image_id": list("abc"), "malignant": [0, 1, 1]})
    bad, n = conflict_ids(lab, cl)
    assert bad == {"a", "b"} and n == 1

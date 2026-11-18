"""Deviation 8: merge our Fitzpatrick17k near-duplicate clusters with the manually verified
duplicate clusters of Abhishek, Jain and Hamarneh (Scientific Data 2025; repository
kakumarabhishek/Corrected-Skin-Image-Datasets, commit ac655ac, file
Fitzpatrick17k/Fitzpatrick17k_Analysis/AnalysesOutputFiles/complete_clusters.txt, Apache-2.0).

Their image names end with the first 8 hex digits of the image MD5, which is our image_id;
names whose prefix is absent or ambiguous are counted and skipped. Clusters are merged by
union-find (an image in any shared cluster joins the two). The pre-registered rule for
diagnosis-label conflicts is then reapplied on the merged clusters: a merged cluster whose
members disagree on malignancy is removed from all metrics, separately for the primary and the
original labelling. The conflicting-tone rule needs no change: analyse.py applies it per scheme
from whatever cluster file it is given.

  python scripts/merge_external_clusters.py --labels labels/fitzpatrick17k_labels.csv \
      --labels-orig labels/fitzpatrick17k_labels_original.csv --clusters <F>/dedupe_f17k/f17k_clusters.csv \
      --external <F>/ext_abhishek/complete_clusters.txt --outdir <F>/dedupe_f17k_merged
"""

import argparse
import ast
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def merge(ours: pd.DataFrame, external: list[list[str]], ids: list[str]):
    pre = defaultdict(list)
    for i in ids:
        pre[i[:8]].append(i)
    uf = UF(ids)
    for _, g in ours[ours.image_id.isin(set(ids))].groupby("cluster_id"):
        m = g.image_id.tolist()
        for x in m[1:]:
            uf.union(m[0], x)
    unmapped, used = 0, 0
    for c in external:
        m = []
        for n in c:
            p = n.rsplit("_", 1)[-1]
            if len(pre.get(p, [])) == 1:
                m.append(pre[p][0])
            else:
                unmapped += 1
        used += len(m) > 1
        for x in m[1:]:
            uf.union(m[0], x)
    out = pd.DataFrame({"image_id": ids, "cluster_id": [uf.find(i) for i in ids]})
    return out, {"external_clusters": len(external), "external_clusters_used": used,
                 "external_names_unmapped": unmapped}


def conflict_ids(lab: pd.DataFrame, cl: pd.DataFrame):
    d = lab.merge(cl, on="image_id")
    nu = d.groupby("cluster_id")["malignant"].nunique()
    bad = set(nu[nu > 1].index)
    return set(d.loc[d.cluster_id.isin(bad), "image_id"]), len(bad)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("labels", "labels-orig", "clusters", "external", "outdir"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    a.outdir.mkdir(parents=True, exist_ok=True)
    lab = pd.read_csv(a.labels, dtype={"image_id": str})
    orig = pd.read_csv(a.labels_orig, dtype={"image_id": str})
    ours = pd.read_csv(a.clusters, dtype=str)
    ext = [ast.literal_eval(l) for l in a.external.read_text().splitlines() if l.strip()]
    ids = sorted(set(ours.image_id))
    cl, info = merge(ours, ext, ids)
    info.update({"images": len(ids), "clusters_ours": int(ours.cluster_id.nunique()),
                 "clusters_merged": int(cl.cluster_id.nunique()),
                 "images_in_multi_image_clusters_ours": int(ours.groupby("cluster_id").image_id.transform("size").gt(1).sum()),
                 "images_in_multi_image_clusters_merged": int(cl.groupby("cluster_id").image_id.transform("size").gt(1).sum()),
                 "largest_merged_cluster": int(cl.groupby("cluster_id").size().max())})
    cl.to_csv(a.outdir / "f17k_clusters_merged.csv", index=False)
    for name, df, fn in (("primary", lab, "fitzpatrick17k_labels_mc.csv"),
                         ("original", orig, "fitzpatrick17k_labels_original_mc.csv")):
        bad, nbad = conflict_ids(df, cl)
        kept = df[~df.image_id.isin(bad)]
        kept.to_csv(a.outdir / fn, index=False)
        info[f"label_conflict_{name}"] = {"clusters": nbad, "images_removed": len(bad), "images_kept": len(kept),
                                          "malignant_kept": int(kept.malignant.astype(int).sum())}
    info["inputs_sha256"] = {k: sha(getattr(a, k.replace("-", "_"))) for k in ("labels", "labels-orig", "clusters", "external")}
    (a.outdir / "merge_report.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

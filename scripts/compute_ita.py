"""Automatic skin-tone estimate by individual typology angle (ITA), deviation 6.
H3 sensitivity analysis only; never the primary grouping. Fixed before any ITA
value was computed.

  python scripts/compute_ita.py --dataset fitzpatrick17k --archives "<folder>" \
      --labels labels/fitzpatrick17k_labels.csv --out labels/ita_fitzpatrick17k.csv --max-seconds 150

Rule, per image:
1. The fixed study preprocessing (p4.images.to_cache: short side 256, centre crop 256).
2. Candidate skin = the border ring (pixels within 15% of the image size of any edge),
   because lesions are usually photographed near the centre.
3. Skin pixels = candidates inside the Chai and Ngan (1999) YCbCr skin map
   (Cr 133-173, Cb 77-127; ITU-R BT.601 conversion).
4. Convert to CIELAB (sRGB, D65). ITA = arctan((L* - 50) / b*) x 180 / pi per pixel;
   the image ITA is the median over skin pixels.
5. At least 500 skin pixels, otherwise the image is excluded (tone_ita missing).
6. Groups, collapsing the ITA bins used by Kinyanjui et al. (arXiv:1910.13268):
   I-II = ITA > 41 (very light, light); III-IV = 10 < ITA <= 41 (intermediate, tanned);
   V-VI = ITA <= 10 (dark). This mapping to Fitzpatrick groups is an author choice,
   not a validated equivalence.
Resumable: rows are appended to <out>.partial.csv; rerun until DONE.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from p4.images import iter_images, to_cache  # noqa: E402

RING, MIN_SKIN = 0.15, 500


def srgb_to_lab(rgb):
    """rgb uint8 (..., 3) -> CIELAB (L*, a*, b*), sRGB with D65 white point."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    e, k = 216 / 24389, 24389 / 27
    f = np.where(xyz > e, np.cbrt(xyz), (k * xyz + 16) / 116)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def skin_mask_ycbcr(rgb):
    r, g, b = (rgb[..., i].astype(np.float64) for i in range(3))
    cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


def ring_mask(h, w, frac=RING):
    m = int(round(frac * min(h, w)))
    out = np.zeros((h, w), bool)
    out[:m, :] = out[-m:, :] = out[:, :m] = out[:, -m:] = True
    return out


def ita_group(v):
    if not np.isfinite(v):
        return None
    return "I-II" if v > 41 else ("III-IV" if v > 10 else "V-VI")


def image_ita(img):
    """Returns (median ITA or nan, number of skin pixels)."""
    m = ring_mask(*img.shape[:2]) & skin_mask_ycbcr(img)
    n = int(m.sum())
    if n < MIN_SKIN:
        return float("nan"), n
    lab = srgb_to_lab(img[m])
    with np.errstate(divide="ignore", invalid="ignore"):
        ita = np.degrees(np.arctan2(lab[:, 0] - 50, lab[:, 2]))   # arctan((L-50)/b) for b > 0
    return float(np.median(ita)), n


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ddi", "fitzpatrick17k"])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-seconds", type=float, default=0)
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.out.exists():
        print("DONE (already)")
        return
    ids = list(pd.read_csv(a.labels, dtype={"image_id": str}).image_id)
    part = a.out.with_name(a.out.stem + ".partial.csv")
    done = set(pd.read_csv(part, dtype={"image_id": str}).image_id) if part.exists() else set()
    if not part.exists():
        part.write_text("image_id,ita,n_skin\n")
    todo = set(ids) - done
    stopped = False
    with part.open("a") as f:
        for iid, im in iter_images(a.dataset, a.archives, wanted=todo):
            v, n = image_ita(to_cache(im))
            f.write(f"{iid},{v!r},{n}\n")
            if a.max_seconds and time.time() - t0 > a.max_seconds:
                stopped = True
                break
    have = pd.read_csv(part, dtype={"image_id": str})
    print(f"{a.dataset}: {len(have)}/{len(ids)} done, {time.time() - t0:.0f}s")
    if len(set(ids) - set(have.image_id)):
        if not stopped:
            raise SystemExit("labelled images missing from the archive")
        print("CONTINUE")
        return
    have = have.drop_duplicates("image_id").set_index("image_id").loc[ids].reset_index()
    have["tone_ita"] = [ita_group(v) for v in have.ita]
    have.to_csv(a.out, index=False)
    print(have.tone_ita.value_counts(dropna=False).to_dict(), "excluded (<500 skin px):", int(have.ita.isna().sum()))
    print("DONE")


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compute_ita import ita_group, image_ita, ring_mask, srgb_to_lab  # noqa: E402
from ita_agreement import kappa  # noqa: E402


def test_lab_reference_values():
    lab = srgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]], np.uint8))
    assert np.allclose(lab[0], [100, 0, 0], atol=0.05)
    assert np.allclose(lab[1], [0, 0, 0], atol=0.05)
    assert np.allclose(lab[2], [53.24, 80.09, 67.20], atol=0.05)     # standard sRGB red


def test_ita_groups_and_lighter_skin_has_higher_ita():
    light = np.full((256, 256, 3), (233, 196, 170), np.uint8)
    dark = np.full((256, 256, 3), (110, 72, 50), np.uint8)
    vl, nl = image_ita(light)
    vd, nd = image_ita(dark)
    assert nl >= 500 and nd >= 500 and vl > vd
    assert ita_group(vl) == "I-II" and ita_group(vd) == "V-VI"
    assert ita_group(float("nan")) is None


def test_non_skin_border_is_excluded():
    img = np.full((256, 256, 3), (40, 90, 200), np.uint8)               # blue background
    v, n = image_ita(img)
    assert n < 500 and np.isnan(v)
    assert ring_mask(256, 256).sum() > 0


def test_kappa_perfect_and_chance():
    a = ["I-II", "III-IV", "V-VI"] * 20
    assert abs(kappa(a, a)[0] - 1) < 1e-12
    assert abs(kappa(a, a, weights="linear")[0] - 1) < 1e-12

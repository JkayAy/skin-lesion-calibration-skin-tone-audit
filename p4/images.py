"""Read study images straight from the downloaded archives, and the one fixed
preprocessing used for every dataset (analysis plan section 6).

Archives (names as downloaded, in one folder):
  pad_ufes_20    zr7vgbcyr2-1.zip  (images/imgs_part_{1,2,3}.zip inside)
  ham10000       HAM10000_images_part_1.zip, HAM10000_images_part_2.zip
  ddi            Files_files.zip
  fitzpatrick17k fitzpatrick17k.zip (data/finalfitz17k/<md5hash>.jpg)
"""

import io
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

CACHE_SIZE = 256      # short side resized to 256 (bicubic), centre crop 256x256
INPUT_SIZE = 224      # eval: centre crop 224; train: random crop 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_cache(im, size=CACHE_SIZE):
    """Fixed preprocessing: RGB, short side -> size (bicubic), centre crop size x size, uint8."""
    im = im.convert("RGB")
    s = size / min(im.size)
    w, h = max(size, round(im.size[0] * s)), max(size, round(im.size[1] * s))
    im = im.resize((w, h), Image.BICUBIC)
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def iter_images(dataset, folder, wanted=None):
    """Yield (image_id, PIL image). image_id matches the labels files.

    wanted: optional set of image_ids; others are skipped without decoding.
    """
    folder = Path(folder)

    def _from_zip(z, prefix_strip, ext):
        for n in sorted(z.namelist()):
            if not n.lower().endswith(ext):
                continue
            base = os.path.basename(n)
            iid = base if dataset in ("pad_ufes_20", "ddi") else base[: -len(ext)]
            if wanted is not None and iid not in wanted:
                continue
            yield iid, Image.open(io.BytesIO(z.read(n)))

    if dataset == "ddi":
        yield from _from_zip(zipfile.ZipFile(folder / "Files_files.zip"), "", ".png")
    elif dataset == "fitzpatrick17k":
        yield from _from_zip(zipfile.ZipFile(folder / "fitzpatrick17k.zip"), "", ".jpg")
    elif dataset == "ham10000":
        for part in ("HAM10000_images_part_1.zip", "HAM10000_images_part_2.zip"):
            yield from _from_zip(zipfile.ZipFile(folder / part), "", ".jpg")
    elif dataset == "pad_ufes_20":
        outer = zipfile.ZipFile(folder / "zr7vgbcyr2-1.zip")
        for p in sorted(n for n in outer.namelist() if n.endswith(".zip")):
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td) / "part.zip"
                with outer.open(p) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
                with zipfile.ZipFile(tmp) as z:
                    yield from _from_zip(z, "", ".png")
    else:
        raise ValueError(dataset)


def normalise(batch_uint8):
    """(N,H,W,3) uint8 -> (N,3,H,W) float32, ImageNet mean/std."""
    x = batch_uint8.astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2)


def centre_crop(batch, size=INPUT_SIZE):
    h, w = batch.shape[1:3]
    t, l = (h - size) // 2, (w - size) // 2
    return batch[:, t:t + size, l:l + size]

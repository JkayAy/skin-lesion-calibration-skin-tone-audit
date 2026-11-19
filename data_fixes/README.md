# Data-quality records

These files list individual images that were excluded or merged, and why. They are errata
records, not datasets, and are needed to reproduce the analysis exactly.

The rows contain identifiers and diagnosis labels taken from the source datasets, so they are
NOT covered by this repository's Apache-2.0 licence. They remain under the licence of the dataset
they come from:

| File | Source dataset | Licence of the rows |
|---|---|---|
| `pad_identical_image_pairs.csv`, `pad_identical_image_exclusions.csv` | PAD-UFES-20 | CC BY 4.0 |
| `ham_lesion_merges.csv` | HAM10000 | CC BY-NC 4.0 (non-commercial) |
| `f17k_label_conflict_exclusions.csv` | Fitzpatrick17k | CC BY-NC-SA 3.0 (non-commercial, share-alike) |

No image, and no full label file, is included.

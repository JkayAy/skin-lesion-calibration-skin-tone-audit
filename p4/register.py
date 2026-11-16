"""Dataset register for Paper 4.

Single source of truth for source, version, licence and commercial-use status.
Mirrors section 4 of the pre-registration note. Change it only through the
deviations log once the note is frozen.
"""

DATASETS = {
    "pad_ufes_20": {
        "source": "Mendeley Data",
        "doi": "10.17632/zr7vgbcyr2.1",
        "version": "1",
        "licence": "CC BY 4.0",
        "commercial_use": False,  # allowed by licence, but our models also use NC data
        "commercial_note": "CC BY 4.0 permits commercial use; models in this study are research-only because they are evaluated with non-commercial data.",
        "role": "train (Arm A)",
    },
    "ham10000": {
        "source": "Harvard Dataverse",
        "doi": "10.7910/DVN/DBW86T",
        "version": "4.0 (V4), confirmed on the dataset page 16 Nov 2026",
        "citation": "Tschandl, Philipp, 2018, \"The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions\", https://doi.org/10.7910/DVN/DBW86T, Harvard Dataverse, V4, UNF:6:KCZFcBLiFE5ObWcTc2ZBOA== [fileUNF]",
        "host": "ViDIR Dataverse (Medical University of Vienna), Harvard Dataverse",
        "licence": "CC BY-NC 4.0",
        "commercial_use": False,
        "role": "train (Arm B)",
    },
    "fitzpatrick17k": {
        "source": "github.com/mattgroh/fitzpatrick17k",
        "doi": None,
        "version": "fitzpatrick17k.csv as attached 15 Nov 2026 (hash recorded in manifest)",
        "licence": "CC BY-NC-SA 3.0",
        "commercial_use": False,
        "role": "external test (primary for H1/H2)",
    },
    "ddi": {
        "source": "Stanford AIMI via Redivis",
        "doi": "10.71718/kqee-3z39",
        "version": "ddi_metadata.csv as downloaded 15 Nov 2026 (hash recorded in manifest)",
        "licence": "Stanford Research Use Agreement (non-commercial)",
        "commercial_use": False,
        "role": "external test (biopsy-confirmed replication)",
    },
}

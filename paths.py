"""All downloads, numerical intermediates and fresh runs stay outside the source tree."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("DETRIS_WORK", ROOT.parent / "work")).resolve()
ASSETS = WORK / "assets"
UPSTREAM = ROOT.parent / "research" / "upstream"
REV = "c94b1e1e5253f51eb3a924fe944a455ffe1d75d6"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected(k, mode):
    """Keep running moments, frozen encoders and counters out of the optimizer."""
    if not k.endswith((".weight", ".bias", "_weight", "_bias")):
        return False
    return {
        "none": False,
        "projector": k.startswith("proj.txt."),
        "last": k.startswith(("dinov2.blocks.11.adapter.", "proj.txt.")),
        "adapters": ".adapter." in k or k.startswith("proj.txt."),
        "all": ".adapter." in k or k.startswith(("proj.", "neck.", "decoder.")),
    }[mode]

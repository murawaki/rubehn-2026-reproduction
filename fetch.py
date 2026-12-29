"""Fetch the public evaluation inputs and optional encoder files."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data"
CACHE = ROOT / "cache"
PROMPTS = json.loads((ROOT / "instructions.json").read_text())
MODELS = {
    "mpnet": (
        "sentence-transformers/all-mpnet-base-v2",
        "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    ),
    "0.6B": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
    "4B": ("Qwen/Qwen3-Embedding-4B", "5cf2132abc99cad020ac570b19d031efec650f2b"),
}
DATA = {
    "reference.zip": (
        "https://codeload.github.com/calc-project/concept-embeddings/zip/471d0e74ee092c3915f6d9d8c2bfe88ad329e854",
        "23a1d7909bc2b6b73befa3973e0ebbce1d70e0330143b06b2e72605e16bfea8e",
    ),
    "concepticon.tsv": (
        "https://raw.githubusercontent.com/concepticon/concepticon-data/918bc44e123952a6ab5733be36c2d463799c23b4/concepticondata/concepticon.tsv",
        "f96a72b8dc18053098378cee1e18b13ba923d3380340b4164e8a7db415c5d4b8",
    ),
    "Kiss-1973-EAT.tsv": (
        "https://raw.githubusercontent.com/concepticon/norare-data/4d6090515ea5422570ed62651ec58240b2a5e66a/datasets/Kiss-1973-EAT/Kiss-1973-EAT.tsv",
        "45c85004249627ef8053a4536ff8fba3b9989377f3125deadd917b62d1932d6c",
    ),
}


def definitions():
    with (RAW / "concepticon.tsv").open(encoding="utf-8") as f:
        return [
            (r["ID"], r["GLOSS"], r["DEFINITION"])
            for r in csv.DictReader(f, delimiter="\t")
        ]


def fetch(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)
    src = path
    if not path.exists():
        print("Downloading", path.name, flush=True)
        src = path.with_name(path.name + ".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", url, "-o", str(src)], check=True
        )
    with src.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(
                f"SHA-256 mismatch for {src}. Check the source before retrying."
            )
    if src != path:
        src.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=[])
    args = parser.parse_args()
    for filename, (url, digest) in DATA.items():
        fetch(RAW / filename, url, digest)
    for key in args.models:
        repo, rev = MODELS[key]
        for line in (ROOT / "models.sha256").read_text().splitlines():
            digest, path = line.split()
            name, filename = path.split("/", 1)
            if name == repo.split("/")[-1]:
                fetch(
                    ROOT / "models" / path,
                    f"https://huggingface.co/{repo}/resolve/{rev}/{filename}",
                    digest,
                )
    print("Verified requested files.")


if __name__ == "__main__":
    main()

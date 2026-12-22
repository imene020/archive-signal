"""Download the ICDAR 2019 post-OCR competition data and the Gallica press shard.

ICDAR 2019 Competition on Post-OCR Text Correction (Rigaud et al., ICDAR 2019):
aligned OCR output and gold standard for digitised historical documents in nine
European languages.  Hugging Face mirror: FrancophonIA/ICDAR_2019_Competition_
Post-OCR_Text_Correction.

Gallica press: PleIAs/Post-OCR-Correction, gallica_presse shards -- real pages of
French historical periodicals digitised by the Bibliotheque nationale de France,
released CC0.

Writes data_raw/ (the files as downloaded) and results/corpus.json.gz.
"""
from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data_raw"
RES = ROOT / "results"

ICDAR = "FrancophonIA/ICDAR_2019_Competition_Post-OCR_Text_Correction"
PLEIAS = "PleIAs/Post-OCR-Correction"

# Nine languages in the competition data.  FR is the target language for this
# project; the rest give the cross-language comparison.
LANGS = ["FR", "DE", "EN", "ES", "NL", "PL", "CZ", "BG", "SL"]

SPLITS = {
    "train": "data/training_18M_without_Finnish",
    "eval": "data/evaluation_4M_without_Finnish",
}

SECTION = re.compile(r"\[(OCR_toInput|OCR_aligned|\s*GS_aligned)\]")


def fetch_icdar() -> Path:
    patterns = [f"{p}/{lang}/**" for p in SPLITS.values() for lang in LANGS]
    local = snapshot_download(
        repo_id=ICDAR,
        repo_type="dataset",
        local_dir=str(RAW / "icdar"),
        allow_patterns=patterns,
        max_workers=8,
    )
    return Path(local)


def fetch_gallica() -> Path:
    local = snapshot_download(
        repo_id=PLEIAS,
        repo_type="dataset",
        local_dir=str(RAW / "pleias"),
        allow_patterns=["gallica_presse_1_1.parquet", "README.md"],
        max_workers=4,
    )
    return Path(local)


def parse_icdar(path: Path) -> dict | None:
    """Split one competition file into its three sections.

    The aligned pair uses '@' to mark a gap in one of the two strings, so the
    aligned OCR and gold strings have equal length and align character by
    character.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    parts = {}
    marks = list(SECTION.finditer(text))
    if len(marks) < 3:
        return None
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        key = m.group(1).strip()
        parts[key] = text[m.end():end].strip("\n")
    ocr_a = parts.get("OCR_aligned")
    gs_a = parts.get("GS_aligned")
    raw = parts.get("OCR_toInput")
    if ocr_a is None or gs_a is None or raw is None:
        return None
    if len(ocr_a) != len(gs_a):
        # A handful of files are malformed; drop them rather than guess.
        return None
    return {"raw": raw, "ocr_aligned": ocr_a, "gs_aligned": gs_a}


def build_corpus(icdar_dir: Path) -> list[dict]:
    records = []
    for split, sub in SPLITS.items():
        for lang in LANGS:
            d = icdar_dir / sub / lang
            if not d.is_dir():
                print(f"  missing {split}/{lang}", file=sys.stderr)
                continue
            files = sorted(d.rglob("*.txt"))
            kept = 0
            for f in files:
                rec = parse_icdar(f)
                if rec is None:
                    continue
                rec.update(
                    lang=lang,
                    split=split,
                    source=f"{f.parent.name}/{f.name}",
                )
                records.append(rec)
                kept += 1
            print(f"  {split:5s} {lang}: {kept:5d} / {len(files)} files")
    return records


def main() -> None:
    RAW.mkdir(exist_ok=True)
    RES.mkdir(exist_ok=True)

    print("downloading ICDAR 2019 post-OCR competition data ...")
    icdar_dir = fetch_icdar()
    print("parsing ...")
    records = build_corpus(icdar_dir)
    print(f"total usable records: {len(records)}")

    out = RES / "corpus.json.gz"
    with gzip.open(out, "wt", encoding="utf-8") as fh:
        json.dump(records, fh, ensure_ascii=False)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")

    print("downloading one Gallica press shard ...")
    try:
        g = fetch_gallica()
        print(f"  gallica at {g}")
    except Exception as exc:  # the shard is optional
        print(f"  gallica download failed: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()

import gzip, json, pathlib
from archive_signal.align import Alignment

def load(path="results/corpus.json.gz"):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    return [
        Alignment(ocr=r["ocr_aligned"], gold=r["gs_aligned"], lang=r["lang"],
                  split=r["split"], source=r["source"])
        for r in raw
    ]

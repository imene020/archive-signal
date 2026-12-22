"""Run the whole bench.  `python run_all.py <stage>`; stages: rates, correct,
cross, floor, all."""
from __future__ import annotations

import collections
import gzip
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from archive_signal.align import Alignment, corpus_rates, token_pairs
from archive_signal.correct import Corrector
from archive_signal.detect import CharLM, build_examples, flag_report, FEATURES
from archive_signal.downstream import (
    confusion_table, detection_power, floor,
)

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LANGS = ["FR", "DE", "EN", "ES", "NL", "PL", "CZ", "BG", "SL"]
TOKEN_LIMIT = 20000
SEED = 20261222


def load() -> dict[tuple[str, str], list[Alignment]]:
    with gzip.open(RES / "corpus.json.gz", "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    by: dict[tuple[str, str], list[Alignment]] = collections.defaultdict(list)
    for r in raw:
        a = Alignment(
            ocr=r["ocr_aligned"], gold=r["gs_aligned"],
            lang=r["lang"], split=r["split"], source=r["source"],
        )
        by[(a.lang, a.split)].append(a)
    return by


def save(name: str, obj) -> None:
    RES.mkdir(exist_ok=True)
    with open(RES / f"{name}.json", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=float)
    print(f"  wrote results/{name}.json")


def fit_detector(
    train: list[Alignment], corrector: Corrector, lm: CharLM,
) -> tuple[LogisticRegression, np.ndarray, np.ndarray]:
    X, y, _ = build_examples(train, corrector, lm, limit=TOKEN_LIMIT)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    clf = LogisticRegression(max_iter=2000).fit((X - mu) / sd, y)
    return clf, mu, sd


# ---------------------------------------------------------------- stage: rates
def stage_rates(by) -> dict:
    out = {}
    for lang in LANGS:
        for split in ("train", "eval"):
            r = corpus_rates(by[(lang, split)])
            out[f"{lang}_{split}"] = r
        print(f"  {lang}: eval CER {out[f'{lang}_eval']['cer']:.4f} "
              f"WER {out[f'{lang}_eval']['wer']:.4f}")
    # Error taxonomy for the target language.
    ops = collections.Counter()
    for a in by[("FR", "train")]:
        ops.update(a.ops())
    total = sum(ops.values())
    kinds = collections.Counter()
    for (kind, g, o), n in ops.items():
        kinds[kind] += n
    out["FR_error_kinds"] = {k: v / total for k, v in kinds.items()}
    out["FR_top_confusions"] = [
        {"kind": k, "gold": g, "ocr": o, "share": n / total}
        for (k, g, o), n in ops.most_common(15)
    ]
    return out


# -------------------------------------------------------------- stage: correct
def stage_correct(by) -> dict:
    tr, ev = by[("FR", "train")], by[("FR", "eval")]
    corrector = Corrector().fit(tr, min_count=2)
    lm = CharLM().fit([a.gold_text for a in tr])
    clf, mu, sd = fit_detector(tr, corrector, lm)

    X, y, pairs = build_examples(ev, corrector, lm, limit=TOKEN_LIMIT * 2)
    score = clf.predict_proba((X - mu) / sd)[:, 1]
    auroc = roc_auc_score(y, score)
    print(f"  detector AUROC {auroc:.4f} on {len(y)} tokens")

    props_id = {}
    props_plain = {}
    for _, o in pairs:
        if o not in props_id:
            props_id[o] = corrector.correct(o, gated=True, identity=True)
            props_plain[o] = corrector.correct(o, gated=True, identity=False)

    before = float(np.mean([g.lower() != o.lower() for g, o in pairs]))
    policies = {}
    for label, margin, gated, thr, use_id in [
        ("naive: nearest lexicon word", -1e18, False, 0.0, False),
        ("gated on lexicon membership", -1e18, True, 0.0, False),
        ("gated + identity hypothesis", 1.0, True, 0.0, True),
        ("gated + identity + detector", 1.0, True, 0.7, True),
    ]:
        props = props_id if use_id else props_plain
        fixed = broke = applied = 0
        for i, (g, o) in enumerate(pairs):
            if gated and corrector.in_lexicon(o):
                p, m = o, 1e9
            else:
                p, m = props[o]
            use = p.lower() != o.lower() and m >= margin and score[i] >= thr
            if use:
                applied += 1
            final = p if use else o
            if g.lower() != o.lower() and final.lower() == g.lower():
                fixed += 1
            if g.lower() == o.lower() and final.lower() != g.lower():
                broke += 1
        after = (before * len(pairs) - fixed + broke) / len(pairs)
        policies[label] = {
            "applied": applied, "fixed": fixed, "broke": broke,
            "wer_before": before, "wer_after": after,
            "relative_change": (before - after) / before,
        }
        print(f"  {label:32s} fixed {fixed:5d} broke {broke:5d} "
              f"WER {before:.4f} -> {after:.4f}")

    det = {
        "auroc": auroc,
        "n_tokens": int(len(y)),
        "error_rate": float(y.mean()),
        "coefficients": dict(zip(FEATURES, clf.coef_[0].round(3).tolist())),
        "flagging": {str(r): flag_report(y, score, r) for r in (0.1, 0.2, 0.3)},
    }
    pickle.dump(
        {"pairs": pairs, "score": score, "y": y},
        open("/tmp/fr_eval.pkl", "wb"),
    )
    return {"detector": det, "correction": policies}


# ---------------------------------------------------------------- stage: cross
def stage_cross(by) -> dict:
    import gc
    out = {}
    fr_bits = None
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else LANGS
    prev = RES / "cross.json"
    if prev.exists():
        out = json.loads(prev.read_text())
    if (RES / "fr_detector.pkl").exists():
        fr_bits = pickle.load(open(RES / "fr_detector.pkl", "rb"))
    for lang in LANGS:
        if lang not in only:
            continue
        tr, ev = by[(lang, "train")], by[(lang, "eval")]
        if not tr or not ev:
            continue
        t0 = time.time()
        # Big training splits make a huge deletion index; trim the long tail.
        corrector = Corrector().fit(tr, min_count=2 if len(tr) < 1000 else 5)
        lm = CharLM().fit([a.gold_text for a in tr])
        clf, mu, sd = fit_detector(tr, corrector, lm)
        X, y, _ = build_examples(ev, corrector, lm, limit=TOKEN_LIMIT)
        s = clf.predict_proba((X - mu) / sd)[:, 1]
        own = roc_auc_score(y, s) if y.min() != y.max() else float("nan")
        row = {
            "auroc_own_language": own,
            "error_rate": float(y.mean()),
            "lexicon": len(corrector.counts),
            "n_tokens": int(len(y)),
        }
        if lang == "FR":
            fr_bits = (clf, mu, sd)
            pickle.dump(fr_bits, open(RES / "fr_detector.pkl", "wb"))
        if lang != "FR" and fr_bits is not None:
            clf_fr, mu_fr, sd_fr = fr_bits
            s_fr = clf_fr.predict_proba((X - mu_fr) / sd_fr)[:, 1]
            row["auroc_french_detector"] = (
                roc_auc_score(y, s_fr) if y.min() != y.max() else float("nan")
            )
        out[lang] = row
        print(f"  {lang}: own {row['auroc_own_language']:.3f}"
              + (f"  FR-transfer {row['auroc_french_detector']:.3f}"
                 if "auroc_french_detector" in row else "")
              + f"   ({time.time() - t0:.0f}s)")
        del corrector, lm, clf, X, y, s
        gc.collect()
    return out


# ---------------------------------------------------------------- stage: floor
def stage_floor(by) -> dict:
    lang = sys.argv[2] if len(sys.argv) > 2 else "FR"
    tr, ev = by[(lang, "train")], by[(lang, "eval")]
    corrector = Corrector().fit(tr, min_count=2 if len(tr) < 1000 else 5)

    gold_docs = [a.gold_text for a in ev]
    ocr_docs = [a.ocr_text for a in ev]

    cache: dict[str, str] = {}
    corrected_docs = []
    for text in ocr_docs:
        toks = text.split()
        out = []
        for tok in toks:
            if tok not in cache:
                p, m = corrector.correct(tok, gated=True)
                cache[tok] = p if m >= 1.0 else tok
            out.append(cache[tok])
        corrected_docs.append(" ".join(out))
    print(f"  corrected {len(corrected_docs)} documents "
          f"({len(cache)} distinct tokens)")

    # Marker terms: frequent French gold words, so the planted signal looks like
    # ordinary vocabulary rather than a tag the detector can trivially find.
    freq = collections.Counter()
    for a in tr:
        for g, _ in token_pairs(a):
            w = g.lower()
            if w.isalpha() and len(w) >= 5:
                freq[w] += 1
    markers = [w for w, _ in freq.most_common(400)[200:240]]

    # A planted marker is damaged at the measured token error rate of the
    # stream it lands in, using the real character confusions, so the OCR
    # stream is not credited with a signal it could not carry.
    rates = {
        "gold": 0.0,
        "ocr": corpus_rates(ev)["wer"],
        "corrected": corpus_rates(ev)["wer"],
    }
    res = detection_power(
        gold_docs, ocr_docs, corrected_docs,
        markers=markers,
        corrupt=rates,
        confusions=confusion_table(corrector.channel),
        strengths=[8.0, 16.0, 24.0, 32.0, 48.0, 64.0, 96.0],
        n_trials=20,
    )
    res["language"] = lang
    res["cer"] = corpus_rates(ev)["cer"]
    res["markers"] = markers
    res["floor_at_80pct"] = {
        k: floor(v, 0.8) for k, v in res["power"].items()
    }
    for k, v in res["power"].items():
        print(f"  {k:10s} power {v}  floor {res['floor_at_80pct'][k]}")
    return res


STAGES = {
    "rates": stage_rates,
    "correct": stage_correct,
    "cross": stage_cross,
    "floor": stage_floor,
}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    by = load()
    todo = STAGES if which == "all" else {which: STAGES[which]}
    for name, fn in todo.items():
        print(f"[{name}]")
        t0 = time.time()
        suffix = f"_{sys.argv[2]}" if name == "floor" and len(sys.argv) > 2 else ""
        save(name + suffix, fn(by))
        print(f"  {name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

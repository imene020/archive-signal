"""Knowing which tokens not to trust, without the gold standard.

A research database built from OCR'd archives is only usable if it carries an
honest flag on the parts that are probably wrong.  This module scores every
token for the probability that the OCR got it wrong, using only features that
are available at inference time: a lexicon and a character language model built
from the training split, the shape of the token, and the corrector's own
candidate set.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .align import Alignment, token_pairs
from .correct import Corrector

FEATURES = [
    "in_lexicon",
    "log_freq",
    "char_lm",
    "length",
    "nonalpha_frac",
    "has_digit",
    "n_candidates",
    "best_margin",
]


class CharLM:
    """Add-k character trigram model over gold text."""

    def __init__(self, k: float = 0.5) -> None:
        self.k = k
        self.tri: Counter = Counter()
        self.bi: Counter = Counter()
        self.vocab: set[str] = set()

    def fit(self, texts: list[str]) -> "CharLM":
        for t in texts:
            s = f"  {t.lower()} "
            self.vocab.update(s)
            for i in range(len(s) - 2):
                self.tri[s[i:i + 3]] += 1
                self.bi[s[i:i + 2]] += 1
        return self

    def logprob(self, token: str) -> float:
        """Mean log probability per character."""
        s = f"  {token.lower()} "
        v = max(len(self.vocab), 1)
        total = 0.0
        n = 0
        for i in range(len(s) - 2):
            num = self.tri.get(s[i:i + 3], 0) + self.k
            den = self.bi.get(s[i:i + 2], 0) + self.k * v
            total += math.log(num / den)
            n += 1
        return total / max(n, 1)


def featurise(
    tokens: list[str],
    corrector: Corrector,
    lm: CharLM,
) -> np.ndarray:
    rows = []
    cache: dict[str, list[float]] = {}
    for tok in tokens:
        if tok in cache:
            rows.append(cache[tok])
            continue
        t = tok.lower()
        cands = corrector.candidates(tok)
        _, margin = corrector.correct(tok)
        row = [
            1.0 if corrector.in_lexicon(tok) else 0.0,
            math.log(max(corrector.counts.get(t, 0), 1)),
            lm.logprob(tok),
            float(len(tok)),
            sum(not c.isalpha() for c in tok) / max(len(tok), 1),
            1.0 if any(c.isdigit() for c in tok) else 0.0,
            float(min(len(cands), 50)),
            float(np.clip(margin, -50, 50)),
        ]
        cache[tok] = row
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def build_examples(
    alignments: list[Alignment],
    corrector: Corrector,
    lm: CharLM,
    limit: int | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[str, str]]]:
    pairs: list[tuple[str, str]] = []
    for a in alignments:
        pairs.extend(token_pairs(a))
        if limit is not None and len(pairs) >= limit:
            break
    if limit is not None:
        pairs = pairs[:limit]
    ocr_tokens = [o for _, o in pairs]
    y = np.asarray([1 if g != o else 0 for g, o in pairs], dtype=np.int64)
    X = featurise(ocr_tokens, corrector, lm)
    return X, y, pairs


def flag_report(y: np.ndarray, score: np.ndarray, rate: float) -> dict:
    """Precision and recall when the top `rate` fraction is flagged."""
    n = len(y)
    k = max(int(round(rate * n)), 1)
    order = np.argsort(-score)
    flagged = np.zeros(n, dtype=bool)
    flagged[order[:k]] = True
    tp = int((flagged & (y == 1)).sum())
    return {
        "flag_rate": k / n,
        "precision": tp / k,
        "recall": tp / max(int((y == 1).sum()), 1),
    }

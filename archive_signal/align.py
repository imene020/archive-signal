"""Character-level alignment, normalisation and error rates.

The ICDAR 2019 files give the OCR string and the gold string already aligned,
padded with '@' so the two have equal length.  Everything downstream is derived
from that alignment, so nothing here needs an edit-distance search.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

GAP = "@"

# Characters that differ only by presentation in digitised European text.
_FOLD = {
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"',
    "\u00a0": " ", "\u2007": " ", "\u202f": " ",
    "\u017f": "s",  # long s, pervasive in pre-19th-century print
}

_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    """NFC, fold presentation variants, collapse whitespace."""
    text = unicodedata.normalize("NFC", text)
    text = "".join(_FOLD.get(ch, ch) for ch in text)
    return _WS.sub(" ", text).strip()


@dataclass
class Alignment:
    """One document's aligned OCR/gold pair, with gaps kept."""

    ocr: str
    gold: str
    lang: str
    split: str
    source: str

    def __post_init__(self) -> None:
        if len(self.ocr) != len(self.gold):
            raise ValueError("aligned strings must have equal length")

    @property
    def gold_text(self) -> str:
        return normalise(self.gold.replace(GAP, ""))

    @property
    def ocr_text(self) -> str:
        return normalise(self.ocr.replace(GAP, ""))

    def ops(self) -> Counter:
        """Count edit operations implied by the alignment.

        Returns a Counter over ('sub', a, b), ('del', a, ''), ('ins', '', b),
        where a is the gold character and b the OCR character.
        """
        c: Counter = Counter()
        for g, o in zip(self.gold, self.ocr):
            if g == o:
                continue
            if g == GAP:
                c[("ins", "", o)] += 1      # OCR invented a character
            elif o == GAP:
                c[("del", g, "")] += 1      # OCR dropped a character
            else:
                c[("sub", g, o)] += 1
        return c

    def cer(self) -> tuple[int, int]:
        """(errors, gold length) from the alignment, ignoring gold gaps."""
        errors = 0
        length = 0
        for g, o in zip(self.gold, self.ocr):
            if g != GAP:
                length += 1
            if g != o:
                errors += 1
        return errors, length


def token_pairs(a: Alignment) -> list[tuple[str, str]]:
    """Align tokens by walking the character alignment.

    A token boundary is a position where the gold character is a space.  Each
    gold token is paired with whatever the OCR produced over the same span, so
    the pair may be ('merchandise', 'merchandif e') or ('x', '').
    """
    pairs: list[tuple[str, str]] = []
    gbuf: list[str] = []
    obuf: list[str] = []
    for g, o in zip(a.gold, a.ocr):
        if g == " ":
            if gbuf:
                pairs.append(("".join(gbuf), "".join(obuf)))
            gbuf, obuf = [], []
            continue
        if g != GAP:
            gbuf.append(g)
        if o != GAP:
            obuf.append(o)
    if gbuf:
        pairs.append(("".join(gbuf), "".join(obuf)))
    return [
        (normalise(g), normalise(o))
        for g, o in pairs
        if normalise(g)
    ]


def wer_from_pairs(pairs: list[tuple[str, str]]) -> tuple[int, int]:
    wrong = sum(1 for g, o in pairs if g != o)
    return wrong, len(pairs)


def corpus_rates(alignments: list[Alignment]) -> dict:
    """Aggregate CER and WER over a list of alignments."""
    ce = cl = we = wl = 0
    for a in alignments:
        e, n = a.cer()
        ce += e
        cl += n
        w, m = wer_from_pairs(token_pairs(a))
        we += w
        wl += m
    return {
        "cer": ce / max(cl, 1),
        "wer": we / max(wl, 1),
        "chars": cl,
        "tokens": wl,
        "docs": len(alignments),
    }

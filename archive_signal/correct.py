"""A noisy-channel corrector for OCR'd historical text.

Nothing here is trained on the evaluation split.  The lexicon, the unigram
prior and the character confusion model all come from the training split of the
same language.

The channel is a character confusion model estimated from the training
alignments: P(ocr char | gold char), plus deletion and insertion rates.  The
prior is a unigram distribution over gold tokens.  Candidates come from a
deletion-neighbourhood index of the lexicon, which finds every lexicon entry
within edit distance 2 without scanning the lexicon.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .align import Alignment, token_pairs

MAX_DIST = 2
MAX_INDEX_LEN = 18
_FLOOR = 1e-6


def _deletes(word: str, dist: int) -> set[str]:
    """Every string obtainable by deleting up to `dist` characters."""
    out = {word}
    frontier = {word}
    for _ in range(dist):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1:])
        out |= nxt
        frontier = nxt
    return out


def levenshtein(a: str, b: str, cap: int) -> int:
    """Edit distance, giving up once it exceeds `cap`."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        best = cur[0]
        for j, cb in enumerate(b, 1):
            cur[j] = min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (ca != cb),
            )
            best = min(best, cur[j])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


class ChannelModel:
    """P(observed char | intended char), with deletion and insertion rates."""

    def __init__(self) -> None:
        self.sub: dict[str, Counter] = defaultdict(Counter)
        self.gold_count: Counter = Counter()
        self.deletions: Counter = Counter()
        self.insertions = 0
        self.total_gold = 0

    def fit(self, alignments: list[Alignment]) -> "ChannelModel":
        for a in alignments:
            for g, o in zip(a.gold, a.ocr):
                if g == "@":
                    self.insertions += 1
                    continue
                self.gold_count[g] += 1
                self.total_gold += 1
                if o == "@":
                    self.deletions[g] += 1
                else:
                    self.sub[g][o] += 1
        return self

    def logp_char(self, gold_ch: str, ocr_ch: str) -> float:
        n = self.gold_count.get(gold_ch, 0)
        if n == 0:
            return math.log(_FLOOR)
        k = self.sub[gold_ch].get(ocr_ch, 0)
        return math.log(max(k / n, _FLOOR))

    def logp_delete(self, gold_ch: str) -> float:
        n = self.gold_count.get(gold_ch, 0)
        if n == 0:
            return math.log(_FLOOR)
        return math.log(max(self.deletions.get(gold_ch, 0) / n, _FLOOR))

    @property
    def logp_insert(self) -> float:
        return math.log(max(self.insertions / max(self.total_gold, 1), _FLOOR))

    def logp_token(self, gold: str, ocr: str) -> float:
        """Channel score for a candidate, via a small DP over the two strings."""
        n, m = len(gold), len(ocr)
        neg = -1e9
        prev = [0.0] + [neg] * m
        for j in range(1, m + 1):
            prev[j] = prev[j - 1] + self.logp_insert
        for i in range(1, n + 1):
            cur = [prev[0] + self.logp_delete(gold[i - 1])] + [neg] * m
            for j in range(1, m + 1):
                cur[j] = max(
                    prev[j - 1] + self.logp_char(gold[i - 1], ocr[j - 1]),
                    prev[j] + self.logp_delete(gold[i - 1]),
                    cur[j - 1] + self.logp_insert,
                )
            prev = cur
        return prev[m]


class Corrector:
    """Lexicon + prior + channel, with an explicit abstention margin."""

    def __init__(self, margin: float = 0.0) -> None:
        self.margin = margin
        self.counts: Counter = Counter()
        self.total = 0
        self.index: dict[str, set[str]] = defaultdict(set)
        self.channel = ChannelModel()
        self.log_oov = math.log(_FLOOR)

    def fit(self, alignments: list[Alignment], min_count: int = 1) -> "Corrector":
        for a in alignments:
            for gold, _ in token_pairs(a):
                self.counts[gold.lower()] += 1
        if min_count > 1:
            self.counts = Counter(
                {w: c for w, c in self.counts.items() if c >= min_count}
            )
        self.total = sum(self.counts.values())
        # Good-Turing style estimate of the mass that belongs to word types the
        # training split never showed.  Historical archives are full of them --
        # place names, archaic spellings, personal names -- and a corrector that
        # assumes every unknown token is an error destroys them.
        hapax = sum(1 for w, n in self.counts.items() if n == 1)
        self.log_oov = math.log(max(hapax / max(self.total, 1), _FLOOR))
        # The deletion neighbourhood grows with the square of word length, so a
        # few very long types would dominate the index.  They stay in the
        # lexicon and the prior; they just do not generate candidates.
        for w in self.counts:
            if len(w) > MAX_INDEX_LEN:
                continue
            for d in _deletes(w, MAX_DIST):
                self.index[d].add(w)
        self.channel.fit(alignments)
        return self

    def in_lexicon(self, token: str) -> bool:
        return token.lower() in self.counts

    def logprior(self, word: str) -> float:
        return math.log(max(self.counts.get(word, 0), 1) / max(self.total, 1))

    def candidates(self, token: str) -> set[str]:
        t = token.lower()
        # A token far longer than anything in the lexicon cannot be within two
        # edits of a real word.  Badly segmented OCR produces plenty of these.
        if len(t) > MAX_INDEX_LEN + MAX_DIST:
            return set()
        out: set[str] = set()
        for d in _deletes(t, MAX_DIST):
            out |= self.index.get(d, set())
        return {w for w in out if levenshtein(w, t, MAX_DIST) <= MAX_DIST}

    def correct(
        self, token: str, gated: bool = False, identity: bool = True,
    ) -> tuple[str, float]:
        """Return (proposal, margin).

        The margin is the score gap between the best and second-best candidate,
        in log units.  A caller can refuse to apply a correction whose margin is
        small, which is how this pipeline abstains instead of guessing.

        With `gated`, a token already in the lexicon is left alone.  Correcting
        in-lexicon tokens costs more than it gains: most of them are right, and
        the ones that are wrong are real words the OCR produced by accident,
        which no lexicon can catch.
        """
        t = token.lower()
        if gated and self.in_lexicon(token):
            return token, 1e9
        cands = self.candidates(token)
        if not cands:
            return token, 0.0
        scored = sorted(
            ((self.logprior(w) + self.channel.logp_token(w, t), w) for w in cands),
            reverse=True,
        )
        best_score, best = scored[0]
        # The token as it stands is itself a hypothesis: an unseen word that the
        # OCR read correctly.  A correction has to beat that, not merely beat
        # the other corrections.
        id_score = (
            self.log_oov + self.channel.logp_token(t, t) if identity else -1e18
        )
        runner_up = max(id_score, scored[1][0] if len(scored) > 1 else -1e18)
        margin = best_score - runner_up
        if margin < self.margin:
            return token, margin
        if token.isupper():
            best = best.upper()
        elif token[:1].isupper():
            best = best.capitalize()
        return best, margin

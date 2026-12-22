"""Does the quality of an archive support a precursor-signal study at all?

A research programme that looks for recurring signals before strategic crises
reads the archive through OCR.  If the OCR error rate eats the signal, a null
result says nothing about history and everything about the scanner.  This module
measures where that floor sits.

The crisis timeline here is **planted, not historical**: a marker-term signal of
known size is injected into real archive text at a known onset.  The text itself
and its OCR errors are real, which is the point -- the degradation is measured,
not simulated.  Nothing in this module should be read as a finding about any
actual historical event.
"""
from __future__ import annotations

import numpy as np

RNG_STREAM = 20261222


def term_series(
    docs: list[str],
    markers: set[str],
    n_bins: int,
) -> np.ndarray:
    """Marker-term rate per time bin, given documents in chronological order."""
    bins = np.array_split(np.arange(len(docs)), n_bins)
    rates = np.zeros(n_bins)
    for b, idx in enumerate(bins):
        hit = tot = 0
        for i in idx:
            toks = docs[i].lower().split()
            tot += len(toks)
            hit += sum(1 for t in toks if t.strip(".,;:!?()[]\"'") in markers)
        rates[b] = hit / max(tot, 1)
    return rates


def inject(
    docs: list[str],
    markers: list[str],
    onset: int,
    lead: int,
    strength: float,
    rng: np.random.Generator,
    n_bins: int,
    corrupt: float = 0.0,
    confusions: dict[str, list[tuple[str, float]]] | None = None,
) -> list[str]:
    """Add marker terms at a rising rate over `lead` bins before `onset`.

    `strength` is the number of marker tokens added per 1000 tokens at the bin
    immediately before the onset; the rate ramps linearly from zero.

    A planted marker must suffer the same fate as the rest of the text, or the
    experiment would credit the OCR stream with a signal it could never carry.
    `corrupt` is the probability that a marker is damaged on its way in, and
    `confusions` supplies the per-character substitution distribution measured
    from the real alignments.
    """
    out = list(docs)
    n = len(docs)
    per_bin = max(n // max(n_bins, 1), 1)
    for b in range(max(onset - lead, 0), onset):
        frac = (b - (onset - lead) + 1) / lead
        for i in range(b * per_bin, min((b + 1) * per_bin, n)):
            toks = out[i].split()
            k = int(round(strength * frac * len(toks) / 1000))
            if k <= 0:
                continue
            picks = rng.choice(len(markers), size=k)
            chosen = [markers[p] for p in picks]
            if corrupt > 0.0:
                chosen = [
                    _damage(w, rng, confusions) if rng.random() < corrupt else w
                    for w in chosen
                ]
            extra = " ".join(chosen)
            out[i] = out[i] + " " + extra
    return out


def _damage(
    word: str,
    rng: np.random.Generator,
    confusions: dict[str, list[tuple[str, float]]] | None,
) -> str:
    """Apply one character-level OCR error, drawn from the measured channel."""
    if not word:
        return word
    i = int(rng.integers(len(word)))
    ch = word[i]
    table = (confusions or {}).get(ch)
    if not table:
        return word[:i] + word[i + 1:]          # a dropped character
    chars, probs = zip(*table)
    probs = np.asarray(probs, dtype=float)
    total = probs.sum()
    if total <= 0:
        return word[:i] + word[i + 1:]
    pick = chars[int(rng.choice(len(chars), p=probs / total))]
    return word[:i] + pick + word[i + 1:]


def confusion_table(channel) -> dict[str, list[tuple[str, float]]]:
    """Per-character substitution distribution, excluding identity."""
    out: dict[str, list[tuple[str, float]]] = {}
    for gold_ch, counter in channel.sub.items():
        rows = [(o, float(n)) for o, n in counter.items() if o != gold_ch]
        if rows:
            out[gold_ch] = rows
    return out


def cusum_stat(rates: np.ndarray, baseline_bins: int) -> float:
    """Peak one-sided CUSUM after the baseline period, in baseline sigmas."""
    base = rates[:baseline_bins]
    mu = base.mean()
    sd = base.std(ddof=1)
    if sd <= 0:
        sd = 1e-12
    z = (rates[baseline_bins:] - mu) / sd
    s = 0.0
    peak = 0.0
    for v in z:
        s = max(0.0, s + v - 0.5)
        peak = max(peak, s)
    return peak


def detection_power(
    docs_gold: list[str],
    docs_ocr: list[str],
    docs_corrected: list[str],
    markers: list[str],
    strengths: list[float],
    n_bins: int = 40,
    onset: int = 30,
    lead: int = 8,
    baseline_bins: int = 20,
    n_trials: int = 20,
    alpha: float = 0.05,
    corrupt: dict[str, float] | None = None,
    confusions: dict[str, list[tuple[str, float]]] | None = None,
) -> dict:
    """Detection rate for each text quality and each signal strength.

    The threshold for each quality is the (1 - alpha) quantile of the CUSUM
    statistic under a permutation null built from signal-free text, so the
    comparison between qualities is at matched false-alarm rate.
    """
    marker_set = set(m.lower() for m in markers)
    variants = {
        "gold": docs_gold,
        "ocr": docs_ocr,
        "corrected": docs_corrected,
    }

    # Null distribution: shuffle document order, no injected signal.
    thresholds = {}
    nulls = {}
    for name, docs in variants.items():
        rng = np.random.default_rng(RNG_STREAM)
        stats = []
        for _ in range(max(n_trials * 5, 100)):
            order = rng.permutation(len(docs))
            shuffled = [docs[i] for i in order]
            r = term_series(shuffled, marker_set, n_bins)
            stats.append(cusum_stat(r, baseline_bins))
        nulls[name] = float(np.mean(stats))
        thresholds[name] = float(np.quantile(stats, 1 - alpha))

    results: dict[str, dict[float, float]] = {k: {} for k in variants}
    for name, docs in variants.items():
        for s in strengths:
            hits = 0
            for t in range(n_trials):
                rng = np.random.default_rng(RNG_STREAM + 1000 * t + int(s * 10))
                injected = inject(
                    docs, markers, onset, lead, s, rng, n_bins,
                    corrupt=(corrupt or {}).get(name, 0.0),
                    confusions=confusions,
                )
                r = term_series(injected, marker_set, n_bins)
                if cusum_stat(r, baseline_bins) > thresholds[name]:
                    hits += 1
            results[name][s] = hits / n_trials
    return {
        "power": results,
        "thresholds": thresholds,
        "null_mean": nulls,
        "settings": {
            "n_bins": n_bins,
            "onset": onset,
            "lead": lead,
            "baseline_bins": baseline_bins,
            "n_trials": n_trials,
            "alpha": alpha,
            "note": "crisis onset and marker signal are planted, not historical",
            "marker_corruption": corrupt or {},
        },
    }


def floor(power: dict[float, float], target: float = 0.8) -> float | None:
    """Smallest tested strength whose detection rate reaches `target`."""
    for s in sorted(power):
        if power[s] >= target:
            return s
    return None

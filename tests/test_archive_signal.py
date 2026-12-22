import numpy as np
import pytest

from archive_signal.align import (
    Alignment, normalise, token_pairs, wer_from_pairs, corpus_rates,
)
from archive_signal.correct import ChannelModel, Corrector, levenshtein
from archive_signal.detect import CharLM, flag_report
from archive_signal.downstream import (
    confusion_table, cusum_stat, inject, term_series, floor,
)


def mk(ocr, gold, lang="FR", split="train"):
    return Alignment(ocr=ocr, gold=gold, lang=lang, split=split, source="t")


# ----------------------------------------------------------------- alignment
def test_unequal_lengths_rejected():
    with pytest.raises(ValueError):
        mk("abc", "abcd")


def test_normalise_folds_long_s_and_quotes():
    assert normalise("\u017fuppliant") == "suppliant"
    assert normalise("l\u2019an") == "l'an"
    assert normalise("a   b") == "a b"


def test_cer_counts_gaps_correctly():
    # gold 'abc', OCR dropped 'b' and added one character at the end.
    a = mk("a@c d", "abc @")
    errors, length = a.cer()
    assert length == 4           # a, b, c, space -- the '@' in gold is not gold
    assert errors == 2           # the deletion and the insertion


def test_ops_classifies_three_kinds():
    a = mk("a@cX", "abc@")
    ops = a.ops()
    assert ops[("del", "b", "")] == 1
    assert ops[("ins", "", "X")] == 1


def test_token_pairs_align_on_gold_spaces():
    a = mk("hcllo world", "hello world")
    pairs = token_pairs(a)
    assert pairs == [("hello", "hcllo"), ("world", "world")]
    assert wer_from_pairs(pairs) == (1, 2)


def test_corpus_rates_aggregate():
    r = corpus_rates([mk("hcllo", "hello"), mk("world", "world")])
    assert r["docs"] == 2
    assert r["tokens"] == 2
    assert r["wer"] == 0.5
    assert 0 < r["cer"] < 0.5


# ---------------------------------------------------------------- correction
def test_levenshtein_cap():
    assert levenshtein("kitten", "sitting", 3) == 3
    assert levenshtein("abc", "xyzuvw", 2) == 3      # gave up past the cap


def test_channel_learns_a_confusion():
    # gold 'm' read as 'rn': one substitution m->r plus an inserted 'n'.
    ch = ChannelModel().fit([mk("rn", "m@"), mk("mm", "mm")])
    assert ch.total_gold == 3
    assert ch.insertions == 1
    assert ch.logp_char("m", "m") > ch.logp_char("m", "z")


def test_corrector_leaves_known_words_alone_when_gated():
    train = [mk("suppliant", "suppliant") for _ in range(5)]
    c = Corrector().fit(train, min_count=1)
    assert c.in_lexicon("suppliant")
    out, margin = c.correct("suppliant", gated=True)
    assert out == "suppliant"
    assert margin == 1e9


def test_identity_hypothesis_protects_unknown_words():
    """An unknown token the channel explains perfectly is left alone."""
    words = ["maison"] * 40 + ["raisin", "saison", "liaison", "oraison"]
    train = [mk(w, w) for w in words]
    c = Corrector().fit(train, min_count=1)
    assert not c.in_lexicon("raison")
    without_id, _ = c.correct("raison", gated=True, identity=False)
    with_id, _ = c.correct("raison", gated=True, identity=True)
    # Without the identity test the corrector must pick some lexicon word;
    # with it, an unknown token read cleanly survives.
    assert without_id.lower() in {"maison", "raisin", "saison", "oraison"}
    assert with_id.lower() == "raison"


def test_candidates_skip_absurdly_long_tokens():
    c = Corrector().fit([mk("abc", "abc")], min_count=1)
    assert c.candidates("x" * 60) == set()


def test_case_is_restored():
    train = [mk("paris", "paris") for _ in range(10)]
    c = Corrector().fit(train, min_count=1)
    out, _ = c.correct("Paris", gated=False, identity=False)
    assert out[0].isupper()


# ----------------------------------------------------------------- detection
def test_charlm_prefers_seen_shapes():
    lm = CharLM().fit(["bonjour monsieur le prevost"] * 10)
    assert lm.logprob("monsieur") > lm.logprob("qzxwv")


def test_flag_report_perfect_ranking():
    y = np.array([1, 1, 0, 0])
    score = np.array([0.9, 0.8, 0.2, 0.1])
    rep = flag_report(y, score, 0.5)
    assert rep["precision"] == 1.0
    assert rep["recall"] == 1.0


# ---------------------------------------------------------------- downstream
def test_term_series_counts_rate_per_bin():
    docs = ["alpha beta"] * 4 + ["gamma delta"] * 4
    r = term_series(docs, {"alpha"}, 2)
    assert r[0] == pytest.approx(0.5)
    assert r[1] == pytest.approx(0.0)


def test_inject_raises_the_rate_before_onset():
    docs = ["mot " * 50 for _ in range(40)]
    rng = np.random.default_rng(0)
    out = inject(docs, ["crise"], onset=30, lead=8, strength=64,
                 rng=rng, n_bins=40)
    before = term_series(out[:22 * 1], {"crise"}, 1)[0]
    during = term_series(out[22:30], {"crise"}, 1)[0]
    assert during > before


def test_injected_markers_can_be_damaged():
    docs = ["mot " * 50 for _ in range(40)]
    rng = np.random.default_rng(1)
    table = {"c": [("e", 1.0)]}
    out = inject(docs, ["crise"], onset=30, lead=8, strength=96, rng=rng,
                 n_bins=40, corrupt=1.0, confusions=table)
    text = " ".join(out[22:30])
    assert "crise" not in text.split() or "erise" in text.split()


def test_confusion_table_drops_identity():
    ch = ChannelModel().fit([mk("rn", "m@")])
    table = confusion_table(ch)
    for gold_ch, rows in table.items():
        assert all(o != gold_ch for o, _ in rows)


def test_cusum_is_zero_on_flat_series():
    flat = np.full(20, 0.5)
    assert cusum_stat(flat, baseline_bins=10) == pytest.approx(0.0, abs=1e-9)


def test_cusum_rises_on_a_step():
    series = np.r_[np.full(10, 0.5), np.full(10, 0.9)]
    series[:10] += np.random.default_rng(0).normal(0, 0.01, 10)
    assert cusum_stat(series, baseline_bins=10) > 5.0


def test_floor_picks_smallest_passing_strength():
    assert floor({1.0: 0.1, 2.0: 0.9, 4.0: 1.0}, 0.8) == 2.0
    assert floor({1.0: 0.1, 2.0: 0.2}, 0.8) is None

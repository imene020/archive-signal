"""Figures from results/*.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
LANGS = ["FR", "CZ", "SL", "EN", "BG", "DE", "PL", "NL", "ES"]
INK = "#1b1b1b"
ACCENT = "#1f6f8b"
WARN = "#b5543a"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    ax.yaxis.label.set_color(INK)
    ax.xaxis.label.set_color(INK)
    ax.title.set_color(INK)


def fig_rates():
    d = json.load(open(RES / "rates.json"))
    langs = [l for l in LANGS if f"{l}_eval" in d]
    cer = [d[f"{l}_eval"]["cer"] for l in langs]
    wer = [d[f"{l}_eval"]["wer"] for l in langs]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    x = range(len(langs))
    ax.bar([i - 0.2 for i in x], cer, 0.4, label="character error rate",
           color=ACCENT)
    ax.bar([i + 0.2 for i in x], wer, 0.4, label="word error rate", color=WARN)
    ax.set_xticks(list(x))
    ax.set_xticklabels(langs)
    ax.set_ylabel("error rate")
    ax.set_title("OCR quality of the ICDAR 2019 archive collections "
                 "(evaluation split)")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "error_rates.png")
    plt.close(fig)


def fig_detector():
    cross = json.load(open(RES / "cross.json"))
    langs = [l for l in LANGS if l in cross]
    own = [cross[l]["auroc_own_language"] for l in langs]
    tr = [cross[l].get("auroc_french_detector") for l in langs]
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=150)
    x = list(range(len(langs)))
    ax.plot(x, own, "o-", color=ACCENT, label="detector trained on that language")
    xs = [i for i, v in zip(x, tr) if v is not None]
    ys = [v for v in tr if v is not None]
    ax.plot(xs, ys, "s--", color=WARN,
            label="French detector applied unchanged")
    ax.set_xticks(x)
    ax.set_xticklabels(langs)
    ax.set_ylim(0.5, 1.0)
    ax.axhline(0.5, color=INK, lw=0.8, ls=":")
    ax.set_ylabel("AUROC")
    ax.set_title("Spotting which tokens the OCR got wrong, without the gold text")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "detector.png")
    plt.close(fig)


def fig_correction():
    d = json.load(open(RES / "correct.json"))["correction"]
    labels = list(d)
    before = d[labels[0]]["wer_before"]
    after = [d[k]["wer_after"] for k in labels]
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=150)
    colours = [WARN if a > before else ACCENT for a in after]
    ax.barh(range(len(labels)), after, color=colours)
    ax.axvline(before, color=INK, lw=1.2, ls="--",
               label=f"no correction ({before:.3f})")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([k.replace(" + ", "\n+ ") for k in labels], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(before - 0.004, max(after) + 0.004)
    ax.set_xlabel("word error rate after correction (French)")
    ax.set_title("Dictionary correction mostly damages historical text")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "correction.png")
    plt.close(fig)


def fig_floor():
    path = RES / "floor_FR.json"
    if not path.exists():
        return
    d = json.load(open(path))
    fig, ax = plt.subplots(figsize=(6.8, 3.4), dpi=150)
    for name, colour in (("gold", INK), ("ocr", WARN), ("corrected", ACCENT)):
        p = d["power"][name]
        xs = sorted(float(k) for k in p)
        ys = [p[str(k) if str(k) in p else k] for k in xs]
        ax.plot(xs, ys, "o-", color=colour, label=name)
    ax.set_xscale("log", base=2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("planted signal strength (marker tokens per 1000)")
    ax.set_ylabel("detection rate at 5% false alarm")
    ax.set_title("Can the archive carry a precursor signal? (French, planted onset)")
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    fig.tight_layout()
    fig.savefig(RES / "floor.png")
    plt.close(fig)


if __name__ == "__main__":
    for fn in (fig_rates, fig_detector, fig_correction, fig_floor):
        try:
            fn()
            print(f"  {fn.__name__}")
        except FileNotFoundError as exc:
            print(f"  skipped {fn.__name__}: {exc}")

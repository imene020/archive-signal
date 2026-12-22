# archive-signal

**Dense historical archives are read through OCR. This measures what that costs, what you can fix, and what you should only flag — on 14,309 real documents in nine European languages.**

Turning intelligence reports, doctrine reviews and press runs into a research database means reading them through OCR first. The error rate is not a footnote: it decides which questions the archive can still answer. This project measures three things on real digitised archives with exact ground truth.

1. **How bad is it, and in what way** — error rates and an error taxonomy per language.
2. **Can it be corrected** — a noisy-channel corrector built from the archive itself, and what happens when it is applied naively.
3. **Can the corpus still carry a signal** — whether a precursor-signal study survives the noise, measured with a planted onset of known size.

## Data

The [ICDAR 2019 Competition on Post-OCR Text Correction](https://sites.google.com/view/icdar2019-postocrtextcorrection/) corpus, via the Hugging Face mirror `FrancophonIA/ICDAR_2019_Competition_Post-OCR_Text_Correction`. Each file carries the OCR output and the archivists' gold standard **already aligned character by character**, so every error rate here is exact rather than estimated through an edit-distance search.

| | French | German | English | Spanish | Dutch | Polish | Czech | Bulgarian | Slovenian |
|---|---|---|---|---|---|---|---|---|---|
| documents | 2,849 | 10,080 | 196 | 197 | 198 | 199 | 195 | 198 | 197 |
| eval CER | **0.089** | 0.260 | 0.212 | **0.449** | 0.320 | 0.269 | 0.090 | 0.215 | 0.198 |
| eval WER | 0.182 | **0.703** | 0.299 | 0.502 | 0.442 | 0.538 | 0.254 | 0.357 | 0.287 |

14,309 documents in all, 15th- to 19th-century chancellery records, periodicals and monographs. The French material is the worst case for a lexicon: medieval and early-modern spelling, where `ycellui`, `ceulx` and `oncques` are correct and no modern dictionary contains them.

![error rates](results/error_rates.png)

**What the errors actually are** (French, from the alignment): 38% are characters the OCR invented, 33% are characters it dropped, 29% are substitutions. The single most common error is a lost comma (8.3% of all errors), followed by a spurious space (7.1%) and a lost space (5.1%). **Nearly a fifth of all errors are word-boundary damage**, which is why token-level accuracy collapses faster than character-level accuracy.

## 1. Correction: the naive pipeline makes it worse

The corrector is a standard noisy channel built only from the training split: a lexicon and unigram prior over gold tokens, a character confusion model P(ocr char | gold char) estimated from the training alignments, and candidate generation through a deletion-neighbourhood index (every lexicon entry within edit distance 2, without scanning the lexicon).

| policy | fixed | broke | WER |
|---|---|---|---|
| no correction | — | — | 0.1943 |
| nearest lexicon word | 710 | 1,321 | 0.2095 (**7.8% worse**) |
| only touch out-of-lexicon tokens | 710 | 1,321 | 0.2095 (**7.8% worse**) |
| + identity hypothesis | 152 | 110 | **0.1932** (0.6% better) |
| + detector gate | 75 | 79 | 0.1944 (no gain) |

![correction](results/correction.png)

**Out-of-lexicon is not the same as wrong.** Restricting correction to unknown tokens changes nothing, because in a historical archive the unknown tokens are mostly place names, personal names and archaic spellings that the OCR read perfectly. The naive corrector destroys exactly the material a historian came for.

What fixes it is treating the token itself as a hypothesis the correction has to beat: an unseen word carrying the out-of-vocabulary prior mass (estimated Good-Turing style from the hapax rate) and read cleanly through the channel. That turns a 7.8% regression into a 0.6% gain — honest, and very small.

**The conclusion is not that this corrector is bad. It is that lexicon correction is the wrong instrument for this material**, and that a programme buying a post-OCR pipeline should ask for the broke/fixed ratio, not the headline fix count.

## 2. Knowing which tokens not to trust

What does work is marking the unreliable text instead of rewriting it. A logistic model scores every token for the probability the OCR got it wrong, using only what is available without the gold standard: lexicon membership and frequency, a character trigram model over gold training text, token shape, the size of the candidate set and the corrector's own decision margin.

**AUROC 0.850** on 40,000 held-out French tokens at a 20% error rate.

| tokens flagged | precision | recall |
|---|---|---|
| 10% | 0.752 | 0.371 |
| 20% | 0.624 | 0.616 |
| 30% | 0.494 | 0.732 |

Flagging a fifth of the text catches **62% of every error in it**. That is the usable product: a research database where each field carries a trust score, so a historian knows which readings to check against the scan and an aggregate query can exclude or down-weight the doubtful ones.

## 3. Does it transfer across languages?

Each language gets its own detector, and then the **French detector is applied unchanged** to the other eight — different alphabet in the Bulgarian case, different morphology in the Slavic ones.

| | FR | CZ | SL | EN | BG | DE | PL | NL | ES |
|---|---|---|---|---|---|---|---|---|---|
| own language | 0.819 | 0.896 | 0.807 | 0.849 | 0.857 | 0.905 | 0.881 | 0.908 | 0.849 |
| French detector | — | 0.849 | **0.815** | 0.832 | 0.828 | 0.871 | 0.855 | 0.899 | 0.835 |

![detector](results/detector.png)

The French detector loses on average 0.025 AUROC against a detector trained on the target language, and on Slovenian it is slightly *better* than the local one. The features generalise because they describe the shape of OCR failure, not the shape of French. For a comparative programme this matters: a trust layer built on one national archive can be carried to the others without re-annotation.

## 4. Can the archive still carry a precursor signal?

A programme looking for recurring signals before strategic crises reads the archive through this same pipeline. If OCR noise eats the signal, a null result says nothing about history and everything about the scanner.

**The crisis here is planted, not historical.** A marker-term signal of known size is injected into the real archive text, ramping over eight bins before a known onset. The text and its OCR errors are real; the event is not. A planted marker is damaged on its way into the OCR and corrected streams at that stream's measured word error rate, using the real character confusions — otherwise the experiment would credit the OCR with a signal it could never carry. Detection is a one-sided CUSUM against a permutation null, thresholded at a 5% false-alarm rate separately for each stream.

![floor](results/floor.png)

| strength (markers per 1000 tokens) | 8 | 16 | 24 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|
| gold text | 0.00 | 0.00 | 0.00 | **1.00** | 1.00 | 1.00 |
| raw OCR | 0.00 | 0.00 | 0.00 | 0.95 | 1.00 | 1.00 |
| corrected | 0.00 | 0.00 | 0.00 | 0.95 | 1.00 | 1.00 |

At French OCR quality (CER 0.089) **the detection floor is unchanged by the OCR noise** — 32 markers per 1000 tokens either way, with a 5-point power loss at the boundary. The binding constraint is the archive's own heterogeneity: the bin-to-bin variation in marker rate has a standard deviation almost as large as its mean, which swamps a 9% character error rate.

Run on German (10,080 documents, CER 0.260) the floor drops below the smallest strength tested, because four times the corpus buys more statistical power than clean text does.

**The practical finding: for this kind of study, more archive beats cleaner archive.** Money spent re-scanning is worth less than money spent widening the corpus — up to some error rate this experiment does not yet bracket.

## Limitations

- The crisis onset and the marker vocabulary are planted. This measures detectability, not history, and nothing here is a claim about any real event.
- The floor is bracketed at FR and DE only, and the German grid saturates; the error rate at which OCR noise starts to bind is not yet located.
- The corrector is lexicon-and-channel only. A neural sequence model (ByT5, a character transformer) is the obvious next comparison and is the approach that won the ICDAR competition's harder tracks.
- Detection and correction are token-level. The largest single error class is word-boundary damage, which a token-level pipeline cannot repair by construction.
- No layout: the competition data is already linearised, so multi-column and table structure, a real problem in press archives, is out of scope here.

## Run

```bash
pip install -e .
python extract.py            # downloads the corpus (~630 MB), writes results/corpus.json.gz
pytest -q                    # 21 tests
python run_all.py rates
python run_all.py correct
python run_all.py cross FR   # one language at a time; the index is memory-hungry
python run_all.py floor FR
python figures.py
```

Data licence: the ICDAR 2019 competition corpus is distributed for research use by its organisers; the Gallica press material referenced in `extract.py` is CC0 from the Bibliothèque nationale de France via `PleIAs/Post-OCR-Correction`.

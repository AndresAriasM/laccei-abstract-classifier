# LACCEI Abstract Classifier

**Problem, not tool: classifying engineering-conference abstracts with keyword rules, transformers and LLMs.**

A reproducible pipeline that reads published conference PDFs, extracts the English abstract safely (removing hidden
text and flagging prompt-injection attempts), detects its language, and assigns one of five research areas. It was
built for the program chairs of the [LACCEI](https://laccei.org) multi-conference, who route thousands of
submissions per year to tracks and reviewers by hand, and as the final project of CAP 6640 *Natural Language
Processing* (Florida Atlantic University, Fall 2026).

## Results

60 abstracts from the LACCEI 2026 proceedings, gold labels written by the author.

| Method | Type | Accuracy (±95% CI) | Macro-F1 | Flexible acc.* |
|---|---|---|---|---|
| Keyword rules | bag of words | 53.3% (±12.6) | 0.544 | 71.7% |
| DeBERTa-v3 zero-shot (NLI) | transformer encoder, no training | 76.7% (±10.7) | 0.766 | 90.0% |
| SciBERT fine-tuned | transformer encoder + head, 1,107 weakly labeled abstracts | 81.7% (±9.8) | 0.824 | 93.3% |
| Gemini 3.8 Flash, zero-shot | prompted LLM | **90.0% (±7.6)** | **0.900** | **98.3%** |
| Gemini 3.8 Flash, few-shot | prompted LLM + 5 examples | 88.3% (±8.1) | 0.882 | 96.7% |

\* prediction equals the gold label or the annotator's secondary label (30 of 60 papers are interdisciplinary).

Main findings:
- Every transformer beats keyword rules by 23-37 points; differences among transformers are within the noise of a
  60-item test.
- Few-shot examples did not improve on a clear zero-shot instruction.
- SciBERT was trained on *track* labels that disagree with the gold labels 27% of the time, yet it sided with the
  gold label in 11 of the 16 disagreements: scattered label noise averaged out.
- The official track disagrees with the paper's main contribution in 27% of the evaluation set.

Full tables: [`data/08_reporting/`](data/08_reporting) and the evidence workbook
[`deliverables/CAP6640_evidence_AriasAndres.xlsx`](deliverables/CAP6640_evidence_AriasAndres.xlsx), where every
metric is an Excel formula over the per-abstract predictions.

## Labels

| Label | LACCEI tracks it groups |
|---|---|
| EDU | engineering education: teaching, learning, curriculum, students, accreditation |
| COMP | computer science, AI, software, cybersecurity, IT, IoT, telecommunications |
| ENV | energy and water, environment, sustainability, natural hazards, humanitarian engineering |
| INDUS | civil, electrical, mechanical, materials, logistics, production, management, entrepreneurship |
| BIO | biomedical and health, biotechnology, agriculture and food |

**Labeling rule.** Label each abstract by the problem it solves, not by the tool it uses. If the object of study is
teaching, learning, curriculum or students, it is EDU even when the subject is technical; otherwise use the block
whose tracks match the main contribution, and use COMP only when the computing method itself is the contribution.
The full track-to-label map is in [`config/params.yaml`](config/params.yaml).

## Pipeline

```
PDF ─► 1 extract ─► 2 language ─► 3 classify ─► 4 evaluate ─► evidence workbook
```

| Stage | Command | What it does |
|---|---|---|
| 1 | `laccei-clf extract` | Title + English abstract from pages 1-2. Removes text a reader cannot see (white, < 4 pt, invisible render mode, off-page) by redaction on an in-memory copy; strips zero-width/bidi/tag Unicode; flags instruction-like phrases; masks emails. Writes QA reports. |
| 2 | `laccei-clf language` | Two independent detectors (XLM-RoBERTa transformer, lingua library); agreement and confidence decide. Lists papers without an English abstract. |
| 3 | `laccei-clf classify --method keywords\|zeroshot\|scibert`, `laccei-clf train-scibert` | Keyword rules, DeBERTa zero-shot NLI, SciBERT fine-tuning on the training pool (never on the evaluation set). |
| 3b | `laccei-clf llm-prompts`, `laccei-clf llm-ingest` | Writes hardened Gemini prompts (abstracts wrapped in `<abstract>` tags declared as data) and parses pasted responses with a strict validator. |
| 4 | `laccei-clf evaluate`, `laccei-clf evidence` | Accuracy, macro-F1, per-class P/R/F1, flexible accuracy, confusion matrices; Excel workbook with formulas. |

### Prompt-injection defenses

Submissions are third-party text that an LLM will read, so the pipeline treats them as data at three layers:
(1) the PDF extractor removes hidden text before extraction (on LACCEI 2026 it found hidden spans in 39 papers:
ORCID links, template leftovers and one complete abstract in white text, but no attack); (2) the sanitizer flags
override, role-play, label-steering and delimiter-escape patterns, with zero false positives on the 1,199 real abstracts;
(3) the LLM prompt wraps each abstract in tags, neutralizes tag-like text inside it, and a strict parser rejects
any output outside the label set. See `tests/unit/test_sanitize.py` and `tests/unit/test_pdf_extract.py`.

## Quick start

```bash
git clone https://github.com/AndresAriasM/laccei-abstract-classifier.git
cd laccei-abstract-classifier
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m pytest          # 62 tests, no data needed

# re-score the published predictions against the gold labels
.venv/bin/laccei-clf evaluate
```

To rerun the whole pipeline you need the proceedings PDFs: copy `.env.example` to `.env`, set `LACCEI_RAW_DIR`,
then run `extract → language → classify → train-scibert → evaluate → evidence`. SciBERT trains in about 3 minutes on
an Apple-silicon GPU (MPS); CPU works but is slower.

## Data

| Published here | Not published |
|---|---|
| 60 evaluation abstracts with gold labels ([`data/05_model_input/eval_set.csv`](data/05_model_input/eval_set.csv), [`data/03_primary/gold_labels.csv`](data/03_primary/gold_labels.csv)) | the full corpus of 1,199 abstracts |
| 5 few-shot examples | raw PDFs and conference-system exports |
| ids and tracks of the 1,107 training abstracts ([`train_ids.csv`](data/05_model_input/train_ids.csv)) | intermediate QA reports (hidden text may contain author identifiers) |
| exact LLM prompts and raw responses, predictions, metrics | fine-tuned model weights |

Only papers already **published** in the LACCEI 2026 proceedings were used. No author names, emails or
affiliations are stored. The gold labels are the author's; the AI-proposed labels shown next to them
(`gold_proposed.csv`) are kept for transparency, and the author changed 7 of 60.

## Repository layout

```
config/params.yaml       labels, labeling rule, track→label map, keywords, model ids, paths
src/laccei_classifier/   extract/ (pdf, sanitize, run) · language · classifiers/ (keywords, zeroshot,
                         scibert, llm) · sampling · labeling · evaluate · report · cli
tests/unit/              62 tests, including synthetic PDFs with hidden injection payloads
data/                    layered like the central LACCEI data repo (01_raw → 08_reporting)
deliverables/            evidence workbook (CAP 6640)
```

## Limitations

60 test items, one annotator, one Gemini run at default temperature, and gold labels written after seeing
AI-proposed labels (88% agreement), which may anchor the annotator. Abstracts without an English version (64 of
1,263 papers) are out of scope.

## Use of AI

Claude (Anthropic) helped write the pipeline code, proposed initial labels and drafted documentation. The author
chose the problem and the labeling rule, decided every gold label, ran Gemini, and reviewed the code and results.

## Citation

If you use this code or data, please cite it (see [`CITATION.cff`](CITATION.cff)):

```
A. Arias, "LACCEI Abstract Classifier: classifying engineering-conference abstracts with keyword rules,
transformers and LLMs," GitHub repository, 2026. https://github.com/AndresAriasM/laccei-abstract-classifier
```

## License

Code: [MIT](LICENSE). The abstracts belong to their authors and are reproduced from the published LACCEI 2026
proceedings for research and evaluation only.

# Fig. 1 — image prompt

`fig1_architecture.png` was generated with ChatGPT (OpenAI) image generation in December 2026 from the prompt below.
The prompt was drafted with Claude (Anthropic) from the pipeline described in this repository and reviewed by the
author; every component, label and number in it comes from the pipeline and its results.

```
Create a clean technical architecture diagram for an IEEE academic paper, landscape, aspect ratio 21:8, white background, flat vector style, thin dark-gray outlines, black sans-serif text (Arial), one accent color (muted blue #1F4E79) plus light-gray fills. No 3D, no gradients, no icons with faces, no decorative clipart. All text must be spelled exactly as written below and be legible when the image is printed 7 inches wide.

Layout: left-to-right flow in three zones separated by thin vertical dashed lines.

ZONE 1 (left), title "Inputs (private, outside the repository)":
- Box "Published proceedings PDFs (LACCEI 2026, 1,263 papers)"
- Box "ConfTool export (track and type only; never written out)"

ZONE 2 (center, widest), title "Classification pipeline (public repository)". Four stage boxes in a row connected by arrows:
1. "Stage 1 · Safe extraction" with three small bullet lines: "Hidden-text redaction (white, <4 pt, invisible, off-page)", "Unicode sanitizing + injection flags", "Title + English abstract"
2. "Stage 2 · Language detection" with bullets: "XLM-RoBERTa transformer", "lingua library", "agreement + confidence"
3. "Stage 3 · Classifiers" with four stacked sub-boxes: "Keyword rules (baseline)", "DeBERTa-v3 zero-shot NLI", "SciBERT fine-tuned", "Gemini (hardened prompt, zero/few-shot)"
4. "Stage 4 · Evaluation" with bullets: "accuracy, macro-F1, confusion matrices", "evidence workbook (Excel formulas)"
Under the four stages, a long thin bar spanning them labeled "Data layers: 01_raw → 02_intermediate → 03_primary → 05_model_input → 06_models → 07_model_output → 08_reporting", with small vertical ticks connecting each stage to the bar.

Below the pipeline, a separate horizontal lane titled "Gold labels (human in the loop)": box "AI pre-annotation (Claude agent with LACCEI context: repo docs, skills, MCP connectors)" → arrow → box "Manual review by the author (60 abstracts; 53 kept, 7 changed)" → arrow pointing up into Stage 4 labeled "gold labels".

ZONE 3 (right), title "Outputs":
- Box "QA reports for the editorial team (hidden text: 39 papers; no English abstract: 64)" with an arrow from Stage 1
- Box "Predicted area + confidence for the program chair" with an arrow from Stage 3
- Box "LACCEI data platform (Master DB, future scheduled pipelines)" with a dashed arrow from Stage 4

Small footer text bottom-right: "github.com/AndresAriasM/laccei-abstract-classifier".
```

# Group 1 CDS 3400 Local News NLP Project

This repository is being reworked to match the Group 1 assignment: **Kenyan local news articles**. The earlier TweetEval sentiment dataset and its analyses are retained only as historical coursework material; they are not evidence for the Group 1 local-news tasks.

## Project layout

- `data/kna_headlines.csv` — a small, source-linked KNA headline corpus. The headlines are short text excerpts, not full article reproductions.
- `data/kna_pos_sentences.csv` — ten short sentences from KNA stories with manual Penn Treebank tags for Task 3.
- `src/analyze.py` — reproducible standard-library analysis for preprocessing, morphology examples, bigram MLE and smoothed perplexity, Naive Bayes classification, and PPMI.
- `report/Group1_CDS3400_Project.md` — editable Markdown source for the report.
- `report/Group1_CDS3400_Project.docx` — combined Word report organized around Tasks 1–9.
- `report/Group1_CDS3400_Project.pdf` — PDF copy for quick viewing and printing.
- `src/export_docx.py` — regenerate the Word report from the Markdown source.
- `legacy/` — original TweetEval work retained for reference.

## Run the analysis

From the repository root, run:

```bash
python3 src/analyze.py
```

The analysis script writes derived tables into `outputs/`. Regenerate the Word and PDF reports with `python3 src/export_docx.py`; report export uses Mistune and LibreOffice.

## Important corpus limitation

The included modeling corpus uses 38 KNA headlines; the POS appendix adds ten short sentences from KNA stories. The headlines fit the brief's short-text format, but they are fragments and do not make a representative article corpus. For the final submission, verify every source page and confirm with the lecturer whether headlines are sufficient for the assigned local-news domain; if needed, extend the main corpus with short article sentences or paragraphs and rerun the analysis. The classifier labels here represent **development / service / achievement** versus **risk / problem / concern** headline framing, not factual truth or the overall sentiment of a whole article.

## Historical files

The former TweetEval dataset and notebooks are moved under `legacy/` to avoid confusing them with the assigned local-news project. They can inform implementation choices, but their outputs should not be presented as Group 1 local-news results.

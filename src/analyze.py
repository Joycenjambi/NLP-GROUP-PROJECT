#!/usr/bin/env python3
"""Reproducible analyses for the Group 1 KNA headline starter corpus."""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "kna_headlines.csv"
OUT = ROOT / "outputs"
TOKEN_RE = re.compile(r"[a-z]+(?:['’][a-z]+)?|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower().replace("’", "'"))


def load_rows() -> list[dict[str, str]]:
    with DATA.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["tokens"] = tokenize(row["headline"])
    return rows


def stratified_split(rows: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """Every fourth row within each label is held out; order is stable by ID."""
    train, test = [], []
    for label in sorted({r["label"] for r in rows}):
        group = sorted((r for r in rows if r["label"] == label), key=lambda r: int(r["id"]))
        for i, row in enumerate(group):
            (test if i % 4 == 0 else train).append(row)
    return train, test


def write_csv(name: str, rows: list[dict], fields: list[str]) -> None:
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def ngram_analysis(rows: list[dict]) -> dict:
    train, test = stratified_split(rows)
    unigram = Counter()
    bigrams = Counter()
    for row in train:
        seq = ["<s>"] + row["tokens"] + ["</s>"]
        unigram.update(seq[:-1])
        bigrams.update(zip(seq[:-1], seq[1:]))
    vocab = {w for row in train for w in row["tokens"]}
    vocab.update({"<s>", "</s>", "<UNK>"})
    V = len(vocab)

    examples = [("county", "launches"), ("as", "more"), ("to", "repair")]
    probs = []
    for a, b in examples:
        count = bigrams[(a, b)]
        context = unigram[a]
        probs.append({"bigram": f"{a} {b}", "count": count, "context_count": context,
                      "mle_probability": count / context if context else 0.0})

    logs_raw, logs_smoothed, token_count, zero_events = 0.0, 0.0, 0, 0
    for row in test:
        words = [w if w in vocab else "<UNK>" for w in row["tokens"]]
        seq = ["<s>"] + words + ["</s>"]
        for a, b in zip(seq, seq[1:]):
            c, n = bigrams[(a, b)], unigram[a]
            token_count += 1
            if c == 0 or n == 0:
                zero_events += 1
            if c == 0 or n == 0:
                logs_raw = -math.inf
            elif logs_raw != -math.inf:
                logs_raw += math.log(c / n)
            logs_smoothed += math.log((c + 1) / (n + V))
    ppl_raw = math.inf if logs_raw == -math.inf else math.exp(-logs_raw / token_count)
    ppl_smooth = math.exp(-logs_smoothed / token_count)
    write_csv("bigram_mle_examples.csv", probs, ["bigram", "count", "context_count", "mle_probability"])
    return {"train_headlines": len(train), "test_headlines": len(test), "vocabulary": V,
            "token_predictions": token_count, "unseen_test_bigrams": zero_events,
            "unsmoothed_perplexity": "Infinity" if math.isinf(ppl_raw) else ppl_raw,
            "add_one_perplexity": ppl_smooth,
            "bigram_examples": probs}


def naive_bayes(rows: list[dict]) -> dict:
    train, test = stratified_split(rows)
    labels = sorted({r["label"] for r in rows})
    vocabulary = sorted({w for r in train for w in r["tokens"]})
    counts = {label: Counter() for label in labels}
    totals = Counter()
    docs = Counter()
    for row in train:
        label = row["label"]
        counts[label].update(row["tokens"])
        totals[label] += len(row["tokens"])
        docs[label] += 1
    predictions = []
    for row in test:
        scores = {}
        for label in labels:
            score = math.log(docs[label] / len(train))
            denom = totals[label] + len(vocabulary)
            for word, n in Counter(row["tokens"]).items():
                score += n * math.log((counts[label][word] + 1) / denom)
            scores[label] = score
        predicted = max(labels, key=lambda label: scores[label])
        predictions.append((row, predicted))
    positive = "development"
    tp = sum(r["label"] == positive and p == positive for r, p in predictions)
    fp = sum(r["label"] != positive and p == positive for r, p in predictions)
    fn = sum(r["label"] == positive and p != positive for r, p in predictions)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(r["label"] == p for r, p in predictions) / len(predictions)
    errors = [{"id": r["id"], "headline": r["headline"], "actual": r["label"], "predicted": p}
              for r, p in predictions if r["label"] != p]
    write_csv("classification_predictions.csv",
              [{"id": r["id"], "headline": r["headline"], "actual": r["label"], "predicted": p}
               for r, p in predictions], ["id", "headline", "actual", "predicted"])
    return {"train_items": len(train), "test_items": len(test), "test_accuracy": accuracy,
            "development_precision": precision, "development_recall": recall,
            "development_f1": f1, "misclassified_examples": errors}


def ppmi_analysis(rows: list[dict]) -> list[dict]:
    sets = [set(r["tokens"]) for r in rows]
    df = Counter(w for group in sets for w in group)
    pairs = [("county", "launches"), ("residents", "water"), ("road", "rural"),
             ("farmers", "seeds"), ("health", "services")]
    result = []
    N = len(sets)
    for x, y in pairs:
        joint = sum(x in s and y in s for s in sets)
        if joint == 0 or df[x] == 0 or df[y] == 0:
            pmi = None
            ppmi = 0.0
        else:
            pmi = math.log2((joint / N) / ((df[x] / N) * (df[y] / N)))
            ppmi = max(0.0, pmi)
        result.append({"word_1": x, "word_2": y, "count_1": df[x], "count_2": df[y],
                       "cooccurrence_headlines": joint,
                       "pmi": round(pmi, 3) if pmi is not None else "undefined (zero co-occurrence)",
                       "ppmi": round(ppmi, 3)})
    write_csv("ppmi_pairs.csv", result,
              ["word_1", "word_2", "count_1", "count_2", "cooccurrence_headlines", "pmi", "ppmi"])
    return result


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    summary = {
        "corpus_items": len(rows),
        "label_counts": dict(Counter(r["label"] for r in rows)),
        "token_count": sum(len(r["tokens"]) for r in rows),
        "vocabulary_size": len({w for r in rows for w in r["tokens"]}),
        "language_model": ngram_analysis(rows),
        "classification": naive_bayes(rows),
        "ppmi": ppmi_analysis(rows),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

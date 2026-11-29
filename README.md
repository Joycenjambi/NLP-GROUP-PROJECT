End-to-End NLP Pipeline

 Project Overview

This project implements an end-to-end Natural Language Processing (NLP) pipeline using a sentiment analysis corpus. It demonstrates techniques covered in CDS 3400, including text preprocessing, language modelling, POS tagging, text classification, parsing, semantics, deep learning, Transformers, and NLP applications and ethics.

 Dataset

We use the TweetEval Sentiment Dataset, a publicly available research dataset provided by Cardiff NLP.

The dataset contains English tweets labelled into three sentiment categories:

- `0` – Negative
- `1` – Neutral
- `2` – Positive

The original dataset contains training, validation and testing splits. We removed 26 exact duplicate records during preprocessing, leaving 59,873 records.

Dataset Source

https://huggingface.co/datasets/cardiffnlp/tweet_eval

Preprocessed Dataset

The shared dataset is located in:

`dataset/TweetEval_Preprocessed_Master.csv.gz`

It contains:

- Original tweet text
- Sentiment label
- Dataset split
- Sentiment category
- Cleaned text
- Tokens
- Stems
- Lemmas
- POS tags

Loading the Dataset

Install the required library:

```python
!pip install pandas
```

Load the compressed CSV:

```python
import pandas as pd
import json

df = pd.read_csv("dataset/TweetEval_Preprocessed_Master.csv.gz")

 Convert JSON columns back into Python lists
list_columns = ["tokens", "stems", "lemmas", "pos_tags"]

for column in list_columns:
    df[column] = df[column].apply(json.loads)

print(df.head())
```

"""Task 6 - Semantics (WordNet senses + PPMI). Run from Vin/: python task6_semantics_ppmi.py"""
import json, math
import pandas as pd
from collections import Counter
import nltk
nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)
from nltk.corpus import wordnet as wn

df = pd.read_csv("../data/TweetEval_Preprocessed_Master.csv.gz")
df["tokens"] = df["tokens"].apply(json.loads)

# ---- Part A: polysemous word "party" ----
for s in wn.synsets("party", "n"):
    print(s.name(), "-", s.definition())
print(df[df.text.str.contains("Democrat party", case=False)].text.iloc[0])
print(df[df.text.str.contains("surprise birthday party", case=False)].text.iloc[0])
for name in ["party.n.01", "party.n.04"]:
    s = wn.synset(name)
    print(name, "hypernyms:", [h.name() for h in s.hypernyms()],
          "hyponyms:", [h.name() for h in s.hyponyms()][:5])

# ---- Part B: PPMI (each tweet = one context window) ----
N = len(df)
tweet_sets = [set(t) for t in df["tokens"]]
doc_freq = Counter(w for s in tweet_sets for w in s)

def ppmi(x, y):
    both = sum(1 for s in tweet_sets if x in s and y in s)
    if both == 0:
        return both, float("nan"), 0.0
    pmi = math.log2((both / N) / ((doc_freq[x] / N) * (doc_freq[y] / N)))
    return both, pmi, max(0.0, pmi)

pairs = [("election","vote"), ("tax","money"), ("war","peace"),
         ("president","government"), ("game","team"), ("election","love")]
rows = []
for x, y in pairs:
    both, pmi, pp = ppmi(x, y)
    rows.append({"word 1": x, "word 2": y, "count(x)": doc_freq[x],
                 "count(y)": doc_freq[y], "co-occur": both,
                 "PMI": round(pmi, 2), "PPMI": round(pp, 2)})
print(pd.DataFrame(rows).to_string(index=False))

# CDS 3400 Natural Language Processing — Group 1 Project

**Assigned domain:** Kenyan local news articles (English)  
**Corpus source:** Kenya News Agency (KNA)  
**Group members:** Vincent Kyalo, Ruth Daniel, Joyce Njambi, John Lore Eregae, Marion Anyango  
**Status:** Working report draft; the corpus and numerical results are reproducible from the files in this repository.

## Abstract

This project applies classical and modern NLP ideas to a small, source-linked corpus of 38 English headlines published by Kenya News Agency. We preprocess and tokenize the headlines, inspect morphology, estimate a smoothed bigram model, manually label headline framing for Naive Bayes classification, write a small headline grammar, and calculate PPMI for selected word pairs. We then describe a neural/Transformer alternative, prompts for a large language model, a possible county-news question-answering service, ethical concerns, and lessons from the work.

The corpus contains 308 tokens across 38 headlines. It is a **small headline corpus**, not a representative collection of complete news articles. Its results are demonstrations of methods; they should not be treated as reliable estimates of Kenyan news language or article sentiment. The source-linked records and annotations are in `data/kna_headlines.csv`.

## Task 1 — Corpus collection and preprocessing (10 marks)

We collected 38 English headlines from Kenya News Agency pages dated 2025. We located the article pages, recorded each headline and publication date, and stored the direct or archive page URL in the CSV; no automated scraping was used. KNA covers national and county reporting; these examples include education, agriculture, public services, roads, health, weather, and security. We kept headlines rather than copying article bodies, so readers can verify the source pages and the repository avoids redistributing full articles.

Preprocessing lowercases text, normalizes curly apostrophes, and extracts alphabetic or numeric tokens while retaining internal apostrophes. We did not remove stop words because they are important for bigram counts and headline grammar. The script reports 308 tokens and 235 unique token forms. The corpus has 22 `development` and 16 `concern` labels for Task 4.

Five morphology examples from the corpus:

| Corpus word | Analysis | Notes |
|---|---|---|
| launches | launch + `-es` | Present-tense third-person singular suffix |
| farmers | farm + `-er` + `-s` | Agent noun suffix, then plural suffix |
| bursaries | bursary + `-s` | Plural inflection; spelling changes `y` to `ie` |
| missing | miss + `-ing` | Progressive/participial suffix |
| awareness | aware + `-ness` | Derivational suffix forms a noun |

The morphological analyses are illustrative, manually checked breakdowns rather than automatic stemmer output. A limitation is that headlines are compressed and often omit articles or auxiliaries. The corpus should be enlarged with short article sentences if the group has time and the lecturer expects body text rather than headline texts.

## Task 2 — Language modeling (12 marks)

We trained a first-order bigram language model on 28 headlines and held out 10 headlines using a reproducible, class-stratified split. Each headline receives `<s>` and `</s>` boundaries. MLE is calculated as `P(wᵢ | wᵢ₋₁) = count(wᵢ₋₁,wᵢ) / count(wᵢ₋₁)`. The three example probabilities are:

| Bigram | Bigram count | Context count | MLE probability |
|---|---:|---:|---:|
| county launches | 1 | 7 | 0.143 |
| as more | 1 | 3 | 0.333 |
| to repair | 1 | 6 | 0.167 |

On the held-out set, 98 of 103 predicted transitions were unseen in training. Perplexity is `exp(-1/N × Σ log P(wᵢ | wᵢ₋₁))`, where `N` is the number of held-out word predictions. With no smoothing, at least one probability is zero, so the sequence perplexity is infinite. Add-one (Laplace) smoothing gives a perplexity of **175.31**. This finite but high value reflects the very small training corpus and large vocabulary relative to the number of examples. The split and full counts can be regenerated with `python3 src/analyze.py`.

## Task 3 — POS tagging (12 marks)

We manually tagged ten sentences taken from KNA article pages with Penn Treebank style tags. The complete sentence and token/tag sequence for each example is in `data/kna_pos_sentences.csv`. One example is: `Vihiga/NNP County/NNP has/VBZ launched/VBN a/DT free/JJ and/CC reliable/JJ internet/NN connectivity/NN service/NN ...`

An ambiguous decision is the tag for **“launched”** in “Murang’a County Government ... has launched a mobile dialysis unit.” The participle can function as part of a verb phrase or as an adjective. Here it follows auxiliary `has`, so VBN is the appropriate tag. In an HMM tagger, Viterbi would compare transition probabilities such as `P(VBN | VBZ)` and the emissions `P(launched | VBN)` versus `P(launched | JJ)`, then select the more likely tag sequence given the surrounding words. This is a qualitative explanation; no HMM transition or emission probabilities were estimated from the small corpus.

## Task 4 — Text classification (15 marks)

We define a binary headline-framing task: `development` headlines foreground a service, project, achievement, or constructive intervention; `concern` headlines foreground a risk, loss, dispute, insecurity, or public problem. These are manually assigned labels for headline framing, not judgments about article truth or the tone of every paragraph. The full 38 labels are in the CSV.

We trained a Multinomial Naive Bayes model with add-one word smoothing. A fixed stratified split used 28 headlines for training and 10 for testing. Test results for the `development` class:

| Metric | Score |
|---|---:|
| Precision | 0.857 |
| Recall | 1.000 |
| F1 | 0.923 |
| Accuracy | 0.900 |

The one error was “PS Health call for collaboration with CHPs to tackle waterborne diseases,” labelled `concern` but predicted `development`. Words such as “Health,” “collaboration,” and “call” resemble constructive public-service headlines, while the concern is implied by “waterborne diseases.” This illustrates how a bag-of-words model can miss the way a headline frames an underlying risk. The evaluation is highly uncertain because the test set has only ten examples and labels have not been independently double-annotated.

## Task 5 — Grammar and parsing (10 marks)

This compact context-free grammar describes simple local-news headline patterns. It contains ten rules, including lexical rules.

```text
S  → NP VP
NP → N
NP → ADJ N
VP → V NP
VP → V
N  → "county" | "farmers" | "water" | "project" | "Wi-Fi"
V  → "launches" | "get" | "benefit"
ADJ → "free" | "certified"
```

This grammar has eight production rules when each grouped lexical alternative is counted as one rule.

Example 1 — “County launches free Wi-Fi”:

```text
(S (NP (N County))
   (VP (V launches)
       (NP (ADJ free) (N Wi-Fi)))
```

Example 2 — “Farmers get water”:

```text
(S (NP (N Farmers))
   (VP (V get)
       (NP (N water)))
```

The grammar covers a narrow fragment only. It does not handle many headline constructions, named entities, coordination, numbers, or omitted subjects, and the sample trees are illustrative derivations from the stated rules.

## Task 6 — Lexical and distributional semantics (12 marks)

### Polysemy

The word **court** occurs in headlines about a land dispute and suspects appearing before a Kisumu court. An adapted example of the corpus sense is “The court will deliver a ruling in the land dispute.” This means a judicial assembly (`court.n.01`), whose hypernym is *assembly* and whose hyponyms include *appeals court*. A second sense is a marked area where a game is played (`court.n.04`), as in “The players returned to the court after the break.” Its hypernym is *playing area* and a hyponym is *tennis court*. The senses and relations are from WordNet’s court entry: https://www.vdict.co/index.php?dict=wn&word=court.

### PPMI

We use each headline as one context window and count each word at most once per headline. For word pair `(x,y)`, `PMI = log₂[P(x,y)/(P(x)P(y))]`; `PPMI = max(PMI,0)`.

| Pair | Count x | Count y | Shared headlines | PPMI |
|---|---:|---:|---:|---:|
| county — launches | 8 | 4 | 1 | 0.248 |
| residents — water | 2 | 1 | 1 | 4.248 |
| road — rural | 3 | 1 | 1 | 3.663 |
| farmers — seeds | 2 | 1 | 1 | 4.248 |
| health — services | 2 | 1 | 1 | 4.248 |

The higher PPMI values mean the words co-occur more often than their individual frequencies would predict under independence. Each of these pairs has only one shared headline, however, so the estimates are unstable and should not be treated as strong linguistic associations. `county—launches` is common enough to have a lower score. Full counts and formulas are generated into `outputs/ppmi_pairs.csv`.

## Task 7 — Deep learning, Transformers, and LLM prompts (15 marks)

Naive Bayes represents each headline mainly through word counts and assumes word evidence is conditionally independent given the class. An LSTM reads tokens in sequence; a Transformer such as BERT uses contextual embeddings and attention, so nearby wording and order can influence a prediction. A concrete advantage is that a contextual model may better distinguish “service continues despite strike” from “strike disrupts service.” A practical limitation is that fine-tuning a Transformer needs more compute and labelled examples, and model outputs are harder to explain. English-focused pretraining may also transfer poorly to Kiswahili, Kimeru, or code-switched Kenyan news.

**Zero-shot prompt**

```text
Classify this Kenya News Agency headline by its main framing.
Choose exactly one label:
DEVELOPMENT = a service, achievement, project, or constructive intervention.
CONCERN = a risk, loss, dispute, insecurity, or public problem.
Return only the label.

Headline: {headline}
Label:
```

**Few-shot prompt with examples**

```text
Classify each Kenyan local-news headline as DEVELOPMENT or CONCERN.
DEVELOPMENT means the main framing is a service, achievement, project, or intervention.
CONCERN means the main framing is a risk, loss, dispute, insecurity, or public problem.
Return only one label.

Headline: County launches free Wi-Fi
Label: DEVELOPMENT

Headline: One dies, another injured in Makueni road accident
Label: CONCERN

Headline: {headline}
Label:
```

No external LLM was run for this report. Expected outputs for three corpus examples are: “County launches free Wi-Fi” → `DEVELOPMENT` because it reports a new public service; “Kandara administrator decries rising insecurity ahead of festive season” → `CONCERN` because insecurity is the central issue; “PS Health calls for collaboration to tackle waterborne diseases” → likely `CONCERN`, though a model may choose `DEVELOPMENT` because of the collaboration wording. These are expectations, not measured LLM results.

## Task 8 — Application and ethics (9 marks)

One possible application is a county-news question-answering assistant that retrieves relevant KNA headlines and links when residents ask about services, road works, weather, or safety. The NLP pipeline could normalize queries, classify the topic, retrieve matching source records, and return a short answer with the original article link. It should identify the source and date, avoid inventing facts, and route urgent health or safety queries to official channels.

An ethical concern is biased or incomplete coverage: a model trained only on KNA headlines may reproduce the source’s topic selection and official framing, while underrepresenting residents’ perspectives. A low-resource language challenge is the lack of sufficiently large, labelled Kimeru or Dholuo news corpora and tools for tokenization, morphology, and evaluation. Code-switching between English, Kiswahili, and local languages adds further ambiguity. Any deployment would need community review and testing with the intended language communities.

## Task 9 — Reflection (5 marks)

Working with local-news headlines showed us that preprocessing choices affect every later task. Headline writing leaves out words that ordinary sentences would include, uses names and numbers heavily, and can use a word such as “marks” as either a verb or a noun. Classical methods made these effects visible: bigram counts were sparse, Naive Bayes relied on a few predictive words, and PPMI scores became large when a pair occurred once in a small corpus. Rule-based parsing could represent a simple subject–verb–object headline, but not the variety of real news syntax. A neural or Transformer model could use context more effectively, but it would need more labelled examples, computational resources, and careful evaluation. Kenyan language diversity adds another practical challenge: tools built mainly for English cannot be assumed to work for Kiswahili or local-language reporting, and code-switching can change tokenization and meaning. We also saw that labels such as “development” and “concern” depend on an annotation rule and may not capture a whole article’s balanced coverage. We learned that a technically correct pipeline does not compensate for a narrow corpus, inconsistent labels, or weak source coverage; the quality of the evidence limits the conclusions. A larger sample and review by multiple group members would make the results more dependable.

## Reproducibility and appendices

Run `python3 src/analyze.py` from the repository root to regenerate the corpus summary, language-model probabilities, perplexities, classifier predictions and PPMI table under `outputs/`. The 38 source URLs and manually assigned labels are in `data/kna_headlines.csv`. The previous TweetEval-based coursework is preserved under `legacy/` for reference only and is not used in this report.

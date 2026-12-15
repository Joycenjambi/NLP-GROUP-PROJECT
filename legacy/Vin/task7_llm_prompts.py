"""Task 7 - builds the zero-shot / few-shot prompts. Run from Vin/: python task7_llm_prompts.py"""
import pandas as pd

df = pd.read_csv("../data/TweetEval_Preprocessed_Master.csv.gz")

ZERO_SHOT = '''You are a sentiment classifier. Classify the tweet below as POSITIVE or NEGATIVE.
Answer with exactly one word: POSITIVE or NEGATIVE.

Tweet: {tweet}
Answer:'''

FEW_SHOT = '''You are a sentiment classifier. Classify each tweet as POSITIVE or NEGATIVE.
Answer with exactly one word.

Tweet: Perficient & IBM added you to list Perficient_IBM/watson  Thankyou. Have a Terrific Tuesday :-)
Answer: POSITIVE

Tweet: Amazon Prime Day is basically all the stuff that was left over on January 2, right? LAME.
Answer: NEGATIVE

Tweet: {tweet}
Answer:'''

picks = ["It's official. Google Earth for VR is the single coolest thing I've seen in a really long time.",
         "Toddler boy erroneously given an excessive dose of Gardasil - may be at risk of neurological damage",
         "Cause of Severe Injury at Pipeline Protest Becomes New Point of Dispute"]
demo = df[df.text.isin(picks) & (df.split == "test")][["text", "sentiment"]]

for _, r in demo.iterrows():
    print("TRUE LABEL:", r.sentiment)
    print(ZERO_SHOT.format(tweet=r.text), "\n")
    print(FEW_SHOT.format(tweet=r.text), "\n" + "-" * 60)

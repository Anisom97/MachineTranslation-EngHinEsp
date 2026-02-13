import pandas as pd


# def load_hindi_english(path):
#     df = pd.read_csv(path)

#     # english = df["english"].astype(str).tolist()
#     # hindi = df["hindi"].astype(str).tolist()

#     # return english, hindi

#     # Convert to string
#     df["english"] = df["english"].astype(str)
#     df["hindi"] = df["hindi"].astype(str)

#     # Remove rows where either side is a single word
#     df = df[
#         (df["english"].str.split().str.len() > 1) &
#         (df["hindi"].str.split().str.len() > 1)
#     ]

#     english = df["english"].tolist()
#     hindi = df["hindi"].tolist()

#     return english, hindi

import re


def clean_text(text):
    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove unwanted special characters (keep letters, numbers, basic punctuation)
    text = re.sub(r"[^\w\s\.\,\?\!]", " ", text)

    # Remove underscores and stray symbols
    text = re.sub(r"_+", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip().lower()


def load_hindi_english(path):
    df = pd.read_csv(path)

    # Convert to string
    df["english"] = df["english"].astype(str)
    df["hindi"] = df["hindi"].astype(str)

    # Clean both columns
    df["english"] = df["english"].apply(clean_text)
    df["hindi"] = df["hindi"].apply(clean_text)

    # Remove rows where either side is empty
    df = df[(df["english"] != "") & (df["hindi"] != "")]

    # Remove rows where either side is single word
    df = df[
        (df["english"].str.split().str.len() > 1) &
        (df["hindi"].str.split().str.len() > 1)
    ]

    # Remove duplicate sentence pairs
    df = df.drop_duplicates()

    english = df["english"].tolist()
    hindi = df["hindi"].tolist()

    print(f"Cleaned & Filtered Sentence Pairs: {len(english)}")

    return english, hindi



def load_english_spanish(path):
    df = pd.read_csv(path)

    english = df["english"].astype(str).tolist()
    spanish = df["spanish"].astype(str).tolist()

    return english, spanish


def tokenize(sentence):
    return sentence.lower().strip().split()


def tokenize_corpus(corpus):
    return [tokenize(s) for s in corpus]

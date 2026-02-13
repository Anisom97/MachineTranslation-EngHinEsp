# import streamlit as st
# from modules.ibm_model import load_model, translate_sentence


# st.set_page_config(page_title="Multi-Language SMT", layout="centered")

# st.title("🌍 Multi-Language IBM Model 1 Translator")
# st.write("Pre-trained Models (No Training Inside App)")


# language_option = st.selectbox(
#     "Select Translation Pair",
#     [
#         "English → Hindi",
#         "Hindi → English",
#         "English → Spanish",
#         "Spanish → English"
#     ]
# )

# model_paths = {
#     "English → Hindi": "models/en_hi.pkl",
#     "Hindi → English": "models/hi_en.pkl",
#     "English → Spanish": "models/en_es.pkl",
#     "Spanish → English": "models/es_en.pkl"
# }


# @st.cache_resource
# def load_translation_model(path):
#     return load_model(path)


# model = load_translation_model(model_paths[language_option])

# user_input = st.text_input("Enter sentence:")

# if st.button("Translate") and user_input:
#     translation = translate_sentence(user_input, model)

#     st.subheader("Translation")
#     st.write(translation)



##------------------------

import streamlit as st
from collections import Counter
from modules.ibm_model import load_model

# from modules.phrase_extraction import build_phrase_table
# from modules.ibm_model import get_best_alignment
import pickle

st.set_page_config(page_title="Statistical Machine Translation", layout="wide")

st.title("📘 Statistical Machine Translation System")
st.write("Pre-trained FastAlign IBM Model 1")


# =====================================================
# Select Translation Direction
# =====================================================
language_option = st.selectbox(
    "Select Translation Pair",
    [
        "English → Hindi",
        "Hindi → English",
        "English → Spanish",
        "Spanish → English"
    ]
)

model_paths = {
    "English → Hindi": "models/en_hi.pkl",
    "Hindi → English": "models/hi_en.pkl",
    "English → Spanish": "models/en_es.pkl",
    "Spanish → English": "models/es_en.pkl"
}

# Map selection to model key
model_map = {
    "English → Hindi": "en_hi",
    "Hindi → English": "hi_en",
    "English → Spanish": "en_es",
    "Spanish → English": "es_en"
}

model_key = model_map[language_option]

model = load_model(model_paths[language_option])


# =====================================================
# SYSTEM REQUIREMENTS DISPLAY (4 MARKS)
# =====================================================
st.header("📊 Corpus & Model Statistics")

num_sentence_pairs = "Pre-trained corpus used during training"
st.write("**Number of Sentence Pairs:**", num_sentence_pairs)

source_vocab = set(model.keys())
target_vocab = set()

for src in model:
    for tgt in model[src]:
        target_vocab.add(tgt)

st.write("**Source Vocabulary Size:**", len(source_vocab))
st.write("**Target Vocabulary Size:**", len(target_vocab))


# # =====================================================
# # Top Learned Translation Probabilities
# # =====================================================
# st.header("🔝 Top Learned Translation Probabilities")

# top_pairs = []

# for src in model:
#     for tgt in model[src]:
#         top_pairs.append((src, tgt, model[src][tgt]))

# top_pairs = sorted(top_pairs, key=lambda x: x[2], reverse=True)[:10]

# for src, tgt, prob in top_pairs:
#     st.write(f"{src} → {tgt} : {prob:.4f}")

# =====================================================
st.header("🔝 Top Learned Translation Probabilities")

import pandas as pd

top_pairs = []

# Collect all word translation probabilities
for src in model:
    for tgt in model[src]:
        top_pairs.append((src, tgt, model[src][tgt]))

# Sort by probability
top_pairs = sorted(top_pairs, key=lambda x: x[2], reverse=True)[:50]

# Convert to DataFrame
df_probs = pd.DataFrame(
    top_pairs,
    columns=["Source Word", "Target Word", "Probability"]
)

# Format probability to 4 decimals
df_probs["Probability"] = df_probs["Probability"].apply(lambda x: f"{x:.4f}")

# Display scrollable table
st.dataframe(
    df_probs,
    use_container_width=True,
    height=400  # enables vertical scrolling
)



# # =====================================================
# # Phrase Extraction
# # =====================================================
# st.header("🧩 Phrase Extraction")

# try:
#     with open(corpus_paths[language_option], "rb") as f:
#         source_corpus, target_corpus = pickle.load(f)

#     phrase_table = build_phrase_table(
#         source_corpus,
#         target_corpus,
#         model,
#         get_best_alignment
#     )

#     st.write("Top Extracted Phrases:")

#     for (src, tgt), freq in phrase_table.most_common(10):
#         st.write(f"{src} ↔ {tgt}  (freq={freq})")

# except:
#     st.warning("Stored corpus not found. Phrase extraction requires saved corpus during training.")

from modules.phrase_extraction import extract_phrases
import pickle

# --------------------------------------------------
# Load corpus for phrase extraction
# --------------------------------------------------
# corpus_path = f"models/{model_key}_corpus.pkl"

# try:
#     with open(corpus_path, "rb") as f:
#         source_corpus, target_corpus = pickle.load(f)

#     st.subheader("Phrase Extraction (Top 10)")

#     phrases = extract_phrases(
#         model,
#         source_corpus,
#         target_corpus
#     )

#     for (src_phrase, tgt_phrase), freq in phrases:
#         st.write(f"{src_phrase}  ↔  {tgt_phrase}  (freq={freq})")

# except FileNotFoundError:
#     st.error("Stored corpus not found. Phrase extraction requires saved corpus during training.")

# =====================================================
# Static Phrase Extraction (Corpus-Level)
# =====================================================
st.header("🧩 Phrase Extraction (Corpus-Level)")

from modules.phrase_extraction import extract_phrases
import pandas as pd
import pickle

corpus_path = f"models/{model_key}_corpus.pkl"

try:
    with open(corpus_path, "rb") as f:
        source_corpus, target_corpus = pickle.load(f)

    phrases = extract_phrases(
        model,
        source_corpus,
        target_corpus
    )

    # Convert to DataFrame (Top 30)
    df_phrases = pd.DataFrame(
        phrases[:30],
        columns=["Phrase Pair", "Frequency"]
    )

    # Split phrase pair column
    df_phrases["Source Phrase"] = df_phrases["Phrase Pair"].apply(lambda x: x[0])
    df_phrases["Target Phrase"] = df_phrases["Phrase Pair"].apply(lambda x: x[1])

    df_phrases = df_phrases[["Source Phrase", "Target Phrase", "Frequency"]]

    st.dataframe(
        df_phrases,
        use_container_width=True,
        height=400
    )

except FileNotFoundError:
    st.error("Stored corpus not found. Phrase extraction requires saved corpus during training.")




# =====================================================
# Translation Using Noisy Channel Model
# =====================================================
# st.header("🔄 Translation (Noisy Channel Model)")

# user_input = st.text_input("Enter sentence to translate:")

# if st.button("Translate") and user_input:

#     tokens = user_input.lower().split()
#     translated = []

#     for word in tokens:
#         if word in model and len(model[word]) > 0:
#             best_target = max(model[word], key=model[word].get)
#             translated.append(best_target)
#         else:
#             translated.append(word)

#     st.subheader("Translated Output:")
#     st.write(" ".join(translated))
    
# =====================================================

st.header("🔄 Translation (Noisy Channel Model)")

user_input = st.text_input("Enter sentence to translate:")

if st.button("Translate") and user_input:

    tokens = user_input.lower().split()
    translated = []
    matched_phrases = []

    # Word-level translation (baseline)
    for word in tokens:
        if word in model and len(model[word]) > 0:
            best_target = max(model[word], key=model[word].get)
            translated.append(best_target)
            matched_phrases.append((word, best_target))
        else:
            translated.append(word)

    st.subheader("Translated Output:")
    st.write(" ".join(translated))

    # =====================================================
    # Dynamic Phrase Extraction for Input Sentence
    # =====================================================
    st.subheader("🔎 Extracted Phrases From Input (Top 5)")

    input_phrases = []

    # Generate all possible spans up to length 3
    max_len = 3
    for start in range(len(tokens)):
        for end in range(start, min(start + max_len, len(tokens))):
            span = " ".join(tokens[start:end + 1])

            if span in [p[0][0] for p in phrases]:
                for (src, tgt), freq in phrases:
                    if src == span:
                        input_phrases.append((src, tgt, freq))

    # Sort by frequency
    input_phrases = sorted(input_phrases, key=lambda x: x[2], reverse=True)[:5]

    # If no multi-word phrase found, fallback to word-level matches
    if not input_phrases:
        for word in tokens:
            if word in model and len(model[word]) > 0:
                best_target = max(model[word], key=model[word].get)
                freq = 1  # pseudo frequency for display
                input_phrases.append((word, best_target, freq))

    # Sort and take top 5
    input_phrases = sorted(input_phrases, key=lambda x: x[2], reverse=True)[:5]

    df_input_phrases = pd.DataFrame(
        input_phrases,
        columns=["Source Phrase", "Target Phrase", "Frequency"]
    )

    st.dataframe(
        df_input_phrases,
        use_container_width=True,
        height=200
    )



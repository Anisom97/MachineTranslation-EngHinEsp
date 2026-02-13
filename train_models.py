# import os
# from modules.data_processing import (
#     load_hindi_english,
#     load_english_spanish,
#     tokenize_corpus
# )
# from modules.ibm_model import train_ibm_model_1, save_model


# MODEL_DIR = "models"
# os.makedirs(MODEL_DIR, exist_ok=True)


# # ========================================
# # HINDI ↔ ENGLISH
# # ========================================
# print("Training English ↔ Hindi...")

# english_hi, hindi = load_hindi_english("hindi_english_parallel.csv")

# eng_tok_hi = tokenize_corpus(english_hi)
# hin_tok = tokenize_corpus(hindi)

# en_hi = train_ibm_model_1(eng_tok_hi, hin_tok)
# hi_en = train_ibm_model_1(hin_tok, eng_tok_hi)

# save_model(en_hi, f"{MODEL_DIR}/en_hi.pkl")
# save_model(hi_en, f"{MODEL_DIR}/hi_en.pkl")

# print("English ↔ Hindi models saved.")


# # ========================================
# # SPANISH ↔ ENGLISH
# # ========================================
# print("Training English ↔ Spanish...")

# english_es, spanish = load_english_spanish("english-spanish-dataset.csv")

# eng_tok_es = tokenize_corpus(english_es)
# spa_tok = tokenize_corpus(spanish)

# en_es = train_ibm_model_1(eng_tok_es, spa_tok)
# es_en = train_ibm_model_1(spa_tok, eng_tok_es)

# save_model(en_es, f"{MODEL_DIR}/en_es.pkl")
# save_model(es_en, f"{MODEL_DIR}/es_en.pkl")

# print("English ↔ Spanish models saved.")

# print("All models trained successfully ✅")



##########################################


import os
import pickle
from collections import Counter

from modules.data_processing import (
    load_hindi_english,
    load_english_spanish,
    tokenize_corpus
)
from modules.ibm_model import train_ibm_model_1, save_model


MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================================
# Utility: Save Corpus + Metadata
# ==========================================================
def save_metadata(model_name, source_tok, target_tok, model):

    metadata = {}

    # Sentence count
    metadata["num_sentence_pairs"] = len(source_tok)

    # Vocabulary sizes
    source_vocab = set(w for sent in source_tok for w in sent)
    target_vocab = set(w for sent in target_tok for w in sent)

    metadata["source_vocab_size"] = len(source_vocab)
    metadata["target_vocab_size"] = len(target_vocab)

    # Top translation probabilities
    top_pairs = []
    for src in model:
        for tgt in model[src]:
            top_pairs.append((src, tgt, model[src][tgt]))

    top_pairs = sorted(top_pairs, key=lambda x: x[2], reverse=True)[:20]
    metadata["top_translations"] = top_pairs

    # Save metadata
    with open(f"{MODEL_DIR}/{model_name}_meta.pkl", "wb") as f:
        pickle.dump(metadata, f)

    # Save corpus for phrase extraction
    with open(f"{MODEL_DIR}/{model_name}_corpus.pkl", "wb") as f:
        pickle.dump((source_tok, target_tok), f)


# ==========================================================
# HINDI ↔ ENGLISH
# ==========================================================
print("Training English ↔ Hindi...")

english_hi, hindi = load_hindi_english("hindi_english_parallel.csv")

eng_tok_hi = tokenize_corpus(english_hi)
hin_tok = tokenize_corpus(hindi)

# English → Hindi
en_hi = train_ibm_model_1(eng_tok_hi, hin_tok)
save_model(en_hi, f"{MODEL_DIR}/en_hi.pkl")
save_metadata("en_hi", eng_tok_hi, hin_tok, en_hi)

# Hindi → English
hi_en = train_ibm_model_1(hin_tok, eng_tok_hi)
save_model(hi_en, f"{MODEL_DIR}/hi_en.pkl")
save_metadata("hi_en", hin_tok, eng_tok_hi, hi_en)

print("English ↔ Hindi models saved.")


# ==========================================================
# SPANISH ↔ ENGLISH
# ==========================================================
print("Training English ↔ Spanish...")

english_es, spanish = load_english_spanish("english-spanish-dataset.csv")

eng_tok_es = tokenize_corpus(english_es)
spa_tok = tokenize_corpus(spanish)

# English → Spanish
en_es = train_ibm_model_1(eng_tok_es, spa_tok)
save_model(en_es, f"{MODEL_DIR}/en_es.pkl")
save_metadata("en_es", eng_tok_es, spa_tok, en_es)

# Spanish → English
es_en = train_ibm_model_1(spa_tok, eng_tok_es)
save_model(es_en, f"{MODEL_DIR}/es_en.pkl")
save_metadata("es_en", spa_tok, eng_tok_es, es_en)

print("English ↔ Spanish models saved.")

print("All models trained successfully ✅")

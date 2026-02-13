import math
import pickle
from collections import defaultdict


# =================================================
# FASTALIGN HYPERPARAMETERS
# =================================================
NUM_ITERS = 5
ALPHA = 0.08
EPS = 1e-12


# =================================================
# DIAGONAL ALIGNMENT PROBABILITY
# =================================================
def diagonal_prob(i, j, len_src, len_tgt, alpha=ALPHA):
    return math.exp(-alpha * abs((i / max(len_src, 1)) - (j / max(len_tgt, 1))))


# =================================================
# FASTALIGN-STYLE IBM MODEL 1 TRAINING
# t[src][tgt] = P(tgt | src)
# =================================================
def train_ibm_model_1(source_tok, target_tok):

    t = defaultdict(dict)

    # ---------------------------------------------
    # 1. Sparse Initialization
    # ---------------------------------------------
    for src_sent, tgt_sent in zip(source_tok, target_tok):
        unique_tgt = set(tgt_sent)

        for src_word in src_sent:
            if src_word not in t:
                for tgt_word in unique_tgt:
                    t[src_word][tgt_word] = 1.0 / len(unique_tgt)

    # ---------------------------------------------
    # 2. EM Training Loop
    # ---------------------------------------------
    for it in range(NUM_ITERS):
        print(f"Iteration {it + 1}")

        count = defaultdict(lambda: defaultdict(float))
        total_tgt = defaultdict(float)

        for src_sent, tgt_sent in zip(source_tok, target_tok):

            len_src = len(src_sent)
            len_tgt = len(tgt_sent)

            for i, src_word in enumerate(src_sent):

                Z = 0.0
                scores = {}

                for j, tgt_word in enumerate(tgt_sent):

                    if tgt_word in t[src_word]:
                        s = t[src_word][tgt_word] * diagonal_prob(i, j, len_src, len_tgt)
                        scores[tgt_word] = s
                        Z += s

                if Z < EPS:
                    continue

                for tgt_word, s in scores.items():
                    c = s / Z
                    count[src_word][tgt_word] += c
                    total_tgt[tgt_word] += c

        # -----------------------------------------
        # M-Step
        # -----------------------------------------
        for src_word in count:
            for tgt_word in count[src_word]:
                if total_tgt[tgt_word] > 0:
                    t[src_word][tgt_word] = count[src_word][tgt_word] / total_tgt[tgt_word]

    return dict(t)


# =================================================
# WORD ALIGNMENT
# =================================================
def get_best_alignment(source_tokens, target_tokens, model):

    alignments = []

    for s_i, s_word in enumerate(source_tokens):
        best_prob = 0
        best_j = None

        for t_j, t_word in enumerate(target_tokens):
            prob = model.get(s_word, {}).get(t_word, 0)

            if prob > best_prob:
                best_prob = prob
                best_j = t_j

        if best_j is not None:
            alignments.append((s_i, best_j))

    return alignments


# =================================================
# TRANSLATION
# =================================================
def translate_sentence(sentence, model):

    tokens = sentence.lower().split()
    translated = []

    for word in tokens:
        if word in model and len(model[word]) > 0:
            best_target = max(model[word], key=model[word].get)
            translated.append(best_target)
        else:
            translated.append(word)

    return " ".join(translated)


# =================================================
# SAVE / LOAD
# =================================================
def save_model(model, path):
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

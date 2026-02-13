# from collections import Counter


# # =================================================
# # PHRASE EXTRACTION (Language-Agnostic)
# # =================================================
# def extract_phrases(source_tokens, target_tokens, alignments, max_len=4):

#     phrases = []

#     for start_src in range(len(source_tokens)):
#         for end_src in range(start_src, min(start_src + max_len, len(source_tokens))):

#             tgt_positions = [
#                 t for s, t in alignments
#                 if start_src <= s <= end_src
#             ]

#             if not tgt_positions:
#                 continue

#             start_tgt = min(tgt_positions)
#             end_tgt = max(tgt_positions)

#             # Alignment consistency check
#             consistent = True
#             for s, t in alignments:
#                 if start_tgt <= t <= end_tgt and not (start_src <= s <= end_src):
#                     consistent = False
#                     break

#             if consistent:
#                 src_phrase = " ".join(source_tokens[start_src:end_src + 1])
#                 tgt_phrase = " ".join(target_tokens[start_tgt:end_tgt + 1])
#                 phrases.append((src_phrase, tgt_phrase))

#     return phrases


# # =================================================
# # BUILD PHRASE TABLE FOR ANY LANGUAGE PAIR
# # =================================================
# def build_phrase_table(source_corpus, target_corpus, model, alignment_fn, max_len=4):

#     phrase_counter = Counter()

#     for src_tokens, tgt_tokens in zip(source_corpus, target_corpus):

#         alignments = alignment_fn(src_tokens, tgt_tokens, model)

#         phrases = extract_phrases(
#             src_tokens,
#             tgt_tokens,
#             alignments,
#             max_len
#         )

#         for phrase in phrases:
#             phrase_counter[phrase] += 1

#     return phrase_counter


##################----------------------------

# modules/phrase_extraction.py

from collections import defaultdict


# ---------------------------------------------------------
# Step 1: Get Viterbi word alignment from IBM Model 1
# ---------------------------------------------------------
def get_word_alignment(model, source_sentence, target_sentence):
    """
    For each source word, choose target word with highest probability.
    Returns alignment list of (src_index, tgt_index)
    """

    alignment = []

    for i, src_word in enumerate(source_sentence):
        best_prob = 0
        best_j = -1

        if src_word in model:
            for j, tgt_word in enumerate(target_sentence):
                prob = model[src_word].get(tgt_word, 0)
                if prob > best_prob:
                    best_prob = prob
                    best_j = j

        if best_j != -1:
            alignment.append((i, best_j))

    return alignment


# ---------------------------------------------------------
# Step 2: Phrase Extraction (Koehn-style simplified)
# ---------------------------------------------------------
def extract_phrases(model, source_corpus, target_corpus, max_phrase_length=3):
    """
    Academic-style phrase extraction
    """

    phrase_pairs = defaultdict(int)

    for source_sentence, target_sentence in zip(source_corpus, target_corpus):

        alignment = get_word_alignment(model, source_sentence, target_sentence)

        if not alignment:
            continue

        aligned_src = {i for i, _ in alignment}
        aligned_tgt = {j for _, j in alignment}

        # For each possible source span
        for start in range(len(source_sentence)):
            for end in range(start, min(start + max_phrase_length, len(source_sentence))):

                # Find target words aligned to this span
                tgt_indices = [
                    j for (i, j) in alignment if start <= i <= end
                ]

                if not tgt_indices:
                    continue

                tgt_start = min(tgt_indices)
                tgt_end = max(tgt_indices)

                # Consistency check
                consistent = True
                for (i, j) in alignment:
                    if tgt_start <= j <= tgt_end and not (start <= i <= end):
                        consistent = False
                        break

                if not consistent:
                    continue

                source_phrase = " ".join(source_sentence[start:end + 1])
                target_phrase = " ".join(target_sentence[tgt_start:tgt_end + 1])

                phrase_pairs[(source_phrase, target_phrase)] += 1

    # Sort by frequency
    sorted_phrases = sorted(
        phrase_pairs.items(),
        key=lambda x: x[1],
        reverse=True
    )

        #return sorted_phrases[:10]  # return top 10 phrases
        # Prefer multi-word phrases
    filtered_phrases = [
        item for item in sorted_phrases
        if len(item[0][0].split()) > 1 or len(item[0][1].split()) > 1
    ]

    # If not enough multi-word phrases, fallback to all
    if len(filtered_phrases) >= 10000:
        return filtered_phrases[:10000]
    else:
        return sorted_phrases[:10000]


from tokenizer.bpe import apply_merges, encode, decode


def build_vocab(corpus, merges, special_tokens):
    tokens = set()

    for text in corpus:
        for word in text.split():
            tokens.update(apply_merges(word, merges))

    token2id = {tok: i for i, tok in enumerate(sorted(tokens))}

    for tok in special_tokens:
        token2id[tok] = len(token2id)

    id2token = {i: t for t, i in token2id.items()}

    return token2id, id2token


def encode_ids(text, merges, token2id, BOS, EOS):
    tokens = encode(text, merges)
    return [BOS] + [token2id[t] for t in tokens] + [EOS]


def decode_ids(ids, id2token):
    tokens = [id2token[i] for i in ids]
    return decode(tokens)

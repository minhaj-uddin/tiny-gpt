from collections import Counter, defaultdict


def get_vocab(corpus):
    vocab = Counter()
    for text in corpus:
        for word in text.split():
            vocab[tuple(list(word) + ["</w>"])] += 1
    return vocab


def get_stats(vocab):
    pairs = defaultdict(int)
    for word, freq in vocab.items():
        for i in range(len(word)-1):
            pairs[(word[i], word[i+1])] += freq
    return pairs


def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = " ".join(pair)
    replacement = "".join(pair)

    for word, freq in vocab.items():
        word_str = " ".join(word)
        new_word = word_str.replace(bigram, replacement)
        new_vocab[tuple(new_word.split())] = freq

    return new_vocab


def apply_merges(word, merges):
    tokens = list(word) + ["</w>"]
    for pair in merges:
        i = 0
        while i < len(tokens)-1:
            if (tokens[i], tokens[i+1]) == pair:
                tokens[i:i+2] = ["".join(pair)]
            else:
                i += 1
    return tokens


def train_bpe(corpus, num_merges):
    vocab = get_vocab(corpus)
    merges = []

    for _ in range(num_merges):
        pairs = get_stats(vocab)
        if not pairs:
            break
        best = max(pairs, key=pairs.get)
        merges.append(best)
        vocab = merge_vocab(best, vocab)

    return merges


def encode(text, merges):
    out = []
    for word in text.split():
        out.extend(apply_merges(word, merges))
    return out


def decode(tokens):
    text = []
    for t in tokens:
        if t in ["<bos>", "<eos>", "<pad>"]:
            continue
        if t.endswith("</w>"):
            text.append(t[:-4] + " ")
        else:
            text.append(t)

    return "".join(text).strip()

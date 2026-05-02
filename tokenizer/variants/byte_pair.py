def get_vocab(text):
    vocab = {}
    for word in text.split():
        chars = tuple(list(word) + ['</w>'])
        vocab[chars] = vocab.get(chars, 0) + 1
    return vocab


def get_pair_counts(vocab):
    pairs = {}
    for word, freq in vocab.items():
        symbols = list(word)
        for i in range(len(symbols) - 1):
            pair = (symbols[i], symbols[i+1])
            pairs[pair] = pairs.get(pair, 0) + freq
    return pairs


def merge_pair(pair, vocab):
    new_vocab = {}
    bigram = pair
    replacement = ''.join(pair)

    for word, freq in vocab.items():
        new_word = []
        i = 0
        while i < len(word):
            # If we find the pair, merge it
            if i < len(word) - 1 and (word[i], word[i+1]) == bigram:
                new_word.append(replacement)
                i += 2
            else:
                new_word.append(word[i])
                i += 1

        new_vocab[tuple(new_word)] = freq

    return new_vocab


def train_bpe(text, num_merges=10):
    vocab = get_vocab(text)
    merges = []

    for _ in range(num_merges):
        pair_counts = get_pair_counts(vocab)
        if not pair_counts:
            break

        # Find most frequent pair
        best_pair = max(pair_counts, key=pair_counts.get)

        # Merge it
        vocab = merge_pair(best_pair, vocab)
        merges.append(best_pair)

    return merges, vocab


def tokenize(word, merges):
    tokens = list(word) + ['</w>']

    for pair in merges:
        i = 0
        new_tokens = []
        while i < len(tokens):
            if i < len(tokens) - 1 and (tokens[i], tokens[i+1]) == pair:
                new_tokens.append(''.join(pair))
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        tokens = new_tokens

    return tokens


# Example usage
text = "low lower newest widest"

merges, vocab = train_bpe(text, num_merges=10)

print("Learned merges:")
for m in merges:
    print(m)

print("\nTokenizing 'lowest':")
print(tokenize("lowest", merges))

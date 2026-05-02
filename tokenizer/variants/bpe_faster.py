from collections import defaultdict


def train_bpe_fast(text, num_merges=10):
    # Step 1: Build initial vocabulary
    vocab = []
    word_freq = defaultdict(int)

    for word in text.split():
        tokens = tuple(list(word) + ['</w>'])
        word_freq[tokens] += 1

    vocab = list(word_freq.items())  # [(tokens, freq)]

    # Step 2: Build initial pair counts
    pair_counts = defaultdict(int)
    pair_indices = defaultdict(set)  # pair -> set of word indices

    for i, (word, freq) in enumerate(vocab):
        for j in range(len(word) - 1):
            pair = (word[j], word[j+1])
            pair_counts[pair] += freq
            pair_indices[pair].add(i)

    merges = []

    for _ in range(num_merges):
        if not pair_counts:
            break

        # Step 3: get most frequent pair
        best_pair = max(pair_counts, key=pair_counts.get)
        merges.append(best_pair)

        affected_words = list(pair_indices[best_pair])

        # Reset this pair (it will be removed)
        pair_counts[best_pair] = 0
        pair_indices[best_pair].clear()

        new_pair_counts = defaultdict(int)
        new_pair_indices = defaultdict(set)

        # Step 4: update only affected words
        for i in affected_words:
            word, freq = vocab[i]
            new_word = []
            j = 0

            while j < len(word):
                if j < len(word) - 1 and (word[j], word[j+1]) == best_pair:
                    new_word.append(''.join(best_pair))
                    j += 2
                else:
                    new_word.append(word[j])
                    j += 1

            new_word = tuple(new_word)
            vocab[i] = (new_word, freq)

        # Step 5: rebuild counts ONLY for affected words
        for i in affected_words:
            word, freq = vocab[i]
            for j in range(len(word) - 1):
                pair = (word[j], word[j+1])
                new_pair_counts[pair] += freq
                new_pair_indices[pair].add(i)

        # Step 6: update global counts
        for pair, count in new_pair_counts.items():
            pair_counts[pair] += count
            pair_indices[pair].update(new_pair_indices[pair])

    return merges, vocab


def tokenize_fast(word, merges):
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


# Example
text = "low lower newest widest"
merges, vocab = train_bpe_fast(text, num_merges=10)

print("Merges:")
for m in merges:
    print(m)

print("\nTokenized:", tokenize_fast("lowest", merges))

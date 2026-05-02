import heapq
from collections import defaultdict

# --- Linked list node ---
class Node:
    def __init__(self, symbol):
        self.symbol = symbol
        self.prev = None
        self.next = None


# --- Build linked list from word ---
def build_linked_list(word):
    nodes = [Node(c) for c in list(word) + ['</w>']]
    for i in range(len(nodes) - 1):
        nodes[i].next = nodes[i+1]
        nodes[i+1].prev = nodes[i]
    return nodes


# --- Get all adjacent pairs from linked list ---
def get_pairs(nodes):
    pairs = []
    for node in nodes:
        if node.next:
            pairs.append((node, node.next))
    return pairs


def train_bpe_pro(text, num_merges=10):
    # Step 1: build corpus (linked lists)
    corpus = []
    freqs = []

    word_freq = defaultdict(int)
    for word in text.split():
        word_freq[word] += 1

    for word, freq in word_freq.items():
        nodes = build_linked_list(word)
        corpus.append(nodes)
        freqs.append(freq)

    # Step 2: pair counts
    pair_counts = defaultdict(int)
    pair_nodes = defaultdict(list)

    for i, nodes in enumerate(corpus):
        for left, right in get_pairs(nodes):
            pair = (left.symbol, right.symbol)
            pair_counts[pair] += freqs[i]
            pair_nodes[pair].append((i, left))

    # Step 3: max heap (negative for max behavior)
    heap = [(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(heap)

    merges = []

    for _ in range(num_merges):
        if not heap:
            break

        # Get best pair (lazy cleanup)
        while heap:
            neg_count, pair = heapq.heappop(heap)
            if pair_counts[pair] == -neg_count:
                break
        else:
            break

        merges.append(pair)

        # Step 4: merge all occurrences
        occurrences = pair_nodes[pair]
        pair_counts[pair] = 0
        pair_nodes[pair] = []

        for word_idx, left_node in occurrences:
            right_node = left_node.next

            # Skip if already changed
            if not right_node or left_node.symbol + right_node.symbol != ''.join(pair):
                continue

            # Create merged node
            merged = Node(left_node.symbol + right_node.symbol)

            # Relink
            prev_node = left_node.prev
            next_node = right_node.next

            if prev_node:
                prev_node.next = merged
                merged.prev = prev_node
            if next_node:
                next_node.prev = merged
                merged.next = next_node

            # Update counts: remove old pairs, add new pairs
            for neighbor in [(left_node.prev, left_node),
                             (right_node, right_node.next)]:
                if neighbor[0] and neighbor[1]:
                    old_pair = (neighbor[0].symbol, neighbor[1].symbol)
                    pair_counts[old_pair] -= freqs[word_idx]

            for neighbor in [(merged.prev, merged),
                             (merged, merged.next)]:
                if neighbor[0] and neighbor[1]:
                    new_pair = (neighbor[0].symbol, neighbor[1].symbol)
                    pair_counts[new_pair] += freqs[word_idx]
                    heapq.heappush(heap, (-pair_counts[new_pair], new_pair))
                    pair_nodes[new_pair].append((word_idx, neighbor[0]))

        # push updated pair back (lazy)
        heapq.heappush(heap, (-pair_counts[pair], pair))

    return merges


def tokenize_pro(word, merges):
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
merges = train_bpe_pro(text, num_merges=10)

print("Merges:")
for m in merges:
    print(m)

print("\nTokenized:", tokenize_pro("lowest", merges))

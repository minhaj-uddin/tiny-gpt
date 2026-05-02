import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

# Model
n_embd = 64
n_head = 2
n_layer = 2
block_size = 32
dropout = 0.1

# Training
batch_size = 16
lr = 3e-4
max_steps = 2000

# Tokenizer
num_merges = 200
special_tokens = ["<pad>", "<bos>", "<eos>"]

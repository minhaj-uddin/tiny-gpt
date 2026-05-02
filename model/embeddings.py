import torch
import torch.nn as nn
from config import n_embd, block_size


class Embeddings(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token = nn.Embedding(vocab_size, n_embd)
        self.pos = nn.Embedding(block_size, n_embd)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        return self.token(x)

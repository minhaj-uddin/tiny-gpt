import torch.nn as nn
from model.block import Block
from model.embeddings import Embeddings
from config import n_layer, n_head, n_embd


class GPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.emb = Embeddings(vocab_size)
        self.blocks = nn.Sequential(*[Block(n_head) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)

    def forward(self, x, targets=None):
        x = self.emb(x)
        x = self.blocks(x)
        x = self.ln(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = nn.functional.cross_entropy(logits, targets)

        return logits, loss

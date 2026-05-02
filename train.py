import os
import json
import torch

from config import *
from data.dataset import load_localstories
from tokenizer.utils import build_vocab, encode_ids
from tokenizer.bpe import train_bpe
from model.gpt import GPT


# =========================
# 1. LOAD DATA
# =========================
corpus = load_localstories()

# =========================
# 2. TRAIN TOKENIZER
# =========================
merges = train_bpe(corpus, num_merges)
token2id, id2token = build_vocab(corpus, merges, special_tokens)

BOS = token2id["<bos>"]
EOS = token2id["<eos>"]

# =========================
# 3. ENCODE DATASET
# =========================
encoded = []
for text in corpus:
    encoded.extend(encode_ids(text, merges, token2id, BOS, EOS))

data = torch.tensor(encoded, dtype=torch.long)


# =========================
# 4. BATCH FUNCTION
# =========================
def get_batch():
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


# =========================
# 5. MODEL + OPTIMIZER
# =========================
model = GPT(len(token2id)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

# =========================
# 6. TRAIN LOOP
# =========================
for step in range(max_steps):

    xb, yb = get_batch()
    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    optimizer.step()

    if step % 100 == 0:
        print(f"step {step} | loss {loss.item():.4f}")

# =========================
# 7. SAVE ARTIFACTS
# =========================
os.makedirs("artifacts", exist_ok=True)
torch.save(model.state_dict(), "artifacts/model.pt")

with open("artifacts/tokenizer.json", "w") as f:
    json.dump({"merges": merges, "token2id": token2id}, f)

print("\nSaved model + tokenizer to artifacts/")

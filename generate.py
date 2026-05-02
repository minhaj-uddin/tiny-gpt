import sys
import torch
import json
import torch.nn.functional as F

from config import *
from model.gpt import GPT
from tokenizer.bpe import encode
from tokenizer.utils import decode_ids

# =========================
# 1. LOAD ARTIFACTS
# =========================
with open("artifacts/tokenizer.json", "r") as f:
    data = json.load(f)

merges = [tuple(m) for m in data["merges"]]
token2id = data["token2id"]
id2token = {int(k): v for v, k in token2id.items()}

BOS = token2id["<bos>"]
EOS = token2id["<eos>"]

vocab_size = len(token2id)

# =========================
# 2. LOAD MODEL
# =========================
model = GPT(vocab_size).to(device)
model.load_state_dict(torch.load("artifacts/model.pt", map_location=device))
model.eval()


# =========================
# 3. ENCODER
# =========================
def encode_ids(text):
    tokens = encode(text, merges)
    return [BOS] + [token2id[t] for t in tokens] + [EOS]


# =========================
# 4. GENERATION
# =========================
@torch.no_grad()
def generate(model, idx, max_new_tokens):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_token], dim=1)

    return idx


# =========================
# 5. CLI RUN
# =========================
if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Once upon"
    ids = encode_ids(prompt)

    x = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
    out = generate(model, x, 50)[0].tolist()

    print("\n=== GENERATED ===\n")
    print(decode_ids(out, id2token))

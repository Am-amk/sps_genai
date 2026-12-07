# Notebook cell 2
import re
import math
import time
from collections import Counter

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------- reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------- device selection
# Set to "cpu", "cuda" or "mps" to force a backend; leave None to auto-detect.
DEVICE_OVERRIDE = None

def pick_device(override=None):
    """Return the best available torch.device, or the one the user asked for."""
    if override is not None:
        return torch.device(override)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

device = pick_device(DEVICE_OVERRIDE)

# ---------------------------------------------------------------- training budget
# Number of optimiser steps. The default gives readable text in a few minutes.
# Drop to ~800 for a very quick smoke test, raise to ~8000 for noticeably better text.
TRAIN_STEPS = 1000

print(f"PyTorch {torch.__version__}")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
elif device.type == "mps":
    print("  Apple-silicon GPU (Metal Performance Shaders)")
else:
    print("  No GPU detected - running on CPU (slower, but everything still works).")
print(f"Training budget: {TRAIN_STEPS} steps")


# Notebook cell 4
import os
import urllib.request

GUTENBERG_URL = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
CACHE_PATH = "monte_cristo.txt"

# Cache locally so re-running the notebook does not hammer Project Gutenberg.
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "r", encoding="utf-8") as fh:
        raw_text = fh.read()
    print(f"Loaded cached copy from {CACHE_PATH}")
else:
    with urllib.request.urlopen(GUTENBERG_URL, timeout=60) as resp:
        raw_text = resp.read().decode("utf-8")
    with open(CACHE_PATH, "w", encoding="utf-8") as fh:
        fh.write(raw_text)
    print(f"Downloaded and cached to {CACHE_PATH}")

print(f"Full file: {len(raw_text):,} characters")

# Keep only the novel itself: from the first chapter heading to the last one.
start_idx = raw_text.find("Chapter 1")
end_idx = raw_text.rfind("Chapter 5")
text = raw_text[start_idx:end_idx]

print(f"After stripping the Gutenberg header/footer: {len(text):,} characters")
print(f"  (dropped {len(raw_text) - len(text):,} characters of licence boilerplate)")


# Notebook cell 5
print("--- First 600 characters of the novel " + "-" * 30)
print(text[:600])
print("\n--- A sample from the middle " + "-" * 36)
print(text[len(text) // 2 : len(text) // 2 + 600])


# Notebook cell 7
sample_before = text[500:760]

# 1) drop every character that is not a letter, digit or whitespace
clean_text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
# 2) case-fold
clean_text = clean_text.lower()
# 3) split on any run of whitespace
tokens = clean_text.split()

print("BEFORE cleaning:")
print(repr(sample_before))
print("\nAFTER cleaning:")
print(repr(re.sub(r"[^a-zA-Z0-9\s]", "", sample_before).lower()))

print("\n" + "=" * 70)
print(f"Total tokens (corpus length) : {len(tokens):,}")
print(f"Unique tokens (vocabulary)   : {len(set(tokens)):,}")
print(f"Type/token ratio             : {len(set(tokens)) / len(tokens):.4f}")
print(f"\nFirst 25 tokens: {tokens[:25]}")


# Notebook cell 9
counter = Counter(tokens)
freqs_sorted = np.array([c for _, c in counter.most_common()])
total_tokens = freqs_sorted.sum()

fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# --- (1) the 20 most frequent words -------------------------------------------
top20 = counter.most_common(20)
words, counts = zip(*top20)
axes[0, 0].barh(range(len(words))[::-1], counts, color="steelblue")
axes[0, 0].set_yticks(range(len(words))[::-1])
axes[0, 0].set_yticklabels(words)
axes[0, 0].set_xlabel("occurrences")
axes[0, 0].set_title("Top 20 most frequent words")

# --- (2) Zipf's law -----------------------------------------------------------
ranks = np.arange(1, len(freqs_sorted) + 1)
axes[0, 1].loglog(ranks, freqs_sorted, lw=1.6, color="darkorange", label="observed")
# ideal Zipf reference: f(r) = f(1) / r
axes[0, 1].loglog(ranks, freqs_sorted[0] / ranks, "k--", lw=1, label="ideal Zipf  f ∝ 1/rank")
axes[0, 1].set_xlabel("word rank (log)")
axes[0, 1].set_ylabel("frequency (log)")
axes[0, 1].set_title("Zipf's law: frequency vs rank")
axes[0, 1].legend()

# --- (3) cumulative coverage --------------------------------------------------
coverage = np.cumsum(freqs_sorted) / total_tokens
axes[1, 0].plot(ranks, coverage * 100, lw=2, color="seagreen")
for k in (1000, 5000, 9998):
    if k < len(coverage):
        pct = coverage[k - 1] * 100
        axes[1, 0].plot([k, k], [0, pct], ":", color="grey", lw=1)
        axes[1, 0].annotate(f"{k:,} words → {pct:.1f}%", xy=(k, pct),
                            xytext=(k * 1.05, pct - 9), fontsize=9)
axes[1, 0].set_xscale("log")
axes[1, 0].set_xlabel("vocabulary size (log)")
axes[1, 0].set_ylabel("% of corpus covered")
axes[1, 0].set_title("Cumulative coverage vs vocabulary size")
axes[1, 0].set_ylim(0, 102)
axes[1, 0].grid(alpha=0.3)

# --- (4) word-length distribution ---------------------------------------------
lengths = [len(w) for w in tokens]
axes[1, 1].hist(lengths, bins=range(1, 20), color="indianred", edgecolor="white", align="left")
axes[1, 1].axvline(np.mean(lengths), color="k", ls="--",
                   label=f"mean = {np.mean(lengths):.2f} chars")
axes[1, 1].set_xlabel("word length (characters)")
axes[1, 1].set_ylabel("count")
axes[1, 1].set_title("Word-length distribution")
axes[1, 1].legend()

plt.tight_layout()
plt.show()

hapax = sum(1 for c in counter.values() if c == 1)
print(f"Words appearing exactly once (hapax legomena): {hapax:,}"
      f"  ({hapax / len(counter):.1%} of the vocabulary, but only "
      f"{hapax / total_tokens:.2%} of all tokens)")
print("--> This is the key insight: most *distinct* words are rare, "
      "but most *token occurrences* come from a small set of common words.")


# Notebook cell 11
VOCAB_SIZE = 10_000

# 9,998 real words + <PAD> + <UNK> = VOCAB_SIZE
vocab = {word: idx + 2 for idx, (word, _) in enumerate(counter.most_common(VOCAB_SIZE - 2))}
vocab["<PAD>"] = 0
vocab["<UNK>"] = 1
inv_vocab = {idx: word for word, idx in vocab.items()}

# Encode the whole corpus: every token becomes an integer.
encoded = [vocab.get(word, vocab["<UNK>"]) for word in tokens]

n_unk = sum(1 for i in encoded if i == 1)
print(f"Vocabulary size : {len(vocab):,}")
print(f"Encoded corpus  : {len(encoded):,} token ids")
print(f"<UNK> rate      : {n_unk / len(encoded):.2%}  "
      f"(= how often the model sees a word it cannot name)")

print("\nSample of the mapping (word -> id):")
for word in ["the", "count", "monte", "cristo", "dantes", "zzzznotaword"]:
    idx = vocab.get(word, 1)
    tag = "" if word in vocab else "   <- not in vocab, falls back to <UNK>"
    print(f"  {word:>14s} -> {idx:5d}{tag}")

print("\nRound-trip check (encode then decode the first 15 tokens):")
print("  original :", " ".join(tokens[:15]))
print("  ids      :", encoded[:15])
print("  decoded  :", " ".join(inv_vocab[i] for i in encoded[:15]))


# Notebook cell 13
SEQ_LEN = 30
BATCH_SIZE = 16


class TextDataset(Dataset):
    """Sliding windows over a flat list of token ids.

    Item i is the pair (tokens[i : i+SEQ_LEN], tokens[i+1 : i+SEQ_LEN+1]).
    """

    def __init__(self, data):
        self.data = data

    def __len__(self):
        # -SEQ_LEN so the shifted target never runs off the end of the list
        return len(self.data) - SEQ_LEN

    def __getitem__(self, idx):
        return (
            torch.tensor(self.data[idx : idx + SEQ_LEN], dtype=torch.long),
            torch.tensor(self.data[idx + 1 : idx + SEQ_LEN + 1], dtype=torch.long),
        )


# Hold out the last 5% of the corpus so we can tell memorisation from generalisation.
split = int(0.95 * len(encoded))
train_dataset = TextDataset(encoded[:split])
val_dataset = TextDataset(encoded[split:])

# Worker processes + pinned memory pay off on CUDA; on CPU/MPS they usually cost more
# than they save for a dataset this small.
NUM_WORKERS = 2 if device.type == "cuda" else 0
PIN_MEMORY = device.type == "cuda"

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True,
    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=True,
    num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
)

print(f"Training windows   : {len(train_dataset):,}  ({len(train_loader):,} batches/epoch)")
print(f"Validation windows : {len(val_dataset):,}  ({len(val_loader):,} batches)")


# Notebook cell 15
example_inputs, example_targets = next(iter(train_loader))

print(f"inputs  shape: {tuple(example_inputs.shape)}   (batch, sequence)")
print(f"targets shape: {tuple(example_targets.shape)}")
print(f"dtype: {example_inputs.dtype}\n")

x0, y0 = example_inputs[0], example_targets[0]
print(f"{'pos':>4}  {'input id':>9}  {'input word':<16}  {'target id':>9}  {'target word':<16}")
print("-" * 68)
for pos in range(10):
    print(f"{pos:>4}  {x0[pos].item():>9}  {inv_vocab[x0[pos].item()]:<16}"
          f"  {y0[pos].item():>9}  {inv_vocab[y0[pos].item()]:<16}")
print("   ...")

print("\ninput  text:", " ".join(inv_vocab[i.item()] for i in x0))
print("target text:", " ".join(inv_vocab[i.item()] for i in y0))

shifted_ok = torch.equal(x0[1:], y0[:-1])
print(f"\nTarget == input shifted left by one?  {shifted_ok}")
assert shifted_ok, "Off-by-one in the dataset! Training would not work."


# Notebook cell 17
# The mask is built with a broadcasting trick. Two 1-D ranges, reshaped into a
# column and a row, compare elementwise into a full 2-D matrix:
i = torch.arange(5).unsqueeze(1)   # shape (5, 1) - the "destination" / query position
j = torch.arange(5).unsqueeze(0)   # shape (1, 5) - the "source" / key position

print("i (queries, column vector):\n", i)
print("\nj (keys, row vector):\n", j)
print("\ni >= j  broadcasts to a (5, 5) lower-triangular matrix:\n", (i >= j).int())


# Notebook cell 18
def causal_attention_mask(n_dest, n_src, device):
    """True where attention is ALLOWED (query i may look at key j iff j <= i)."""
    i = torch.arange(n_dest, device=device).unsqueeze(1)
    j = torch.arange(n_src, device=device).unsqueeze(0)
    return i >= j


demo_mask = causal_attention_mask(8, 8, device)
print("Causal mask for a length-8 sequence (1 = may attend, 0 = blocked):\n")
print("       " + "".join(f"k{j} " for j in range(8)))
for q in range(8):
    row = "".join(f" {v}  " for v in demo_mask[q].int().tolist())
    print(f"  q{q}  {row}  <- position {q} may look at {q + 1} of 8 positions")

print(f"\nAllowed pairs: {demo_mask.sum().item()} of {demo_mask.numel()} "
      f"({demo_mask.float().mean().item():.0%}) - a causal model does roughly "
      "half the attention work of a bidirectional one.")


# Notebook cell 19
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

# --- (1) the mask itself, at the real sequence length -------------------------
full_mask = causal_attention_mask(SEQ_LEN, SEQ_LEN, torch.device("cpu")).int().numpy()
im0 = axes[0].imshow(full_mask, cmap="Greys_r", interpolation="nearest")
axes[0].set_title(f"Causal mask ({SEQ_LEN}x{SEQ_LEN})\nwhite = allowed, black = blocked")
axes[0].set_xlabel("key position j  (attending TO)")
axes[0].set_ylabel("query position i  (attending FROM)")
plt.colorbar(im0, ax=axes[0], fraction=0.046)

# --- (2) random attention scores BEFORE masking -------------------------------
torch.manual_seed(0)
scores = torch.randn(SEQ_LEN, SEQ_LEN)
unmasked = torch.softmax(scores, dim=-1).numpy()
im1 = axes[1].imshow(unmasked, cmap="viridis", interpolation="nearest")
axes[1].set_title("Attention WITHOUT the mask\n(every position sees the future)")
axes[1].set_xlabel("key position j")
axes[1].set_ylabel("query position i")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

# --- (3) the same scores AFTER masking ----------------------------------------
allowed = causal_attention_mask(SEQ_LEN, SEQ_LEN, torch.device("cpu"))
masked_scores = scores.masked_fill(~allowed, float("-inf"))
masked = torch.softmax(masked_scores, dim=-1).numpy()
im2 = axes[2].imshow(masked, cmap="viridis", interpolation="nearest")
axes[2].set_title("Attention WITH the mask\n(strictly lower-triangular)")
axes[2].set_xlabel("key position j")
axes[2].set_ylabel("query position i")
plt.colorbar(im2, ax=axes[2], fraction=0.046)

plt.tight_layout()
plt.show()

print(f"Row 0 of the masked attention sums to {masked[0].sum():.4f} "
      f"and puts {masked[0, 0]:.0%} of its weight on position 0 - "
      "the first token can only ever attend to itself.")
print(f"Every row still sums to 1.0 (max deviation "
      f"{np.abs(masked.sum(axis=1) - 1).max():.2e}): masking redistributes "
      "attention, it does not discard it.")


# Notebook cell 21
class TokenAndPositionEmbedding(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(max_len, embed_dim)

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        pos_embeddings = self.pos_emb(positions)
        token_embeddings = self.token_emb(x)
        return token_embeddings + pos_embeddings


# Notebook cell 23
class TransformerBlock(nn.Module):
    def __init__(self, num_heads, embed_dim, ff_dim, dropout_rate=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout_rate, batch_first=True
        )
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.dropout_1 = nn.Dropout(dropout_rate)

        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout_rate),
        )
        self.ln_2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        seq_len = x.size(1)

        # `allowed[i, j]` is True when query i may attend to key j.
        allowed = causal_attention_mask(seq_len, seq_len, x.device)
        # nn.MultiheadAttention wants the OPPOSITE polarity: True == "block this".
        attn_output, attn_weights = self.attn(
            x, x, x,
            attn_mask=~allowed,
            need_weights=True,
            average_attn_weights=True,   # average over heads -> (batch, seq, seq)
        )

        # sub-layer 1: attention + residual + norm
        x = self.ln_1(x + self.dropout_1(attn_output))
        # sub-layer 2: feed-forward + residual + norm
        x = self.ln_2(x + self.ffn(x))
        return x, attn_weights


# Notebook cell 25
class GPT(nn.Module):
    def __init__(self, max_len, vocab_size, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.embed = TokenAndPositionEmbedding(max_len, vocab_size, embed_dim)
        self.transformer = TransformerBlock(num_heads, embed_dim, ff_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.embed(x)                     # (B, L) -> (B, L, D)
        x, attn_weights = self.transformer(x) # (B, L, D)
        logits = self.lm_head(x)              # (B, L, vocab_size)
        return logits, attn_weights


# Notebook cell 26
EMBED_DIM = 256
NUM_HEADS = 8
FF_DIM = 512

model = GPT(SEQ_LEN, VOCAB_SIZE, EMBED_DIM, NUM_HEADS, FF_DIM).to(device)

# --- where do the parameters actually live? -----------------------------------
groups = {
    "token embedding":    model.embed.token_emb,
    "position embedding": model.embed.pos_emb,
    "attention":          model.transformer.attn,
    "feed-forward":       model.transformer.ffn,
    "layer norms":        nn.ModuleList([model.transformer.ln_1, model.transformer.ln_2]),
    "lm head":            model.lm_head,
}
total = sum(p.numel() for p in model.parameters())

print(f"{'component':<22} {'parameters':>12}   share")
print("-" * 50)
for name, module in groups.items():
    n = sum(p.numel() for p in module.parameters())
    print(f"{name:<22} {n:>12,}   {n / total:>5.1%}")
print("-" * 50)
print(f"{'TOTAL':<22} {total:>12,}")
print(f"\nTrainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
print("Note how much of a small LM is just the embedding + output table - that is the "
      "cost of a 10,000-word vocabulary.")

# --- shape sanity check before we commit to training --------------------------
model.eval()
with torch.no_grad():
    probe_logits, probe_attn = model(example_inputs[:2].to(device))
print(f"\nforward() check:")
print(f"  input   {tuple(example_inputs[:2].shape)}")
print(f"  logits  {tuple(probe_logits.shape)}  (batch, seq_len, vocab_size)")
print(f"  attn    {tuple(probe_attn.shape)}  (batch, seq_len, seq_len)")
assert probe_logits.shape == (2, SEQ_LEN, VOCAB_SIZE)
print("  OK")


# Notebook cell 28
from tqdm.auto import tqdm


@torch.no_grad()
def evaluate(model, loader, criterion, device, max_batches=40):
    """Average cross-entropy on a held-out loader."""
    model.eval()
    total, n = 0.0, 0
    for i, (inputs, targets) in enumerate(loader):
        if i >= max_batches:
            break
        logits, _ = model(inputs.to(device))
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.to(device).reshape(-1))
        total += loss.item()
        n += 1
    model.train()
    return total / max(n, 1)


def train_gpt(model, train_loader, val_loader, optimizer, criterion, device,
              total_steps, eval_every=250):
    """Train for `total_steps` optimiser steps, recording history for plotting."""
    model.to(device)
    model.train()

    history = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
    running, step = [], 0
    start = time.time()

    pbar = tqdm(total=total_steps, ncols=110, desc="training")
    while step < total_steps:
        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=PIN_MEMORY)
            targets = targets.to(device, non_blocking=PIN_MEMORY)

            optimizer.zero_grad()
            logits, _ = model(inputs)
            loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            loss.backward()
            # Clipping keeps a rare bad batch from blowing up the run.
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running.append(loss.item())
            step += 1
            pbar.update(1)

            if step % 25 == 0:
                avg = float(np.mean(running[-25:]))
                history["step"].append(step)
                history["train_loss"].append(avg)
                pbar.set_postfix({"loss": f"{avg:.3f}", "ppl": f"{math.exp(avg):7.1f}"})

            if step % eval_every == 0 or step == total_steps:
                vl = evaluate(model, val_loader, criterion, device)
                history["val_step"].append(step)
                history["val_loss"].append(vl)

            if step >= total_steps:
                break
    pbar.close()

    print(f"Finished {step} steps in {time.time() - start:.0f}s on {device}")
    return history


# Notebook cell 29
LEARNING_RATE = 3e-4

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
# ignore_index=0 means <PAD> positions never contribute to the loss.
criterion = nn.CrossEntropyLoss(ignore_index=0)

print(f"Training for {TRAIN_STEPS} steps on {device} "
      f"(batch {BATCH_SIZE} x seq {SEQ_LEN} = {BATCH_SIZE * SEQ_LEN:,} predictions/step)")
print(f"Random-guess baseline: loss = ln({VOCAB_SIZE:,}) = {math.log(VOCAB_SIZE):.2f}, "
      f"perplexity = {VOCAB_SIZE:,}\n")

history = train_gpt(
    model, train_loader, val_loader, optimizer, criterion, device,
    total_steps=TRAIN_STEPS, eval_every=250,
)

final_train = history["train_loss"][-1]
final_val = history["val_loss"][-1]
print(f"\nFinal train loss {final_train:.3f}  (perplexity {math.exp(final_train):.1f})")
print(f"Final   val loss {final_val:.3f}  (perplexity {math.exp(final_val):.1f})")
print(f"Perplexity improved {VOCAB_SIZE / math.exp(final_val):.0f}x over random guessing.")


from pathlib import Path

output = Path(__file__).resolve().parent

torch.save({
    "model_state_dict": {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
    },
    "vocab": vocab,
    "inv_vocab": inv_vocab,
    "seq_len": SEQ_LEN,
    "vocab_size": VOCAB_SIZE,
    "embed_dim": EMBED_DIM,
    "num_heads": NUM_HEADS,
    "ff_dim": FF_DIM,
    "history": history
}, output / "gpt_base.pt")

print("Base model saved successfully.")

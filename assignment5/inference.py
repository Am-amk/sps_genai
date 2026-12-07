import re
from pathlib import Path
from functools import lru_cache

import torch
from torch.distributions import Categorical
from assignment5.gpt_model import GPT

ROOT = Path(__file__).resolve().parent

@lru_cache(maxsize=2)
def load_model(use_rl):
    filename = "gpt_rl.pt" if use_rl else "gpt_base.pt"

    c = torch.load(
        ROOT / filename,
        map_location="cpu",
        weights_only=True
    )

    model = GPT(
        c["seq_len"],
        c["vocab_size"],
        c["embed_dim"],
        c["num_heads"],
        c["ff_dim"]
    )

    model.load_state_dict(c["model_state_dict"])
    model.eval()

    return model, c

@torch.no_grad()
def generate(prompt, use_rl=True):
    model, c = load_model(use_rl)
    vocab = c["vocab"]
    inv_vocab = c["inv_vocab"]

    words = re.findall(r"[a-z]+", prompt.lower())
    ids = [vocab.get(w, 1) for w in words]

    if not ids:
        raise ValueError("Prompt must contain words.")

    context = torch.tensor(
        [ids[-c["seq_len"]:]],
        dtype=torch.long
    )

    generated = []

    for _ in range(8):
        logits, _ = model(context[:, -c["seq_len"]:])
        logits = logits[:, -1, :].clone()
        logits[:, :2] = float("-inf")

        action = Categorical(logits=logits).sample()

        generated.append(inv_vocab[action.item()])

        context = torch.cat(
            [context, action.unsqueeze(1)], dim=1
        )

    return {
        "prompt": prompt,
        "generated_text": " ".join(generated),
        "model": "RL GPT" if use_rl else "Base GPT",
        "format_compliant": generated[0] == "indeed",
        "generated_words": len(generated)
    }

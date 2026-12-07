import json
import random
from pathlib import Path

import torch
from torch.distributions import Categorical
from gpt_model import GPT

ROOT = Path(__file__).resolve().parent

torch.manual_seed(42)
random.seed(42)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

c = torch.load(
    ROOT / "gpt_base.pt",
    map_location="cpu",
    weights_only=True
)

vocab = c["vocab"]
inv_vocab = c["inv_vocab"]

model = GPT(
    c["seq_len"], c["vocab_size"],
    c["embed_dim"], c["num_heads"], c["ff_dim"]
).to(device)

model.load_state_dict(c["model_state_dict"])
model.eval()

START = vocab["indeed"]
END = vocab["farewell"]

TRAIN_PROMPTS = [
    "he said", "the man", "my dear",
    "she was", "i think", "the count"
]

TEST_PROMPTS = [
    "you know", "my friend", "he replied",
    "the young man", "i believe"
]

LENGTH = 8

def reward(tokens):
    first = tokens[:, 0] == START
    last = tokens[:, -1] == END

    return (
        5.0 * first.float()
        + 15.0 * last.float()
        + 10.0 * (first & last).float()
        + 2.0 * (tokens == END).any(dim=1).float()
    )

def rollout(prompt, batch_size):
    ids = [vocab.get(w, 1) for w in prompt.split()]
    context = torch.tensor(
        [ids] * batch_size, device=device
    )

    actions = []
    log_probs = []

    for _ in range(LENGTH):
        logits, _ = model(context[:, -c["seq_len"]:])
        logits = logits[:, -1, :].clone()
        logits[:, :2] = float("-inf")

        dist = Categorical(logits=logits)
        action = dist.sample()

        actions.append(action)
        log_probs.append(dist.log_prob(action))

        context = torch.cat(
            [context, action.unsqueeze(1)], dim=1
        )

    return (
        torch.stack(actions, dim=1),
        torch.stack(log_probs, dim=1)
    )

@torch.no_grad()
def evaluate():
    outputs = []

    for prompt in TEST_PROMPTS:
        tokens, _ = rollout(prompt, 20)

        for row in tokens.cpu().tolist():
            outputs.append({
                "prompt": prompt,
                "response": " ".join(inv_vocab[i] for i in row),
                "correct_start": row[0] == START,
                "correct_end": row[-1] == END
            })

    n = len(outputs)

    return {
        "samples": n,
        "start_rate": sum(
            x["correct_start"] for x in outputs
        ) / n,
        "end_rate": sum(
            x["correct_end"] for x in outputs
        ) / n,
        "format_rate": sum(
            x["correct_start"] and x["correct_end"]
            for x in outputs
        ) / n,
        "examples": outputs
    }

print("Device:", device)

torch.manual_seed(123)
before = evaluate()

print("BEFORE RL:", {
    k: v for k, v in before.items() if k != "examples"
})

torch.manual_seed(42)

optimizer = torch.optim.Adam(
    model.parameters(), lr=1e-4
)

history = []

for step in range(1, 1001):
    prompt = random.choice(TRAIN_PROMPTS)

    tokens, log_probs = rollout(prompt, 16)
    rewards = reward(tokens)

    loss = -(log_probs.sum(dim=1) * rewards).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )
    optimizer.step()

    history.append(rewards.mean().item())

    if step % 25 == 0:
        print(
            f"Step {step}/1000 | "
            f"Mean reward: {rewards.mean().item():.2f}",
            flush=True
        )

torch.manual_seed(123)
after = evaluate()

print("AFTER RL:", {
    k: v for k, v in after.items() if k != "examples"
})

c["model_state_dict"] = {
    k: v.detach().cpu()
    for k, v in model.state_dict().items()
}

torch.save(c, ROOT / "gpt_rl.pt")

results = {
    "before": before,
    "after": after,
    "reward_history": history,
    "training_steps": 1000,
    "batch_size": 16,
    "learning_rate": 0.0001,
    "generated_words": LENGTH
}

(ROOT / "rl_results.json").write_text(
    json.dumps(results, indent=2)
)

print("RL model and evaluation results saved.")

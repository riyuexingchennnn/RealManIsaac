"""Train task-specific or language-conditioned visual-action behavior cloning."""
import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
TOKEN_PATTERN = re.compile(r"[a-z]+|[0-9]+")


@dataclass
class Episode:
    image: np.ndarray
    state: np.ndarray
    action: np.ndarray
    task_name: str
    instruction: str
    source: str


class LanguageConditionedPolicy(nn.Module):
    def __init__(self, vocabulary_size, state_dim=14, action_dim=14, token_dim=32):
        super().__init__()
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.text_encoder = nn.Embedding(vocabulary_size, token_dim, padding_idx=0)
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, 64), nn.ReLU())
        self.action_head = nn.Sequential(
            nn.Linear(64 * 4 * 4 + token_dim + 64, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, action_dim),
        )

    def forward(self, image, state, task_tokens):
        visual = self.image_encoder(image)
        task_mask = task_tokens.ne(0).unsqueeze(-1)
        task_embedding = self.text_encoder(task_tokens)
        task_summary = (task_embedding * task_mask).sum(dim=1) / task_mask.sum(dim=1).clamp_min(1)
        proprioception = self.state_encoder(state)
        return self.action_head(torch.cat((visual, task_summary, proprioception), dim=-1))


def tokenize(instruction):
    return TOKEN_PATTERN.findall(instruction.lower())


def load_episodes(input_dir):
    episodes = []
    for path in sorted(input_dir.rglob("episode_*.npz")):
        result_path = path.parent / "results.json"
        if not result_path.is_file():
            raise FileNotFoundError(f"Missing collection results for {path}")
        results = json.loads(result_path.read_text(encoding="utf-8"))
        episode_index = int(path.stem.removeprefix("episode_"))
        matches = [row for row in results.get("episodes", [])
                   if int(row.get("episode", -1)) == episode_index]
        if len(matches) != 1 or not matches[0].get("success"):
            raise ValueError(f"Expected a successful result row for {path}")
        task_name = results.get("task", "sort")
        instruction = results.get("task_instruction", "")
        with np.load(path, allow_pickle=False) as data:
            image, state, action = data["image"].copy(), data["state"].copy(), data["action"].copy()
        if (image.dtype != np.uint8 or image.shape != (len(state), 128, 128, 3)
                or state.shape != action.shape or state.ndim != 2 or state.shape[1] != 14
                or not len(state) or not np.isfinite(state).all() or not np.isfinite(action).all()):
            raise ValueError(f"Invalid training episode {path}")
        state[:, [6, 13]] = np.clip(state[:, [6, 13]], 0, 1)
        episodes.append(Episode(image, state, action, task_name, instruction,
                                path.relative_to(ROOT).as_posix()))
    if not episodes:
        raise ValueError(f"No recorded NPZ demonstrations under {input_dir}")
    return episodes


def build_vocabulary(episodes):
    words = sorted({word for episode in episodes for word in tokenize(episode.instruction)})
    return {word: index + 2 for index, word in enumerate(words)}


def encode_instruction(instruction, vocabulary, max_tokens=32):
    ids = [vocabulary.get(word, 1) for word in tokenize(instruction)[:max_tokens]]
    return np.pad(np.asarray(ids, dtype=np.int64), (0, max_tokens-len(ids)))


def split_episodes(episodes, task_filter, seed):
    selected = [episode for episode in episodes
                if task_filter == "all" or episode.task_name == task_filter]
    if not selected:
        raise ValueError(f"No demonstrations found for task {task_filter!r}")
    groups = {}
    for episode in selected:
        groups.setdefault(episode.task_name, []).append(episode)
    training, validation = [], []
    for task_name, group in sorted(groups.items()):
        random.Random(seed + sum(map(ord, task_name))).shuffle(group)
        split = max(1, round(len(group) * 0.1)) if len(group) > 1 else 0
        validation.extend(group[:split])
        training.extend(group[split:])
    if not validation:
        validation = training
    return selected, training, validation


def sample_batch(episodes, batch_size, vocabulary, device, rng):
    images, states, actions, texts = [], [], [], []
    for _ in range(batch_size):
        episode = rng.choice(episodes)
        frame = rng.randrange(len(episode.state))
        images.append(episode.image[frame])
        states.append(episode.state[frame])
        actions.append(episode.action[frame])
        texts.append(encode_instruction(episode.instruction, vocabulary))
    image = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32).div_(255)
    state = torch.from_numpy(np.stack(states)).to(device=device, dtype=torch.float32)
    action = torch.from_numpy(np.stack(actions)).to(device=device, dtype=torch.float32)
    tokens = torch.from_numpy(np.stack(texts)).to(device=device)
    return image, state, action, tokens


def evaluate(model, episodes, vocabulary, device, seed, batches=4, batch_size=64):
    model.eval()
    rng = random.Random(seed)
    losses = []
    with torch.inference_mode():
        for _ in range(batches):
            image, state, action, tokens = sample_batch(episodes, batch_size, vocabulary, device, rng)
            losses.append(F.mse_loss(model(image, state, tokens), action).item())
    model.train()
    return float(np.mean(losses))


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    all_episodes = load_episodes(args.input.resolve())
    selected, training, validation = split_episodes(all_episodes, args.task, args.seed)
    vocabulary = build_vocabulary(selected)
    task_names = sorted({episode.task_name for episode in selected})
    model = LanguageConditionedPolicy(len(vocabulary) + 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    metrics_path = args.output / "training_metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "train_mse", "validation_mse"))
        writer.writeheader()
        model.train()
        for step in range(1, args.steps + 1):
            image, state, action, tokens = sample_batch(training, args.batch_size, vocabulary, device, rng)
            loss = F.mse_loss(model(image, state, tokens), action)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                validation_loss = evaluate(model, validation, vocabulary, device,
                                           args.seed + step)
                row = {"step": step, "train_mse": float(loss.detach()),
                       "validation_mse": validation_loss}
                writer.writerow(row)
                handle.flush()
                print(json.dumps(row), flush=True)

    metadata = {
        "model": "language_conditioned_vision_action_bc",
        "initialization": "from_scratch",
        "image_shape": [3, 128, 128], "state_dim": 14, "action_dim": 14,
        "token_dim": 32, "max_task_tokens": 32, "vocabulary": vocabulary,
        "tasks": task_names,
        "task_instructions": {episode.task_name: episode.instruction for episode in selected},
        "training_episodes": len(training), "validation_episodes": len(validation),
        "selected_episodes": len(selected), "task_filter": args.task,
        "training_steps": args.steps, "batch_size": args.batch_size,
        "seed": args.seed,
    }
    torch.save({"state_dict": model.cpu().state_dict(), "metadata": metadata}, args.output / "model.pt")
    (args.output / "model_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved model to {args.output / 'model.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Parent directory containing task collection folders")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="all", help="Task name to train, or all for a balanced generalist")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.log_every < 1:
        parser.error("steps, batch-size, and log-every must be positive")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; pass --device cpu")
    train(args)


if __name__ == "__main__":
    main()

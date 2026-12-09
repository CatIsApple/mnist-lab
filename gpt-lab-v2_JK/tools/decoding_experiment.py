"""Run and summarize the Light GPT decoding experiment described in DECODING_EXPERIMENT.md."""

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from src.bpe import BPETokenizer
from src.configs import LIGHT_CONFIG, LIGHT_DATA, assert_vocab_match
from src.model import GPTModel
from src.train import generate, load_checkpoint, text_to_token_ids
from src.utils import set_seed


PROMPTS = ("이 영화는", "재미", "정말")
CONDITIONS = {
    "A": {"temperature": 0.0, "top_k": None},
    "B": {"temperature": 1.0, "top_k": None},
    "C": {"temperature": 0.5, "top_k": None},
    "D": {"temperature": 1.0, "top_k": 20},
}
STRATEGY_NAMES = ("A Greedy", "B Sampling", "C Temp 0.5", "D Top-k 20")
SEEDS = range(100)
BLIND_SEED = 42
NEW_TOKENS = 40
GROUP_SIZE = 5
VOCAB = Path(LIGHT_DATA["vocab_path"])
VALIDATION = Path("data/nsmc_lm_val.txt")
EXPECTED_HUMAN_COUNTS = ((3, 3, 1), (49, 12, 21), (51, 42, 3))
BLIND_FIELDS = ("blind_id", "prompt", "continuation", "film_related", "readable")


def file_record(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def display_text(continuation):
    """Make byte-level control characters visible without changing raw sample data."""
    return "".join(
        char if (char.isprintable() and char != "\\") or char in "\n\t"
        else char.encode("unicode_escape").decode("ascii")
        for char in continuation
    )


def human_counts(tokenizer, prompt_ids):
    counts = {prompt: Counter() for prompt in PROMPTS}
    with VALIDATION.open(encoding="utf-8") as stream:
        for line in stream:
            review = line.rstrip("\r\n")
            for prompt, prefix in prompt_ids.items():
                # An exact ID prefix also implies an exact UTF-8 prefix.
                if not review.startswith(prompt):
                    continue
                ids = tokenizer.encode(review)
                if len(ids) > len(prefix) and ids[:len(prefix)] == prefix:
                    counts[prompt][ids[len(prefix)]] += 1

    for prompt, expected in zip(PROMPTS, EXPECTED_HUMAN_COUNTS):
        values = counts[prompt]
        actual = (sum(values.values()), len(values), max(values.values(), default=0))
        if actual != expected:
            raise ValueError(f"Validation prefix count for {prompt!r}: {actual}, expected {expected}")
    return counts


def checkpoint_loss(model, tokenizer):
    """Check for a learned LM on held-out tokens before sampling."""
    context = LIGHT_CONFIG["context_length"]
    text = VALIDATION.read_text(encoding="utf-8")[:2_000]
    ids = torch.tensor(tokenizer.encode(text))
    inputs = ids[:32 * context].unfold(0, context, context)
    targets = ids[1:1 + 32 * context].unfold(0, context, context)
    batches = min(len(inputs), len(targets))
    if not batches:
        raise ValueError("Validation text is too short for the checkpoint check")
    logits = model(inputs[:batches])
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), targets[:batches].flatten())
    baseline = math.log(LIGHT_CONFIG["vocab_size"])
    if not math.isfinite(loss.item()) or loss.item() >= baseline:
        raise ValueError(f"Checkpoint validation loss {loss.item():.3f} does not beat ln(vocab)={baseline:.3f}")
    return {"validation_loss": loss.item(), "uniform_loss": baseline, "tokens": batches * context}


def validate_samples(samples, first_steps, vocab_size):
    grouped = {(p, s): {} for p in PROMPTS for s in CONDITIONS}
    for row in samples:
        group = grouped.get((row["prompt"], row["strategy"]))
        seed, ids = row["seed"], row["new_ids"]
        if group is None or seed not in SEEDS or seed in group:
            raise ValueError(f"Invalid or duplicate sample key: {row['prompt']!r}, {row['strategy']}, {seed}")
        if len(ids) != NEW_TOKENS or ids[0] != row["first_id"]:
            raise ValueError(f"Invalid saved token sequence: {row['prompt']!r}, {row['strategy']}, {seed}")
        if any(not isinstance(token_id, int) or not 0 <= token_id < vocab_size for token_id in ids):
            raise ValueError(f"Token ID out of range: {row['prompt']!r}, {row['strategy']}, {seed}")
        group[seed] = row

    for (prompt, strategy), group in grouped.items():
        if len(group) != len(SEEDS):
            raise ValueError(f"Expected 100 samples for {prompt!r}, {strategy}; got {len(group)}")
        first = first_steps[prompt]
        chosen = {row["first_id"] for row in group.values()}
        if strategy == "A":
            sequences = {tuple(row["new_ids"]) for row in group.values()}
            if chosen != {first["argmax_id"]} or len(sequences) != 1:
                raise ValueError(f"Greedy did not reproduce a single argmax sequence for {prompt!r}")
        if strategy == "D" and not chosen.issubset(first["top_k_ids"]):
            raise ValueError(f"Top-k chose a filtered token for {prompt!r}")
    return grouped


def write_blind(out, samples):
    strings = sorted({
        row["continuation"].strip() for row in samples
        if row["prompt"] == PROMPTS[0] and row["continuation"].strip()
    })
    random.Random(BLIND_SEED).shuffle(strings)
    ids = {continuation: f"R{index:03d}" for index, continuation in enumerate(strings, start=1)}
    blind_rows = (
        dict(blind_id=blind_id, prompt=PROMPTS[0], continuation=display_text(continuation),
             film_related="", readable="")
        for continuation, blind_id in ids.items()
    )
    write_csv(out / "blind.csv", BLIND_FIELDS, blind_rows)
    key_rows = (
        dict(blind_id=ids[row["continuation"].strip()], prompt=row["prompt"],
             strategy=row["strategy"], seed=row["seed"])
        for row in samples
        if row["prompt"] == PROMPTS[0] and row["continuation"].strip()
    )
    write_csv(out / "blind_key.csv", ("blind_id", "prompt", "strategy", "seed"), key_rows)


def run_generation(checkpoint, out):
    run_files = ("run.json", "samples.jsonl", "first_steps.json", "blind.csv", "blind_key.csv")
    if any((out / name).exists() for name in run_files):
        raise ValueError(f"{out} already contains a run. Use summarize or a fresh output directory.")
    checkpoint_record = file_record(checkpoint)
    tokenizer = BPETokenizer().load(VOCAB)
    assert_vocab_match(LIGHT_CONFIG, tokenizer)
    device = torch.device("cpu")
    torch.set_num_threads(1)
    model = load_checkpoint(GPTModel(LIGHT_CONFIG), None, checkpoint, device).eval()
    vocab_size = LIGHT_CONFIG["vocab_size"]
    if model.out_head.out_features != vocab_size:
        raise ValueError("Expected a Light language-model checkpoint with vocabulary-sized output")
    prompt_inputs = {prompt: text_to_token_ids(prompt, tokenizer).to(device) for prompt in PROMPTS}
    prefixes = {prompt: inputs[0].tolist() for prompt, inputs in prompt_inputs.items()}
    people = human_counts(tokenizer, prefixes)

    samples, first_steps = [], {}
    context = LIGHT_CONFIG["context_length"]
    with torch.inference_mode():
        sanity = checkpoint_loss(model, tokenizer)
        print(f"Checkpoint loss {sanity['validation_loss']:.4f}; uniform {sanity['uniform_loss']:.4f}", flush=True)
        for prompt, inputs in prompt_inputs.items():
            logits = model(inputs)[0, -1]
            top_k_min = logits.topk(CONDITIONS["D"]["top_k"]).values[-1]
            first_steps[prompt] = {
                "model_probability": logits.softmax(dim=-1).tolist(),
                "argmax_id": logits.argmax().item(),
                "top_k_min_logit": top_k_min.item(),
                "top_k_ids": (logits >= top_k_min).nonzero().flatten().tolist(),
                "human_counts": dict(people[prompt]),
            }
            length = inputs.shape[1]
            for strategy, settings in CONDITIONS.items():
                for seed in SEEDS:
                    set_seed(seed)
                    output = generate(model, inputs, NEW_TOKENS, context, eos_id=None, **settings)
                    ids = output[0, length:].tolist()
                    samples.append(dict(prompt=prompt, strategy=strategy, seed=seed,
                                        first_id=ids[0], new_ids=ids, continuation=tokenizer.decode(ids)))
                print(f"{prompt!r} {strategy}: {len(SEEDS)} samples", flush=True)
        grouped = validate_samples(samples, first_steps, vocab_size)
        replay_prompt, replay_strategy, replay_seed = PROMPTS[0], "B", 0
        inputs = prompt_inputs[replay_prompt]
        set_seed(replay_seed)
        output = generate(model, inputs, NEW_TOKENS, context, eos_id=None, **CONDITIONS[replay_strategy])
        if output[0, inputs.shape[1]:].tolist() != grouped[replay_prompt, replay_strategy][replay_seed]["new_ids"]:
            raise ValueError("Replaying the same seed changed the token sequence")

    metadata = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        "checkpoint": checkpoint_record,
        "vocabulary": file_record(VOCAB),
        "validation": file_record(VALIDATION),
        "torch_version": str(torch.__version__),
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "model_config": LIGHT_CONFIG,
        "batch_size": 1,
        "model_eval": True,
        "inference_mode": True,
        "prompts": list(PROMPTS),
        "prompt_ids": prefixes,
        "conditions": CONDITIONS,
        "seeds": list(SEEDS),
        "blind_shuffle_seed": BLIND_SEED,
        "new_tokens": NEW_TOKENS,
        "eos_id": None,
        "checkpoint_check": sanity,
        "replay": {"prompt": replay_prompt, "strategy": replay_strategy, "seed": replay_seed, "match": True},
        "sample_count": len(samples),
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "samples.jsonl").open("w", encoding="utf-8") as stream:
        for row in samples:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(out / "first_steps.json", first_steps)
    write_blind(out, samples)
    write_json(out / "run.json", metadata)


def load_ratings(out):
    blind_rows = read_csv(out / "blind.csv")
    flags = {"예": True, "아니오": False, "yes": True, "no": False, "1": True, "0": False}
    ratings = {}
    for row in blind_rows:
        answers = [row[name].strip().lower() for name in ("film_related", "readable")]
        if any(answer and answer not in flags for answer in answers):
            raise ValueError(f"{row['blind_id']}: please use 예/아니오 in both rating columns")
        if all(answers):
            ratings[row["blind_id"]] = all(flags[answer] for answer in answers)
    by_sample = {
        (row["prompt"], row["strategy"], int(row["seed"])): row["blind_id"]
        for row in read_csv(out / "blind_key.csv")
    }
    return ratings, by_sample, len(blind_rows)


def plot_results(out, tokenizer, first_steps, distributions, summaries):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt
    for name in ("AppleGothic", "Noto Sans CJK KR", "NanumGothic", "Malgun Gothic"):
        if name in {font.name for font in font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = name
            break

    def token_label(token_id):
        value = tokenizer.id_to_token[token_id]
        try:
            label = value.decode("utf-8")
        except UnicodeDecodeError:
            label = "0x" + value.hex()
        return f"{token_id}\n{label!r}"

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained", sharey=True)
    colors = ("#334155", "#9CA3AF", "#1D4ED8", "#0F766E", "#B45309", "#9333EA")
    for ax, prompt in zip(axes, PROMPTS[1:]):
        first = first_steps[prompt]
        probs = first["model_probability"]
        top = sorted(range(len(probs)), key=lambda token_id: (-probs[token_id], token_id))[:5]
        people = {int(token_id): n for token_id, n in first["human_counts"].items()}
        people_total = sum(people.values())
        series = [[probs[token_id] for token_id in top]]
        series.append([people.get(token_id, 0) / people_total for token_id in top])
        for strategy in CONDITIONS:
            counts = distributions[prompt, strategy]
            series.append([counts[token_id] / len(SEEDS) for token_id in top])
        labels = ("Model probability", "Human reviews", *STRATEGY_NAMES)
        for i, (values, label, color) in enumerate(zip(series, labels, colors)):
            rates = values + [max(0, 1 - sum(values))]
            ax.bar([x + (i - 2.5) * 0.13 for x in range(6)], [100 * p for p in rates],
                   width=0.12, label=label, color=color)
        ax.set_title(f"{prompt} · human n={people_total}")
        ax.set_xticks(range(6), [token_label(token_id) for token_id in top] + ["Other"])
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Share (%)")
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.savefig(out / "first_token_distribution.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    demo = [row for row in summaries if row["prompt"] == PROMPTS[0]]
    valid = [row["mean_valid_per_five"] for row in demo]
    unique = [row["mean_unique_per_five"] for row in demo]
    rated = all(value != "미평가" for value in valid)
    xs = range(len(demo))
    bars = ax.bar([x - 0.18 for x in xs] if rated else xs, unique, width=0.34,
                  label="Distinct candidates per five", color="#1D4ED8")
    ax.bar_label(bars, fmt="%.2f", padding=3)
    if rated:
        bars = ax.bar([x + 0.18 for x in xs], valid, width=0.34,
                      label="Usable candidates per five", color="#0F766E")
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(list(xs), STRATEGY_NAMES)
    ax.set_ylim(0, 5.8)
    ax.set_ylabel("Mean across 20 groups")
    ax.set_title(f"{PROMPTS[0]} · " + ("Distinct and usable candidates" if rated else "Usable candidates not yet rated"))
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(out / "candidate_diversity.png", dpi=150)
    plt.close(fig)


def summarize(out, evaluators):
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    tokenizer = BPETokenizer().load(VOCAB)
    if file_record(VOCAB)["sha256"] != run["vocabulary"]["sha256"]:
        raise ValueError("The Light vocabulary does not match the saved run")
    first_steps = json.loads((out / "first_steps.json").read_text(encoding="utf-8"))
    with (out / "samples.jsonl").open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    grouped = validate_samples(samples, first_steps, run["model_config"]["vocab_size"])
    ratings, keys, blind_size = load_ratings(out)
    fully_rated = len(ratings) == blind_size
    summary_rows, frequency_rows, distributions = [], [], {}

    for prompt in PROMPTS:
        first = first_steps[prompt]
        probabilities = first["model_probability"]
        vocab = range(len(probabilities))
        human = {int(token_id): n for token_id, n in first["human_counts"].items()}
        human_size = sum(human.values())
        for strategy in CONDITIONS:
            group = grouped[prompt, strategy]
            counts = Counter(row["first_id"] for row in group.values())
            if sum(counts.values()) != len(SEEDS):
                raise ValueError("Unexpected first-token count")
            distributions[prompt, strategy] = counts
            strings = [group[seed]["continuation"].strip() for seed in SEEDS]
            batches = [set(strings[i:i + GROUP_SIZE]) for i in range(0, len(strings), GROUP_SIZE)]
            valid_mean, human_raters = "미평가", "미평가"
            if prompt != PROMPTS[0]:
                valid_mean, human_raters = "대상 아님", "대상 아님"
            elif fully_rated:
                usable = {
                    strings[seed] for seed in SEEDS
                    if strings[seed] and ratings[keys[prompt, strategy, seed]]
                }
                valid_mean = mean(len(batch & usable) for batch in batches)
                human_raters = evaluators
            tv = 0.5 * sum(abs(human.get(token_id, 0) / human_size - counts[token_id] / len(SEEDS))
                           for token_id in vocab)
            summary_rows.append(dict(
                prompt=prompt, strategy=strategy, human_count=human_size,
                human_total_variation=round(tv, 6), distinct_first_ids=len(counts),
                distinct_continuations=len(set(strings)), empty_continuations=strings.count(""),
                mean_unique_per_five=mean(map(len, batches)), mean_valid_per_five=valid_mean,
                evaluators=human_raters,
            ))
        for token_id in vocab:
            counts = {strategy: distributions[prompt, strategy][token_id] for strategy in CONDITIONS}
            frequency_rows.append(dict(prompt=prompt, token_id=token_id, model_probability=probabilities[token_id],
                                       human_count=human.get(token_id, 0), **counts))

    write_csv(out / "first_tokens.csv", frequency_rows[0].keys(), frequency_rows)
    write_csv(out / "summary.csv", summary_rows[0].keys(), summary_rows)
    demo_fields = ("prompt", "strategy", "seed", "continuation")
    demo_rows = (
        dict(prompt=PROMPTS[0], strategy=strategy, seed=seed,
             continuation=display_text(grouped[PROMPTS[0], strategy][seed]["continuation"]))
        for strategy in CONDITIONS for seed in range(GROUP_SIZE)
    )
    write_csv(out / "demo_seeds_0_4.csv", demo_fields, demo_rows)
    plot_results(out, tokenizer, first_steps, distributions, summary_rows)
    print(f"{len(samples)} samples validated; {len(ratings)}/{blind_size} blind rows rated", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generation = commands.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, default=Path("data/light_ckpt.pth"))
    generation.add_argument("--out", type=Path, required=True)
    summary = commands.add_parser("summarize")
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("--evaluators", type=int, default=1, help="number of human raters (default: one)")
    args = parser.parse_args()
    try:
        if args.command == "generate":
            run_generation(args.checkpoint, args.out)
        else:
            if args.evaluators < 1:
                raise ValueError("--evaluators must be at least 1")
            summarize(args.out, args.evaluators)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()

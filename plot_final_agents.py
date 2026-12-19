"""Compare seven DQN configurations using matched, independent training seeds."""

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


# Explicit allowlist: the exploration and buffer-size ablations are excluded.
# (Run prefix, saved algorithm identifier, display label, colour, linestyle)
AGENTS = [
    ("dqn", "dqn", "DQN", "#0072B2", "-"),
    ("ddqn", "double_dqn", "Double DQN", "#E69F00", "--"),
    ("dueldqn", "dueling_dqn", "Dueling DQN", "#009E73", "-."),
    ("d3qn", "d3qn", "D3QN", "#CC79A7", ":"),
    ("d3qn_per", "d3qn_per", "D3QN + PER", "#56B4E9", "--"),
    ("d3qn_n3", "d3qn_nstep", "D3QN + 3-step", "#D55E00", "-."),
    ("d3qn_per_n3", "d3qn_per_nstep", "D3QN + PER + 3-step", "#222222", "-"),
]


def read_run(folder, algorithm, seed):
    """Check metadata and read the periodic greedy evaluation scores."""
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    protocol = config["protocol"]
    hp = protocol["hyperparameters"]
    if protocol["algorithm"] != algorithm or int(protocol["training_seed"]) != seed:
        raise ValueError(f"Run name and metadata disagree: {folder}")
    if hp["BUFFER_SIZE"] != 100_000 or not np.isclose(hp["RANDOM_FLAP_PROB"], 0.10):
        raise ValueError(f"Unexpected buffer size or flap probability: {folder}")
    if "nstep" in algorithm and hp.get("N_STEP") != 3:
        raise ValueError(f"Expected three-step returns: {folder}")

    # Compare the common protocol across algorithms, ignoring only
    # intentional differences in algorithm, seed and PER/n-step parameters.
    common = {k: v for k, v in protocol.items()
              if k not in ("algorithm", "training_seed", "hyperparameters")}
    common["hyperparameters"] = {
        k: v for k, v in hp.items()
        if k != "N_STEP" and not k.startswith("PER_")
    }

    with (folder / "evaluation_log.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = sorted(csv.DictReader(f), key=lambda row: int(row["step"]))
    steps = np.array([int(row["step"]) for row in rows])
    scores = np.array([float(row["mean_score"]) for row in rows])
    if len(steps) < 2 or steps[0] != 0 or steps[-1] != 1_000_000:
        raise ValueError(f"Expected a complete 1M-step evaluation log: {folder}")
    if np.any(np.diff(steps) <= 0):
        raise ValueError(f"Duplicate or invalid evaluation steps: {folder}")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError(f"Invalid evaluation scores: {folder}")
    if any(int(row["eval_episodes"]) != protocol["eval_episodes"] for row in rows):
        raise ValueError(f"Unexpected evaluation episode count: {folder}")
    return steps, scores, common, hp


def load_results(results_dir):
    """Require all seven configurations to use the same training seeds and steps."""
    groups = {}
    common_protocol = None
    common_steps = None
    common_seeds = None
    per_settings = None

    for prefix, algorithm, _, _, _ in AGENTS:
        runs = {}
        for folder in sorted(results_dir.glob(f"{prefix}_seed*")):
            # Exact match excludes, e.g., dqn_20k_seed* and dqn_random_seed*.
            match = re.fullmatch(rf"{re.escape(prefix)}_seed(\d+)", folder.name)
            if not folder.is_dir() or not match:
                continue
            seed = int(match.group(1))
            if seed in runs:
                raise ValueError(f"Duplicate training seed {seed} for {prefix}")
            steps, scores, protocol, hp = read_run(folder, algorithm, seed)
            if common_protocol is None:
                common_protocol = protocol
                common_steps = steps
            elif protocol != common_protocol or not np.array_equal(steps, common_steps):
                raise ValueError(f"Incompatible experimental protocol or steps: {folder}")

            if "per" in algorithm:
                settings = {k: v for k, v in hp.items() if k.startswith("PER_")}
                if per_settings is None:
                    per_settings = settings
                elif settings != per_settings:
                    raise ValueError(f"Inconsistent PER settings: {folder}")
            runs[seed] = scores

        seeds = sorted(runs)
        if len(seeds) < 3:
            raise ValueError(f"Need at least three training seeds for {prefix}; found {seeds}")
        if common_seeds is None:
            common_seeds = seeds
        elif seeds != common_seeds:
            raise ValueError(f"Training seeds differ for {prefix}: {seeds}")
        groups[prefix] = np.stack([runs[seed] for seed in common_seeds])

    return common_steps, common_seeds, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=None,
                        help="Output PNG path (PDF and metrics CSV are saved alongside it)")
    parser.add_argument("--std", action="store_true",
                        help="Show +/- one sample standard deviation across training seeds")
    args = parser.parse_args()

    output = args.output or args.results_dir / "final_agents_comparison.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must end in .png")
    try:
        steps, seeds, groups = load_results(args.results_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Error: {exc}\n")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 5.2), layout="constrained")

    for prefix, _, label, colour, style in AGENTS:
        scores = groups[prefix]
        mean = scores.mean(axis=0)
        sd = scores.std(axis=0, ddof=1)
        ax.plot(steps, mean, label=label, color=colour, linestyle=style,
                linewidth=2.1 if prefix == "d3qn_per_n3" else 1.7)
        if args.std:
            ax.fill_between(steps, np.maximum(0, mean - sd), mean + sd,
                            color=colour, alpha=0.10, linewidth=0)
        print(f"{label}: {len(seeds)} seeds, {len(steps)} evaluation points; "
              f"final score = {mean[-1]:.2f} +/- {sd[-1]:.2f}")

    uncertainty = r" $\pm$ 1 SD" if args.std else ""
    ax.set_title(f"Evaluation learning curves (mean{uncertainty} across {len(seeds)} seeds)")
    ax.set_xlabel("Training environment steps")
    ax.set_ylabel("Mean pipes passed")
    ax.set_xlim(steps[0], steps[-1])
    ax.set_ylim(bottom=0)
    ax.set_xticks([0, 250_000, 500_000, 750_000, 1_000_000])
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: "0" if v == 0 else ("1M" if v == 1_000_000 else f"{v / 1000:.0f}k")
    ))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
              ncol=3, fontsize=9, frameon=False)

    fig.savefig(output, dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

    # Metrics per independent training run, rather than pooled evaluation episodes.
    metrics = output.with_name(output.stem + "_metrics.csv")
    with metrics.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["configuration", "training_seed", "normalised_auc",
                         "final_mean_score", "peak_mean_score"])
        for prefix, _, _, _, _ in AGENTS:
            for seed, y in zip(seeds, groups[prefix]):
                auc = np.sum((y[1:] + y[:-1]) * np.diff(steps) / 2) / (steps[-1] - steps[0])
                writer.writerow([prefix, seed, auc, y[-1], y.max()])

    print(f"Training seeds: {seeds}")
    print(f"Saved: {output}, {output.with_suffix('.pdf')}, {metrics}")


if __name__ == "__main__":
    main()

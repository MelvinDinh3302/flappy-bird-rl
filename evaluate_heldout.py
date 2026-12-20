"""Evaluate the 27 saved agents and a uniform random policy on held-out seeds.

Place this file in the repository root beside evaluate.py. Uses the existing
single-agent evaluator without modifying checkpoints or historical logs.
"""

import argparse
import csv
import hashlib
import json
import math
import re
import runpy
import statistics as stats
import subprocess
import sys
import tempfile
from pathlib import Path


# Run prefix, algorithm ID, expected replay capacity and random flap probability.
CONFIGURATIONS = (
    ("dqn", "dqn", 100_000, 0.10),
    ("dqn_random", "dqn", 100_000, 0.50),
    ("dqn_20k", "dqn", 20_000, 0.10),
    ("ddqn", "double_dqn", 100_000, 0.10),
    ("dueldqn", "dueling_dqn", 100_000, 0.10),
    ("d3qn", "d3qn", 100_000, 0.10),
    ("d3qn_per", "d3qn_per", 100_000, 0.10),
    ("d3qn_n3", "d3qn_nstep", 100_000, 0.10),
    ("d3qn_per_n3", "d3qn_per_nstep", 100_000, 0.10),
)
ENV_SETTINGS = ("FRAME_SIZE", "FRAME_STACK", "MAX_EPISODE_STEPS",
                "PIPE_REWARD", "SURVIVAL_REWARD")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    # Rebuild derived summaries atomically; raw results are never overwritten.
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_fingerprint(root):
    # Detect changes in the evaluator/environment/agent code between batches.
    paths = [root / "evaluate.py", root / "config.py",
             root / "utils" / "evaluation.py"]
    for folder in ("agents", "environments"):
        paths.extend((root / folder).rglob("*.py"))
    return {p.relative_to(root).as_posix(): digest(p) for p in sorted(paths)}


def intervals_overlap(a0, a1, b0, b1):
    return a0 <= b1 and b0 <= a1


def discover(root, seed, episodes):
    """Validate the nine configurations, matching seeds and final logs."""
    runs = []
    matched_seeds = None
    current_config = runpy.run_path(str(root / "config.py"))
    end_seed = seed + episodes - 1

    for prefix, algorithm, capacity, probability in CONFIGURATIONS:
        found = set()
        for folder in sorted((root / "checkpoints").glob(f"{prefix}_seed*")):
            match = re.fullmatch(rf"{re.escape(prefix)}_seed(\d+)", folder.name)
            if not folder.is_dir() or not match:
                continue
            run = folder.name
            checkpoint = folder / "dqn_final.pth"
            if not checkpoint.is_file():
                raise ValueError(f"Missing final checkpoint: {checkpoint}")
            training_seed = int(match.group(1))
            if training_seed in found:
                raise ValueError(f"Duplicate seed {training_seed} for {prefix}")
            found.add(training_seed)

            result_dir = root / "results" / run
            cfg = json.loads((result_dir / "run_config.json").read_text(encoding="utf-8"))
            protocol = cfg["protocol"]
            hp = protocol["hyperparameters"]
            if (protocol["algorithm"] != algorithm
                    or int(protocol["training_seed"]) != training_seed
                    or hp["BUFFER_SIZE"] != capacity
                    or not math.isclose(hp["RANDOM_FLAP_PROB"], probability)):
                raise ValueError(f"Run name and experimental protocol disagree: {run}")
            if "nstep" in algorithm and hp.get("N_STEP") != 3:
                raise ValueError(f"Expected three-step returns: {run}")
            for key in ENV_SETTINGS:
                if current_config[key] != hp[key]:
                    raise ValueError(f"Restore recorded {key} in config.py before evaluating {run}")

            log = sorted(read_csv(result_dir / "evaluation_log.csv"),
                         key=lambda r: int(r["step"]))
            steps = [int(r["step"]) for r in log]
            values = [float(r["mean_score"]) for r in log]
            if steps != list(range(0, 1_000_001, 25_000)):
                raise ValueError(f"Expected complete 0--1M evaluation history: {run}")
            if any(not math.isfinite(v) or v < 0 for v in values):
                raise ValueError(f"Invalid historical score: {run}")
            if any(int(r["eval_episodes"]) != int(protocol["eval_episodes"]) for r in log):
                raise ValueError(f"Historical evaluation episode counts differ: {run}")
            # Training resets with training_seed + episode counter.
            last_training_seed = training_seed + int(log[-1]["episode"])
            val_seed = int(protocol["eval_seed"])
            val_end = val_seed + int(protocol["eval_episodes"]) - 1
            if intervals_overlap(seed, end_seed, training_seed, last_training_seed):
                raise ValueError(f"Requested held-out seeds overlap training seeds for {run}")
            if intervals_overlap(seed, end_seed, val_seed, val_end):
                raise ValueError(f"Requested held-out seeds overlap validation seeds for {run}")

            # Same metric as the aggregate plotting script.
            auc = sum((a + b) * (t1 - t0) / 2
                      for a, b, t0, t1 in zip(values, values[1:], steps, steps[1:]))
            auc /= steps[-1] - steps[0]
            runs.append({
                "run": run, "configuration": prefix, "algorithm": algorithm,
                "training_seed": training_seed, "checkpoint": checkpoint,
                "step": steps[-1], "episode": int(log[-1]["episode"]),
                "validation_auc": auc,
            })

        if len(found) < 3:
            raise ValueError(f"Need at least three training seeds for {prefix}; found {sorted(found)}")
        if matched_seeds is None:
            matched_seeds = found
        elif found != matched_seeds:
            raise ValueError(f"Training seed sets differ for {prefix}: {sorted(found)}")

    # A random policy has no training seed or checkpoint.
    runs.append({
        "run": "random", "configuration": "random", "algorithm": "random",
        "training_seed": None, "checkpoint": None, "step": 0, "episode": 0,
        "validation_auc": None,
    })
    return runs


def validate_result(folder, run, args):
    rows = read_csv(folder / "episodes.csv")
    expected_seeds = list(range(args.seed, args.seed + args.episodes))
    if len(rows) != args.episodes or sorted(int(r["eval_seed"]) for r in rows) != expected_seeds:
        raise ValueError(f"Incomplete or mismatched held-out seeds in {folder}")
    for r in rows:
        if (r["agent"] != run["algorithm"] or int(r["step"]) != run["step"]
                or int(r["episode"]) != run["episode"]
                or int(r["pipe_gap"]) != args.pipe_gap):
            raise ValueError(f"Wrong checkpoint, algorithm or pipe gap in {folder}")
    scores = [float(r["score"]) for r in rows]
    returns = [float(r["return"]) for r in rows]
    if not all(math.isfinite(x) and x >= 0 for x in scores) or not all(
            math.isfinite(x) for x in returns):
        raise ValueError(f"Invalid held-out metrics in {folder}")
    truncated = [r["truncated"].lower() for r in rows]
    if any(x not in ("true", "false") for x in truncated):
        raise ValueError(f"Invalid truncation flags in {folder}")
    summary = read_csv(folder / "episodes_summary.csv")
    if (len(summary) != 1 or int(summary[0]["eval_episodes"]) != args.episodes
            or not math.isclose(float(summary[0]["mean_score"]), stats.mean(scores),
                                rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(float(summary[0]["mean_return"]), stats.mean(returns),
                                rel_tol=1e-9, abs_tol=1e-9)):
        raise ValueError(f"Episode and evaluator summaries disagree in {folder}")
    return {
        "run": run["run"],
        "configuration": run["configuration"],
        "algorithm": run["algorithm"],
        "training_seed": run["training_seed"],
        "checkpoint_step": run["step"],
        "pipe_gap": args.pipe_gap,
        "seed_start": args.seed,
        "seed_end": args.seed + args.episodes - 1,
        "eval_episodes": args.episodes,
        "validation_auc": run["validation_auc"],
        "mean_score": stats.mean(scores),
        "median_score": stats.median(scores),
        "episode_score_sd": stats.pstdev(scores),
        "mean_return": stats.mean(returns),
        "episode_return_sd": stats.pstdev(returns),
        "truncation_rate": truncated.count("true") / len(rows),
    }


def make_manifest(run, args, source_hashes):
    return {
        "run": run["run"],
        "algorithm": run["algorithm"],
        "training_seed": run["training_seed"],
        "checkpoint_step": run["step"],
        "checkpoint_sha256": digest(run["checkpoint"]) if run["checkpoint"] else None,
        "eval_episodes": args.episodes,
        "seed_start": args.seed,
        "pipe_gap": args.pipe_gap,
        "evaluator_sources": source_hashes,
    }


def evaluate_run(root, out, run, args, source_hashes):
    folder = out / "runs" / run["run"]
    manifest = make_manifest(run, args, source_hashes)
    if folder.exists():
        saved = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError(f"Existing evaluation is incompatible: {folder}. "
                             "Use a new --output-dir to avoid mixing results.")
        result = validate_result(folder, run, args)
        print(f"  Reusing completed result: score={result['mean_score']:.2f}", flush=True)
        return result

    # Stage one evaluation per run so an interruption cannot mark it complete.
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=folder.parent) as tmp:
        staging = Path(tmp)
        command = [sys.executable, "-u", str(root / "evaluate.py")]
        if run["checkpoint"]:
            command += ["--checkpoint", str(run["checkpoint"]), "--agent", run["algorithm"]]
        else:
            command += ["--random"]
        command += ["--episodes", str(args.episodes), "--seed", str(args.seed),
                    "--pipe-gap", str(args.pipe_gap), "--output", str(staging / "episodes.csv")]
        subprocess.run(command, cwd=root, check=True)
        result = validate_result(staging, run, args)
        (staging / "job.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Rename the complete directory; do not replace a previous result.
        if folder.exists():
            raise ValueError(f"Result already exists (another batch may be running): {folder}")
        staging.rename(folder)
    return result


def aggregate(results):
    """Each independently trained policy contributes one mean, not N episodes."""
    summaries = []
    for configuration in [c[0] for c in CONFIGURATIONS] + ["random"]:
        rows = [r for r in results if r["configuration"] == configuration]
        if not rows:
            continue
        means = [r["mean_score"] for r in rows]
        returns = [r["mean_return"] for r in rows]
        aucs = [r["validation_auc"] for r in rows if r["validation_auc"] is not None]
        # Random policy is a single baseline, not an independently trained run.
        summaries.append({
            "configuration": configuration,
            "training_runs": len(rows) if configuration != "random" else 0,
            "evaluated_policies": len(rows),
            "episodes_per_policy": rows[0]["eval_episodes"],
            "pipe_gap": rows[0]["pipe_gap"],
            "seed_start": rows[0]["seed_start"],
            "seed_end": rows[0]["seed_end"],
            "validation_auc_mean": stats.mean(aucs) if aucs else None,
            "validation_auc_sd": stats.stdev(aucs) if len(aucs) > 1 else None,
            "heldout_mean_score": stats.mean(means),
            "heldout_score_sd_across_training_seeds": stats.stdev(means) if len(means) > 1 else None,
            "heldout_mean_return": stats.mean(returns),
            "heldout_return_sd_across_training_seeds": stats.stdev(returns) if len(returns) > 1 else None,
            "mean_episode_truncation_rate": stats.mean(r["truncation_rate"] for r in rows),
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20_000_000,
                        help="First held-out environment seed")
    parser.add_argument("--pipe-gap", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Optional output directory; defaults to results/heldout/<protocol>")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate and list runs without performing evaluations")
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0 or args.pipe_gap <= 0:
        parser.error("Episodes and pipe gap must be positive; seed must be non-negative.")

    root = Path(__file__).resolve().parent
    out = (args.output_dir or root / "results" / "heldout" /
           f"seed{args.seed}_n{args.episodes}_gap{args.pipe_gap}").resolve()
    try:
        runs = discover(root, args.seed, args.episodes)
        print(f"Found {len(runs)-1} trained policies and one random baseline.")
        print(f"Seeds: {args.seed}--{args.seed + args.episodes - 1}; "
              f"episodes per policy: {args.episodes}; pipe gap: {args.pipe_gap}")
        print(f"Total episodes: {len(runs) * args.episodes}; output: {out}")
        if args.dry_run:
            for run in runs:
                print(f"  {run['run']}")
            return

        sources = source_fingerprint(root)
        (out / "runs").mkdir(parents=True, exist_ok=True)
        results = []
        for i, run in enumerate(runs, start=1):
            print(f"\n[{i}/{len(runs)}] Evaluating {run['run']}", flush=True)
            result = evaluate_run(root, out, run, args, sources)
            results.append(result)
            # Update per-run summary after each successful policy.
            write_csv(out / "heldout_runs.csv", results)
        summary = aggregate(results)
        write_csv(out / "heldout_configurations.csv", summary)

        print("\nFinal summary (mean +/- sample SD across training seeds):")
        for row in summary:
            sd = row["heldout_score_sd_across_training_seeds"]
            uncertainty = f" +/- {sd:.2f}" if sd is not None else " (single random policy)"
            print(f"  {row['configuration']}: {row['heldout_mean_score']:.2f}{uncertainty}")
        print(f"\nSaved per-run and configuration summaries in {out}")
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted. Rerun the same command to reuse completed policies.\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"\nError: {exc}\nCompleted policies remain saved; fix the problem and rerun.\n")


if __name__ == "__main__":
    main()

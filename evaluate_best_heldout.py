"""Evaluate validation-selected best checkpoints using the final held-out protocol.

Put beside evaluate_heldout.py in the repository root. Reuses its evaluator,
validation, resume and aggregation helpers. Does not train or modify checkpoints.
"""

import argparse
import hashlib
import json
import shutil
import statistics as stats
import subprocess
import tempfile
from pathlib import Path

import evaluate_heldout as heldout


def discover_best(root, args):
    # Reuse the existing checks for configurations, seeds and training logs.
    final_runs = [run for run in heldout.discover(root, args.seed, args.episodes)
                  if run["checkpoint"] is not None]

    import torch

    pairs = []
    for final in final_runs:
        run = final["run"]
        log = heldout.read_csv(root / "results" / run / "evaluation_log.csv")
        # Match refresh_best(): highest mean validation score; earliest step on ties.
        selected = min(log, key=lambda row: (-float(row["mean_score"]), int(row["step"])))
        checkpoint = final["checkpoint"].with_name("dqn_best.pth")
        if not checkpoint.is_file():
            raise ValueError(f"Missing best checkpoint: {checkpoint}")
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (metadata.get("algorithm", "dqn") != final["algorithm"]
                or int(metadata["step"]) != int(selected["step"])
                or int(metadata["episode"]) != int(selected["episode"])):
            raise ValueError(
                f"{run}: dqn_best.pth does not match the highest-scoring "
                f"validation checkpoint (expected step {selected['step']}). "
                "Check the saved checkpoint and historical logs before evaluating."
            )
        del metadata
        best = dict(final, checkpoint=checkpoint, step=int(selected["step"]),
                    episode=int(selected["episode"]),
                    best_validation_score=float(selected["mean_score"]))
        pairs.append((best, final))
    return pairs


def differing_sources(root, recorded, current):
    """Ignore differences solely due to LF versus CRLF line endings."""
    different = []
    for name in sorted(set(recorded) | set(current)):
        if recorded.get(name) == current.get(name):
            continue
        if name in recorded and name in current:
            data = (root / name).read_bytes().replace(b"\r\n", b"\n")
            hashes = {
                hashlib.sha256(data).hexdigest(),
                hashlib.sha256(data.replace(b"\n", b"\r\n")).hexdigest(),
            }
            if recorded[name] in hashes:
                continue
        different.append(name)
    return different


def final_results(root, final_dir, final, args, sources):
    folder = final_dir / "runs" / final["run"]
    recorded = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    expected = heldout.make_manifest(final, args, sources)
    # Require the exact final checkpoint and matching evaluation settings.
    if ({k: v for k, v in recorded.items() if k != "evaluator_sources"} !=
            {k: v for k, v in expected.items() if k != "evaluator_sources"}):
        raise ValueError(f"Final-checkpoint evaluation does not match: {folder}")
    differences = differing_sources(root, recorded["evaluator_sources"], sources)
    if differences and not args.allow_source_mismatch:
        raise ValueError(
            f"Evaluator source files changed since final evaluation for {final['run']}: "
            f"{', '.join(differences)}. Restore those files, or use "
            "--allow-source-mismatch only if you have confirmed the changes "
            "do not affect evaluation."
        )
    return heldout.validate_result(folder, final, args), recorded, differences


def reuse_identical_final(out, final_dir, best, best_manifest, final_manifest):
    """Reuse raw final evaluation only for an identical checkpoint and protocol."""
    destination = out / "runs" / best["run"]
    if best_manifest != final_manifest or destination.exists():
        return False
    source = final_dir / "runs" / best["run"]
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=destination.parent) as temp:
        staged = Path(temp)
        for name in ("job.json", "episodes.csv", "episodes_summary.csv"):
            shutil.copy2(source / name, staged / name)
        if destination.exists():
            raise ValueError(f"Result already exists: {destination}")
        staged.rename(destination)
    return True


def comparison_rows(pairs):
    rows = []
    for configuration, *_ in heldout.CONFIGURATIONS:
        group = [row for row in pairs if row["configuration"] == configuration]
        if not group:
            continue
        best = [row["best_mean_score"] for row in group]
        final = [row["final_mean_score"] for row in group]
        delta = [row["best_minus_final"] for row in group]
        auc = [row["validation_auc"] for row in group]
        rows.append({
            "configuration": configuration,
            "training_runs": len(group),
            "episodes_per_policy": group[0]["eval_episodes"],
            "seed_start": group[0]["seed_start"],
            "seed_end": group[0]["seed_end"],
            "pipe_gap": group[0]["pipe_gap"],
            "validation_auc_mean": stats.mean(auc),
            "validation_auc_sd": stats.stdev(auc) if len(auc) > 1 else None,
            "best_mean_score": stats.mean(best),
            "best_score_sd_across_training_seeds": stats.stdev(best) if len(best) > 1 else None,
            "final_mean_score": stats.mean(final),
            "final_score_sd_across_training_seeds": stats.stdev(final) if len(final) > 1 else None,
            "mean_best_minus_final": stats.mean(delta),
            "sd_best_minus_final": stats.stdev(delta) if len(delta) > 1 else None,
            "evaluator_sources_match": all(row["evaluator_sources_match"] for row in group),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20_000_000)
    parser.add_argument("--pipe-gap", type=int, default=100)
    parser.add_argument("--final-dir", type=Path,
                        help="Existing final-checkpoint held-out results directory")
    parser.add_argument("--output-dir", type=Path,
                        help="Separate directory for best-checkpoint results")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check files and list checkpoints without playing episodes")
    parser.add_argument("--allow-source-mismatch", action="store_true",
                        help="Allow comparison with different evaluator source files")
    args = parser.parse_args()
    if args.seed < 0 or args.episodes <= 0 or args.pipe_gap <= 0:
        parser.error("Invalid evaluation settings.")

    root = Path(__file__).resolve().parent
    protocol = f"seed{args.seed}_n{args.episodes}_gap{args.pipe_gap}"
    final_dir = (args.final_dir or root / "results" / "heldout" / protocol).resolve()
    out = (args.output_dir or root / "results" / "heldout_best" / protocol).resolve()
    if out == final_dir or out.is_relative_to(final_dir) or final_dir.is_relative_to(out):
        parser.error("Best and final results must be kept in separate directories.")

    try:
        pairs = discover_best(root, args)
        sources = heldout.source_fingerprint(root)
        jobs = []
        # Check everything before starting the potentially long evaluation.
        for best, final in pairs:
            final_result, final_manifest, differences = final_results(
                root, final_dir, final, args, sources)
            best_manifest = heldout.make_manifest(best, args, sources)
            existing = out / "runs" / best["run"]
            if existing.exists():
                saved = json.loads((existing / "job.json").read_text(encoding="utf-8"))
                if saved != best_manifest:
                    raise ValueError(f"Incompatible existing best result: {existing}")
                heldout.validate_result(existing, best, args)
            status = ("completed" if existing.exists() else
                      "reuse identical final" if best_manifest == final_manifest else "evaluate")
            print(f"{best['run']}: step={best['step']:,}, "
                  f"validation score={best['best_validation_score']:.2f} [{status}]")
            if differences:
                print(f"  WARNING: evaluator source mismatch: {', '.join(differences)}")
            jobs.append((best, final_result, final_manifest, best_manifest, differences, status))

        remaining = sum(job[-1] == "evaluate" for job in jobs)
        print(f"\n{len(jobs)} best checkpoints; {remaining} need evaluation "
              f"({remaining * args.episodes:,} new episodes).")
        print(f"Final results: {final_dir}\nBest results: {out}", flush=True)
        if args.dry_run:
            return

        (out / "runs").mkdir(parents=True, exist_ok=True)
        best_results = []
        comparisons = []
        for i, (best, final, final_manifest, best_manifest, differences, _) in enumerate(jobs, 1):
            print(f"\n[{i}/{len(jobs)}] {best['run']}", flush=True)
            if reuse_identical_final(out, final_dir, best, best_manifest, final_manifest):
                print("  Identical checkpoint; copied existing final evaluation.", flush=True)
            result = heldout.evaluate_run(root, out, best, args, sources)
            best_results.append(result)
            comparisons.append({
                "run": best["run"],
                "configuration": best["configuration"],
                "training_seed": best["training_seed"],
                "best_checkpoint_step": best["step"],
                "best_validation_score": best["best_validation_score"],
                "final_checkpoint_step": final["checkpoint_step"],
                "validation_auc": result["validation_auc"],
                "eval_episodes": result["eval_episodes"],
                "seed_start": result["seed_start"],
                "seed_end": result["seed_end"],
                "pipe_gap": result["pipe_gap"],
                "best_mean_score": result["mean_score"],
                "final_mean_score": final["mean_score"],
                "best_minus_final": result["mean_score"] - final["mean_score"],
                "best_truncation_rate": result["truncation_rate"],
                "final_truncation_rate": final["truncation_rate"],
                "identical_checkpoint": (best_manifest["checkpoint_sha256"] ==
                                         final_manifest["checkpoint_sha256"]),
                "evaluator_sources_match": not differences,
            })
            heldout.write_csv(out / "heldout_runs.csv", best_results)
            heldout.write_csv(out / "best_vs_final_runs.csv", comparisons)

        heldout.write_csv(out / "heldout_configurations.csv", heldout.aggregate(best_results))
        summary = comparison_rows(comparisons)
        heldout.write_csv(out / "best_vs_final_configurations.csv", summary)
        print("\nBest vs final mean pipes (across training seeds):")
        for row in summary:
            print(f"  {row['configuration']}: {row['best_mean_score']:.2f} vs "
                  f"{row['final_mean_score']:.2f} "
                  f"(difference {row['mean_best_minus_final']:+.2f})")
        print(f"\nSaved results in {out}")
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted. Rerun the same command to reuse completed policies.\n")
    except (OSError, ValueError, KeyError, RuntimeError, ImportError,
            subprocess.CalledProcessError) as exc:
        parser.exit(1, f"\nError: {exc}\nCompleted policies remain saved; fix the problem and rerun.\n")


if __name__ == "__main__":
    main()

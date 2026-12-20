"""Check each seed's task coverage before publishing its success rate."""

import argparse
import json
import statistics
from pathlib import Path


def read_results(log_dir, trials, worker_failed=False):
    issues = []
    if worker_failed:
        issues.append("Evaluation worker failed. Check the torchrun output.")
    logs = sorted(Path(log_dir).glob("*_rank*.txt"))
    plan = set()
    results = {}
    warnings = 0
    for path in logs:
        with path.open(encoding="utf-8") as log:
            for number, line in enumerate(log, 1):
                tag, _, payload = line.partition(":")
                if tag == "EVAL_WARNING":
                    warnings += 1
                    continue
                if tag not in {"EVAL_PLAN", "GLOBAL_RESULT_LOG"}:
                    continue
                try:
                    data = json.loads(payload)
                    if tag == "EVAL_PLAN":
                        if not isinstance(data, list) or not all(
                            isinstance(item, list)
                            and len(item) == 2
                            and isinstance(item[0], str)
                            and type(item[1]) is int
                            for item in data
                        ):
                            raise ValueError("invalid task plan")
                        tasks = {(suite, task_id) for suite, task_id in data}
                        if plan or len(tasks) != len(data):
                            raise ValueError("duplicate task plan or task ID")
                        plan = tasks
                        continue
                    key = data["suite"], data["task_id"]
                    successes, total = data["successes"], data["total"]
                    if not isinstance(key[0], str) or type(key[1]) is not int:
                        raise ValueError("invalid suite or task ID")
                    if key in results:
                        raise ValueError(f"duplicate result for {key}")
                    if (
                        type(successes) is not int
                        or type(total) is not int
                        or not 0 <= successes <= total <= trials
                    ):
                        raise ValueError(f"invalid counts for {key}")
                    results[key] = successes, total
                except (KeyError, TypeError, ValueError) as exc:
                    issues.append(f"{path.name} line {number}: {exc}")

    if not plan:
        issues.append("No task plan from rank 0.")
    for key in results.keys() - plan:
        issues.append(f"Unexpected result for {key}.")
    for key in sorted(plan):
        count = results.get(key, (0, 0))[1]
        if count != trials:
            issues.append(f"{key[0]} task {key[1]} completed {count}/{trials} trials.")

    return plan, results, issues, warnings, len(logs)


def build_report(log_dir, seed, trials, worker_failed=False):
    plan, results, issues, warnings, log_count = read_results(log_dir, trials, worker_failed)
    lines = [
        f"Evaluation seed: {seed}",
        f"Status: {'INCOMPLETE' if issues else 'COMPLETE'}",
        f"Rank logs: {log_count}   Runtime warnings: {warnings}",
    ]
    lines.extend(f"WARNING: {issue}" for issue in issues)
    if warnings:
        lines.append("Check EVAL_WARNING in the rank logs for details.")
    total = 0
    for suite in sorted({key[0] for key in plan}):
        counts = [results.get(key, (0, 0)) for key in plan if key[0] == suite]
        completed = sum(n == trials for _, n in counts)
        episodes = sum(n for _, n in counts)
        successes = sum(k for k, _ in counts)
        total += episodes
        lines.extend(
            [
                f"Suite: {suite}",
                f"  Tasks completed: {completed}/{len(counts)}",
                f"  Valid episodes: {episodes}/{len(counts) * trials}",
                f"  Successes: {successes}",
            ]
        )
        if not issues and episodes:
            lines.append(f"  Success rate: {successes / episodes:.2%}")
        else:
            lines.append("  Success rate: unavailable (incomplete evaluation)")
    return "\n".join(lines) + "\n", total


def summarize_seeds(prefix, seeds, trials, failed=()):
    """Use raw counts to avoid rounding individual success rates before averaging."""
    if not seeds or len(set(seeds)) != len(seeds) or trials < 1:
        raise ValueError("Use unique seeds and a positive trial count.")
    rates = []
    lines = []
    expected_plan = None
    for seed in seeds:
        if seed in failed:
            lines.append(f"Seed {seed}: FAILED")
            continue
        plan, results, issues, _, _ = read_results(f"{prefix}_{seed}", trials)
        if expected_plan is None and not issues:
            expected_plan = plan
        if issues or plan != expected_plan:
            lines.append(f"Seed {seed}: INCOMPLETE (check task coverage and rank logs)")
            continue
        successes = sum(k for k, _ in results.values())
        total = sum(n for _, n in results.values())
        rates.append(successes / total)
        lines.append(f"Seed {seed}: {successes}/{total} ({rates[-1]:.2%})")

    if len(rates) != len(seeds):
        lines.append("INCOMPLETE: no aggregate published.")
    else:
        lines.append(f"Mean success rate: {statistics.mean(rates):.2%}")
        if len(rates) > 1:
            lines.append(f"Sample standard deviation: {statistics.stdev(rates) * 100:.2f} pp")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path, help="Seed directory, or run prefix with --summary")
    parser.add_argument("seed", type=int, nargs="?", help="Seed for a single report")
    parser.add_argument("trials", type=int)
    parser.add_argument("--worker-failed", action="store_true")
    parser.add_argument("--summary", nargs="+", type=int, metavar="SEED")
    parser.add_argument("--failed", nargs="*", type=int, default=[])
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("The number of trials must be positive.")
    if args.summary is not None:
        if args.seed is not None or args.worker_failed:
            parser.error("Pass all seeds after --summary and failed seeds after --failed.")
        if len(set(args.summary)) != len(args.summary) or set(args.failed) - set(args.summary):
            parser.error("Use unique seeds and include every failed seed in --summary.")
        summary = summarize_seeds(args.log_dir, args.summary, args.trials, args.failed)
        path = Path(f"{args.log_dir}_summary.txt")
        with path.open("x", encoding="utf-8") as output:
            output.write(summary)
        print(summary, end="")
        raise SystemExit(0)
    if args.seed is None or args.failed:
        parser.error("Specify a single seed or use --summary.")
    report, total = build_report(args.log_dir, args.seed, args.trials, args.worker_failed)
    (args.log_dir / "evaluation_report.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    if args.worker_failed or not total:
        raise SystemExit(1)

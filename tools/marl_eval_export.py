"""Export TorchRL baseline results to the marl-eval JSON format.

    uv run python tools/marl_eval_export.py [results_torchrl] [out.json]

marl-eval (Gorsane et al. 2022, "Towards a standardised performance evaluation protocol for
cooperative MARL", PyPI `id-marl-eval`) aggregates runs with rliable: interquartile means,
performance profiles, probability of improvement and sample-efficiency curves across
environments, tasks, algorithms and seeds. Its input is one JSON:

    {env: {task: {algorithm: {"seed_<n>": {"step_<k>": {"step_count": frames, metric: [...]},
                                            ..., "absolute_metrics": {metric: [...]}}}}}}

Here env is the experiment name, task the task/level/pattern suffix of the run name,
algorithm the results folder (ppo, mappo, qmix, happo) and seed the run id (experiments
stored one per seed, `<name>_seed<k>`, are folded into `<name>` with seed 100k + run id). The step entries
come from the periodic evaluation during training (eval/returns in the train metrics), the
absolute metrics from the test phase (one test run per training run, same run id). Metrics:
`return` (team return per episode), `agent_return` (team return / agent count, the number
HIVEX reports: comparable across agent counts) and `episode_steps`.

Runs without a done.json are listed but exported as they are, so a partial sweep can be
looked at. id-marl-eval pins old pandas and importlib-metadata versions; install it in its own
environment, not in this one.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "results_torchrl"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else REPO / "results_torchrl" / "marl_eval.json"

SEED_SUFFIX = re.compile(r"^(?P<exp>.+)_seed(?P<seed>\d+)$")
TASK_AND_RUN = r"(?P<task>(?:_[a-z_]+_-?[0-9.]+)*)_run_id_(?P<run>\d+)_(?P<mode>train|test)$"


def read_metrics(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse(name: str, experiment: str):
    # anchored on the experiment folder's name: a lazy prefix would swallow part of it
    m = re.match("^" + re.escape(experiment) + TASK_AND_RUN, name)
    if not m:
        return None
    task = m.group("task").lstrip("_") or "default"
    return task, int(m.group("run")), m.group("mode")


def main():
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    incomplete, counts = [], defaultdict(int)
    for algo_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
        algorithm = algo_dir.name
        for exp_dir in sorted(p for p in algo_dir.iterdir() if p.is_dir()):
            experiment = exp_dir.name
            for mode in ("train", "test"):
                for run_dir in sorted((exp_dir / mode).glob("*")) if (exp_dir / mode).exists() else []:
                    parsed = parse(run_dir.name, experiment)
                    metrics_file = run_dir / "metrics.jsonl"
                    if parsed is None or not metrics_file.exists():
                        continue
                    task, run_id, _ = parsed
                    if not (run_dir / "done.json").exists():
                        incomplete.append(str(run_dir.relative_to(ROOT)))
                    # the coordination experiments are stored one experiment per seed
                    # (<experiment>_seed<k>, run id 0): fold them into one task, seed k
                    env_name, seed_id = experiment, run_id
                    m = SEED_SUFFIX.match(experiment)
                    if m:
                        env_name, seed_id = m.group("exp"), int(m.group("seed")) * 100 + run_id
                    seed = data[env_name][task][algorithm].setdefault(f"seed_{seed_id}", {})
                    rows = read_metrics(metrics_file)
                    if mode == "train":
                        k = 0
                        for row in rows:
                            if "eval/returns" not in row:
                                continue
                            seed[f"step_{k}"] = {
                                "step_count": row["step"],
                                "return": row["eval/returns"],
                                "agent_return": row["eval/agent_returns"],
                                "episode_steps": row["eval/episode_steps"],
                            }
                            k += 1
                        counts["train runs"] += 1
                    else:
                        episodes = [r for r in rows if "test/episode_reward" in r]
                        seed["absolute_metrics"] = {
                            "return": [r["test/episode_reward"] for r in episodes],
                            "agent_return": [r["test/agent_return"] for r in episodes],
                            "episode_steps": [r["test/episode_steps"] for r in episodes],
                        }
                        counts["test runs"] += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))
    envs = len(data)
    tasks = sum(len(t) for t in data.values())
    print(f"wrote {OUT}: {envs} environments, {tasks} tasks, {dict(counts)}")
    missing = [(e, t, a, s) for e, ts in data.items() for t, algs in ts.items()
               for a, seeds in algs.items() for s, v in seeds.items() if "absolute_metrics" not in v]
    if missing:
        print(f"{len(missing)} training runs without a test run (no absolute_metrics), e.g. {missing[0]}")
    if incomplete:
        print(f"{len(incomplete)} runs without done.json (unfinished or from before the marker), e.g. {incomplete[0]}")


if __name__ == "__main__":
    main()

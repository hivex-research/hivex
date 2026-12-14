"""Export the ML-Agents PPO baseline of the reworked environments to hivex-results.

    python tools/mlagents_results_export.py <hivex repo> <hivex-paper repo> <hivex-results repo>

Written under <hivex-results>/results/<Environment>/ml_agents/:
  plots/                         the paper's figures and LaTeX tables (hivex-paper source/results/<ENV>)
  scalars/<Experiment>_scalars.csv.gz   every TensorBoard scalar of every run (tools/<env>/extract_scalars.py output)
  <Experiment>_test_returns.csv  per test run: the run's parameters and the mean of every environment
                                 metric over its test episodes
  reference_returns*.jsonl       random, no-op and rule-based reference policies (tools/<env>)
Needs only the standard library.
"""
import csv
import gzip
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

HIVEX, PAPER, RESULTS = (Path(p).resolve() for p in sys.argv[1:4])

ENVS = {  # environment: (short name, scalar csv files)
    "WindFarmControl": ("wfc", ["wfc_scalars.csv", "wfc_ablation_scalars.csv", "wfc_heldout_scalars.csv"]),
    "WildfireResourceManagement": ("wrm", ["wrm_scalars.csv"]),
    "OceanPlasticCollection": ("opc", ["opc_scalars.csv"]),
    "DroneBasedReforestation": ("dbr", ["dbr_scalars.csv"]),
    "AerialWildfireSuppression": ("aws", ["aws_scalars.csv"]),
}
PARAM = re.compile(r"([a-z][a-z_]*?)_(-?\d+(?:\.\d+)?)(?=_|$)")


def params_of(exp, run):
    """'WindFarmControl_pattern_0_task_0_run_id_0_test' -> {'pattern': '0', 'task': '0', 'run_id': '0'}"""
    tail = run[len(exp) + 1:] if run.startswith(exp + "_") else run
    tail = re.sub(r"_(train|test)$", "", tail)
    return dict(PARAM.findall(tail))


def export(env, short, files):
    out = RESULTS / "results" / env / "ml_agents"
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "scalars").mkdir(exist_ok=True)
    n_fig = 0
    for f in sorted((PAPER / "source" / "results" / short.upper()).iterdir()):
        if f.is_file() and f.suffix in (".pdf", ".tex"):
            shutil.copy2(f, out / "plots" / f.name)
            n_fig += 1
    for f in sorted((HIVEX / "tools" / short).glob("reference_returns*.jsonl")):
        shutil.copy2(f, out / f.name)

    writers = {}
    sums = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))  # (exp, run) -> tag -> [sum, n]
    for name in files:
        with (HIVEX / "results" / name).open(newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            for row in reader:
                exp, phase, run, tag, step, value = row
                if exp not in writers:
                    gz = gzip.open(out / "scalars" / f"{exp}_scalars.csv.gz", "wt", newline="")
                    w = csv.writer(gz)
                    w.writerow(header)
                    writers[exp] = (gz, w)
                writers[exp][1].writerow(row)
                if phase == "test" and (tag.startswith("Environment/Cumulative") or tag.startswith("Environment/Episode")
                                        or tag.startswith(env + "/")):
                    s = sums[(exp, run)][tag]
                    s[0] += float(value)
                    s[1] += 1
    for gz, _ in writers.values():
        gz.close()

    by_exp = defaultdict(list)
    for (exp, run), tags in sums.items():
        by_exp[exp].append((run, tags))
    for exp, runs in by_exp.items():
        keys = []
        for run, _ in runs:
            for k in params_of(exp, run):
                if k not in keys:
                    keys.append(k)
        tags = sorted({t for _, tt in runs for t in tt})
        with (out / f"{exp}_test_returns.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run"] + keys + tags + ["test_episodes"])
            for run, tt in sorted(runs):
                p = params_of(exp, run)
                w.writerow([run] + [p.get(k, "") for k in keys]
                           + [f"{tt[t][0] / tt[t][1]:.6g}" if t in tt else "" for t in tags]
                           + [max(n for _, n in tt.values())])
    print(f"{env}: {n_fig} figure/table files, experiments {sorted(writers)}", flush=True)


for env, (short, files) in ENVS.items():
    export(env, short, files)

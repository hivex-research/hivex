"""LaTeX tables of the TorchRL baseline sweep for the paper.

    uv run python tools/torchrl_tables.py [--out DIR]

Reads every finished test run under results_torchrl/<algorithm>/<experiment>/test (done.json
present) and writes, per environment, the per-agent test return (test/agent_return, the mean
over the ten greedy test episodes of one training run; the number the paper reports) as
mean +- standard deviation over the three training seeds:

  <env>_summary.tex      task x algorithm, averaged over the terrain levels or layout patterns
                         (std over seeds of the level-averaged return); the best algorithm per
                         task in bold (ties at the printed precision all bold), likewise in the
                         camera tables (per observation set) and the ranks table
  <env>_<algo>.tex       task x level for one algorithm (appendix)
  <env>_camera.tex       vector-only against camera experiments (DBR, AWS)
  ranks.tex              per environment: mean rank and wins of each algorithm over all
                         task x level cells (cells with every algorithm finished)
  budgets.tex            training budget per task and algorithm from the experiment configs
  cells.csv              every cell (env, algo, task, level, seed, return) for the text

The experiments are the main sweep only (no _budget, _smoke, _coordination runs).
"""
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "results_torchrl"
CONFIGS = REPO / "src/hivex/training/baseline/torchrl/configs/experiments"
OUT = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else REPO / "results_torchrl" / "tables"

ALGOS = ["ppo", "mappo", "happo", "qmix"]
ALGO_NAME = {"ppo": "IPPO", "mappo": "MAPPO", "happo": "HAPPO", "qmix": "QMIX"}

ENVS = {
    "WindFarmControl": dict(
        short="wfc", title="Wind Farm Control", level="pattern", level_name="layout pattern",
        levels={0: "Default", 1: "Grid", 2: "Chain", 3: "Circle", 4: "Square", 5: "Cross", 6: "Two Rows", 7: "Field", 8: "Random"},
        tasks={0: "Farm Energy", 1: "Avoid Damage", 2: "Individual Energy"}),
    "WildfireResourceManagement": dict(
        short="wrm", title="Wildfire Resource Management", level="terrain_elevation", level_name="terrain level",
        levels={i: str(i) for i in range(1, 6)},
        tasks={0: "Main", 1: "Own Reward", 2: "Team Reward"}),
    "OceanPlasticCollection": dict(
        short="opc", title="Ocean Plastic Collection", level=None, level_name=None, levels={None: ""},
        tasks={0: "Main", 1: "Find Highest Polluted Area", 2: "Group Up", 3: "Avoid Plastic"}),
    "DroneBasedReforestation": dict(
        short="dbr", title="Drone-Based Reforestation", level="terrain_elevation", level_name="terrain level",
        levels={i: str(i) for i in range(1, 6)},
        tasks={0: "Main", 1: "No Battery", 2: "Survey", 3: "Return Home", 4: "Find Site"}),
    "AerialWildfireSuppression": dict(
        short="aws", title="Aerial Wildfire Suppression", level="terrain_elevation", level_name="terrain level",
        levels={i: str(i) for i in range(1, 6)},
        tasks={0: "Main", 1: "Maximize Extinguishing Trees", 2: "Maximize Preparing Trees", 3: "Minimize Time of Fire Burning",
               4: "Protect Village", 5: "Pick Up Water", 6: "Drop Water", 7: "Find Fire", 8: "Find Village"}),
}
CAMERA = {"DroneBasedReforestation": "DroneBasedReforestation_camera",
          "AerialWildfireSuppression": "AerialWildfireSuppression_camera"}


def read_test(run_dir: Path):
    done = run_dir / "done.json"
    if not done.exists():
        return None
    info = json.loads(done.read_text())
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    eps = [r["test/agent_return"] for r in rows if "test/agent_return" in r]
    if not eps:
        return None
    return info["params"], info["run_id"], st.mean(eps)


def collect():
    """cells[experiment][algo][(task, level)] = {seed: return}"""
    cells = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for algo in ALGOS:
        for exp in list(ENVS) + list(CAMERA.values()):
            test_dir = ROOT / algo / exp / "test"
            if not test_dir.exists():
                continue
            base = exp.replace("_camera", "")
            level_key = ENVS[base]["level"]
            for run_dir in sorted(test_dir.iterdir()):
                r = read_test(run_dir)
                if r is None:
                    continue
                params, run_id, ret = r
                level = params.get(level_key) if level_key else None
                cells[exp][algo][(params["task"], level)][run_id] = ret
    return cells


def ms(values, digits=1):
    if not values:
        return "--"
    m = st.mean(values)
    s = st.stdev(values) if len(values) > 1 else 0.0
    return f"{m:.{digits}f} $\\pm$ {s:.{digits}f}"


def fmt_cell(seeds, digits=1, complete=3):
    if not seeds:
        return "--"
    text = ms(list(seeds.values()), digits)
    if len(seeds) < complete:
        text += f"$^{{({len(seeds)})}}$"
    return text


def digits_for(env):
    return 0 if env == "OceanPlasticCollection" else 1


def bold_best(entries, digits, higher=True):
    """entries: list of (text, mean or None). Wraps the best mean (ties at the printed
    precision included) in \\textbf; returns the texts."""
    vals = [round(m, digits) for _, m in entries if m is not None]
    if not vals:
        return [t for t, _ in entries]
    best = max(vals) if higher else min(vals)
    return [f"\\textbf{{{t}}}" if m is not None and round(m, digits) == best else t for t, m in entries]


def level_average(exp_cells, task, levels):
    """Per seed, the mean over levels of the cell return; only seeds present in every level."""
    per_seed = defaultdict(list)
    for level in levels:
        for seed, ret in exp_cells.get((task, level), {}).items():
            per_seed[seed].append(ret)
    full = {s: st.mean(v) for s, v in per_seed.items() if len(v) == len(levels)}
    partial = {s: st.mean(v) for s, v in per_seed.items()}
    return full, partial


def write(path: Path, text: str):
    path.write_text(text, encoding="utf-8")
    print("wrote", path)


def summary_table(env, cfg, cells, exp=None, label_suffix=""):
    exp = exp or env
    algos = [a for a in ALGOS if cells.get(exp, {}).get(a)]
    if not algos:
        return
    levels = list(cfg["levels"])
    d = digits_for(env)
    lines = []
    lines.append("\\begin{tabular}{l " + " ".join("r" for _ in algos) + "}")
    lines.append("\\toprule")
    lines.append("Task & " + " & ".join(ALGO_NAME[a] for a in algos) + " \\\\")
    lines.append("\\midrule")
    for t, tname in cfg["tasks"].items():
        entries = []
        for a in algos:
            full, partial = level_average(cells[exp][a], t, levels)
            n_cells = sum(1 for l in levels if cells[exp][a].get((t, l)))
            if len(full) >= 2:
                txt, mean = ms(list(full.values()), d), st.mean(full.values())
            elif partial:
                txt, mean = ms(list(partial.values()), d) + "$^{*}$", st.mean(partial.values())
            else:
                txt, mean = "--", None
            if n_cells < len(levels):
                txt += f"$^{{({n_cells}/{len(levels)})}}$"
            entries.append((txt, mean))
        lines.append(" & ".join([f"{t + 1}. {tname}"] + bold_best(entries, d)) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write(OUT / f"{cfg['short']}{label_suffix}_summary.tex", "\n".join(lines) + "\n")


def level_table(env, cfg, cells, algo, exp=None, label_suffix=""):
    exp = exp or env
    if not cells.get(exp, {}).get(algo):
        return
    levels = list(cfg["levels"])
    d = digits_for(env)
    lines = ["\\begin{tabular}{l " + " ".join("r" for _ in levels) + "}", "\\toprule"]
    if cfg["level"]:
        lines.append("Task & " + " & ".join(cfg["levels"][l] for l in levels) + " \\\\")
        lines.append("\\midrule")
    else:
        lines.append("Task & Return \\\\")
        lines.append("\\midrule")
    for t, tname in cfg["tasks"].items():
        row = [f"{t + 1}. {tname}"] + [fmt_cell(cells[exp][algo].get((t, l), {}), d) for l in levels]
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(OUT / f"{cfg['short']}{label_suffix}_{algo}.tex", "\n".join(lines) + "\n")


def camera_table(env, cfg, cells):
    cam = CAMERA[env]
    algos = [a for a in ALGOS if cells.get(env, {}).get(a) or cells.get(cam, {}).get(a)]
    levels = list(cfg["levels"])
    d = digits_for(env)
    lines = ["\\begin{tabular}{l " + " ".join("r" for _ in algos) + " " + " ".join("r" for _ in algos) + "}", "\\toprule",
             " & \\multicolumn{%d}{c}{Vector only} & \\multicolumn{%d}{c}{With camera} \\\\" % (len(algos), len(algos)),
             "\\cmidrule(r){2-%d} \\cmidrule(r){%d-%d}" % (1 + len(algos), 2 + len(algos), 1 + 2 * len(algos)),
             "Task & " + " & ".join(ALGO_NAME[a] for a in algos) + " & " + " & ".join(ALGO_NAME[a] for a in algos) + " \\\\",
             "\\midrule"]
    for t, tname in cfg["tasks"].items():
        row = [f"{t + 1}. {tname}"]
        for exp in (env, cam):
            entries = []
            for a in algos:
                full, partial = level_average(cells.get(exp, {}).get(a, {}), t, levels)
                n_cells = sum(1 for l in levels if cells.get(exp, {}).get(a, {}).get((t, l)))
                if len(full) >= 2:
                    txt, mean = ms(list(full.values()), d), st.mean(full.values())
                elif partial:
                    txt, mean = ms(list(partial.values()), d) + "$^{*}$", st.mean(partial.values())
                else:
                    txt, mean = "--", None
                if 0 < n_cells < len(levels):
                    txt += f"$^{{({n_cells}/{len(levels)})}}$"
                entries.append((txt, mean))
            row += bold_best(entries, d)  # best algorithm per observation set
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(OUT / f"{cfg['short']}_camera.tex", "\n".join(lines) + "\n")


def ranks_table(cells):
    lines = ["\\begin{tabular}{l r " + " ".join("r" for _ in ALGOS) + "}", "\\toprule",
             "Environment & cells & " + " & ".join(ALGO_NAME[a] for a in ALGOS) + " \\\\", "\\midrule"]
    stats = {}
    for env, cfg in ENVS.items():
        algos = [a for a in ALGOS if cells.get(env, {}).get(a)]
        keys = set()
        for a in algos:
            keys |= {k for k, seeds in cells[env][a].items() if len(seeds) == 3}
        keys = [k for k in keys if all(len(cells[env][a].get(k, {})) == 3 for a in algos)]
        rank_sum = defaultdict(float)
        wins = defaultdict(int)
        for k in keys:
            means = {a: st.mean(cells[env][a][k].values()) for a in algos}
            order = sorted(algos, key=lambda a: -means[a])
            for i, a in enumerate(order):
                rank_sum[a] += i + 1
            wins[order[0]] += 1
        stats[env] = (len(keys), {a: (rank_sum[a] / len(keys) if keys else None, wins[a]) for a in algos})
        entries = []
        for a in ALGOS:
            if a in algos and keys:
                entries.append((f"{rank_sum[a] / len(keys):.2f} ({wins[a]})", rank_sum[a] / len(keys)))
            else:
                entries.append(("--", None))
        lines.append(" & ".join([cfg["title"], str(len(keys))] + bold_best(entries, 2, higher=False)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(OUT / "ranks.tex", "\n".join(lines) + "\n")
    return stats


def budgets_table():
    lines = ["\\begin{tabular}{l l " + " ".join("r" for _ in ALGOS) + "}", "\\toprule",
             "Environment & Task & " + " & ".join(ALGO_NAME[a] for a in ALGOS) + " \\\\", "\\midrule"]
    for exp in list(ENVS) + list(CAMERA.values()):
        cfg = ENVS[exp.replace("_camera", "")]
        y = yaml.safe_load((CONFIGS / f"{exp}.yaml").read_text())
        tf = y.get("total_frames", 1_000_000)
        title = cfg["title"] + (" (camera)" if exp.endswith("_camera") else "")
        first = True
        for t, tname in cfg["tasks"].items():
            row = [title if first else "", f"{t + 1}. {tname}"]
            first = False
            for a in ALGOS:
                if not (ROOT / a / exp).exists():
                    row.append("--")
                    continue
                if isinstance(tf, dict):
                    task_entry = tf.get("tasks", {}).get(t, {})
                    if isinstance(task_entry, dict):
                        v = task_entry.get(a, task_entry.get("default", tf.get(a, tf.get("default", 1_000_000))))
                    else:
                        v = task_entry
                else:
                    v = tf
                row.append(f"{v / 1000:.0f}k")
            lines.append(" & ".join(row) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write(OUT / "budgets.tex", "\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = collect()
    with open(OUT / "cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "algorithm", "task", "level", "seed", "agent_return"])
        for exp, algos in cells.items():
            for a, keys in algos.items():
                for (t, l), seeds in sorted(keys.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
                    for s, r in sorted(seeds.items()):
                        w.writerow([exp, a, t, l, s, f"{r:.3f}"])
    for env, cfg in ENVS.items():
        summary_table(env, cfg, cells)
        for a in ALGOS:
            level_table(env, cfg, cells, a)
        if env in CAMERA:
            summary_table(env, cfg, cells, exp=CAMERA[env], label_suffix="_camera")
            for a in ALGOS:
                level_table(env, cfg, cells, a, exp=CAMERA[env], label_suffix="_camera")
            camera_table(env, cfg, cells)
    stats = ranks_table(cells)
    budgets_table()
    print()
    for env, (n, per) in stats.items():
        print(env, n, "cells:", {ALGO_NAME[a]: (round(r, 2) if r else None, w) for a, (r, w) in per.items()})
    for exp, algos in cells.items():
        for a, keys in algos.items():
            n_full = sum(1 for s in keys.values() if len(s) == 3)
            print(f"{exp:35s} {a:6s} cells {len(keys):3d} complete {n_full:3d}")


if __name__ == "__main__":
    main()

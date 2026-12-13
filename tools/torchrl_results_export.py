"""Export the TorchRL sweep (logs, test-return CSVs and learning-curve figures) to hivex-results.

    python tools/torchrl_results_export.py <hivex repo> <hivex-results repo> [--png]

Needs matplotlib and pyyaml (not in the project environment: run it from any environment
that has them, e.g. `uv venv plotenv && uv pip install --python plotenv matplotlib pyyaml`).
--png writes a PNG next to every PDF for a quick look.

Layout written under <hivex-results>/results/<Environment>/torchrl/:
  <vector|camera>/<algo>/{train,test}/<run>/{metrics.jsonl,done.json,best.json}
  <vector|camera>/test_returns.csv     one row per task, level, algorithm and seed
  plots/<vector|camera>/<Experiment>_task_<t>_<slug>.pdf   one figure per task, a panel per level
"""
import csv
import json
import re
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HIVEX = Path(sys.argv[1]).resolve()
RESULTS = Path(sys.argv[2]).resolve()
PNG = "--png" in sys.argv
sys.path.insert(0, str(HIVEX / "tools"))
import torchrl_tables as tt  # noqa: E402  (ENVS, CAMERA, ALGOS, ALGO_NAME)

ROOT = HIVEX / "results_torchrl"
COLOR = {"ppo": "#257de0", "mappo": "#f47230", "happo": "#00b894", "qmix": "#f2a600"}
MARKER = {"ppo": "o", "mappo": "s", "happo": "^", "qmix": "D"}
FILES = ("metrics.jsonl", "done.json", "best.json")


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def read_rows(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def copy_logs(exp, algo, mode, dst):
    src = ROOT / algo / exp / mode
    n = 0
    for run in sorted(src.iterdir()):
        if not (run / "done.json").exists():
            continue
        d = dst / run.name
        d.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            if (run / f).exists():
                shutil.copy2(run / f, d / f)
        n += 1
    return n


def load(exp, cfg):
    """curves[algo][(task, level)][seed] = (steps, eval per-agent return); tests[...] = test return"""
    level_key = cfg["level"]
    curves = defaultdict(lambda: defaultdict(dict))
    tests = defaultdict(lambda: defaultdict(dict))
    for algo in tt.ALGOS:
        for mode, store in (("train", curves), ("test", tests)):
            src = ROOT / algo / exp / mode
            if not src.exists():
                continue
            for run in sorted(src.iterdir()):
                if not (run / "done.json").exists():
                    continue
                info = json.loads((run / "done.json").read_text())
                key = (info["params"]["task"], info["params"].get(level_key) if level_key else None)
                rows = read_rows(run / "metrics.jsonl")
                if mode == "train":
                    pts = [(r["step"], r["eval/agent_return_mean"]) for r in rows if "eval/agent_return_mean" in r]
                    store[algo][key][info["run_id"]] = pts
                else:
                    eps = [r["test/agent_return"] for r in rows if "test/agent_return" in r]
                    if eps:
                        store[algo][key][info["run_id"]] = st.mean(eps)
    return curves, tests


def grid(n):
    if n <= 5:
        return 1, n
    cols = 3
    return -(-n // cols), cols


def figure(exp, env, cfg, task, curves, tests, out):
    levels = list(cfg["levels"])
    algos = [a for a in tt.ALGOS if any(curves[a].get((task, l)) for l in levels)]
    if not algos:
        return False
    rows, cols = grid(len(levels))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols + 0.6, 2.9 * rows + 1.2), squeeze=False, sharey=True)
    for ax in axes.flat[len(levels):]:
        ax.axis("off")
    for ax, level in zip(axes.flat, levels):
        ax.set_facecolor("white")
        ax.grid(True, color="#e6e6e6", linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#9c9c9c")
        ax.tick_params(colors="#555555", labelsize=8)
        xmax = 0
        for algo in algos:
            seeds = curves[algo].get((task, level), {})
            if not seeds:
                continue
            c = COLOR[algo]
            for pts in seeds.values():
                xs, ys = zip(*pts)
                ax.plot([x / 1e6 for x in xs], ys, color=c, linewidth=0.8, alpha=0.4)
                xmax = max(xmax, xs[-1])
            # mean over seeds at the eval points every seed reached
            n = min(len(p) for p in seeds.values())
            xs = [seeds[next(iter(seeds))][i][0] / 1e6 for i in range(n)]
            ys = [st.mean(p[i][1] for p in seeds.values()) for i in range(n)]
            ax.plot(xs, ys, color=c, linewidth=2, marker=MARKER[algo], markersize=4, label=tt.ALGO_NAME[algo])
            t = tests[algo].get((task, level), {})
            if t:
                ax.plot([xs[-1] * 1.04] * len(t), list(t.values()), linestyle="none", marker=MARKER[algo],
                        markersize=7, markerfacecolor="white", markeredgecolor=c, markeredgewidth=1.6, zorder=5)
        if cfg["level"]:
            name = cfg["levels"][level]
            ax.set_title(f"{cfg['level_name']} {level}" + (f": {name}" if name != str(level) else ""), fontsize=9, color="#333333")
        ax.set_xlabel("training frames (M)", fontsize=8, color="#555555")
    for ax in axes[:, 0]:
        ax.set_ylabel("per-agent return", fontsize=8, color="#555555")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if not handles:
        for ax in axes.flat:
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                break
    title = f"{cfg['title']}{' (camera)' if exp.endswith('_camera') else ''}: task {task + 1}, {cfg['tasks'][task]}"
    top = 1 - 0.55 / fig.get_figheight()
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1 - 0.28 / fig.get_figheight()))
    fig.text(0.5, 0.012, "thin lines: the three training seeds (evaluation return during training); "
             "thick line: their mean; hollow markers: test return of each seed's best checkpoint",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.3 / fig.get_figheight(), 1, top))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    if PNG:
        fig.savefig(out.with_suffix(".png"), dpi=110)
    plt.close(fig)
    return True


def main():
    total_runs = total_figs = 0
    for env, cfg in tt.ENVS.items():
        for exp in [env] + ([tt.CAMERA[env]] if env in tt.CAMERA else []):
            kind = "camera" if exp.endswith("_camera") else "vector"
            base = RESULTS / "results" / env / "torchrl" / kind
            for algo in tt.ALGOS:
                if not (ROOT / algo / exp / "train").exists():
                    continue
                for mode in ("train", "test"):
                    total_runs += copy_logs(exp, algo, mode, base / algo / mode)
            curves, tests = load(exp, cfg)
            with (base / "test_returns.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["task", "task_name", cfg["level"] or "level", "algorithm", "seed", "test_agent_return"])
                for algo in tt.ALGOS:
                    for (task, level), seeds in sorted(tests[algo].items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)):
                        for seed, ret in sorted(seeds.items()):
                            w.writerow([task, cfg["tasks"][task], "" if level is None else level, tt.ALGO_NAME[algo], seed, f"{ret:.4f}"])
            for task, tname in cfg["tasks"].items():
                out = RESULTS / "results" / env / "torchrl" / "plots" / kind / f"{exp}_task_{task}_{slug(tname)}.pdf"
                total_figs += figure(exp, env, cfg, task, curves, tests, out)
            print(f"{exp}: logs and {len(cfg['tasks'])} figures", flush=True)
    print(f"{total_runs} run logs copied, {total_figs} figures")


main()

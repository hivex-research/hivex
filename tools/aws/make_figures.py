"""Aerial Wildfire Suppression figures and LaTeX tables for the HIVEX paper.

Reads the scalar dump written by tools/wfc/extract_scalars.py and the reference-policy
returns (tools/aws/reference_policies.py), and writes into OUT_DIR:

- AerialWildfireSuppression_results_terrain_elevation_<E>_task_<T>.pdf  train vs test (appendix)
- AerialWildfireSuppression_heatmaps.pdf   test return and forest saved, task x elevation;
                                           one row of cumulative_reward_multiple.pdf
- AerialWildfireSuppression_scalability.pdf  test return vs agent count, with the rule-based reference
- aws_test_returns.tex    PPO (mean +- sd over seeds), rule-based, random and no-op per task and elevation
- aws_ablation.tex        full model vs own reward only / no neighbour observations / local fire
                          observation (elevations 5 and 10), forest saved and return
- aws_heldout.tex         policies trained on elevations 1, 5, 9 tested on 2, 4, 6, 8, 10

    python tools/aws/make_figures.py results/aws_scalars.csv tools/aws/reference_returns.jsonl OUT_DIR

Runs that have not finished yet are simply missing; the script reports what it used.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

EXP = "AerialWildfireSuppression"
TASKS = ["Main", "Max. Extinguish", "Max. Prepare", "Min. Time Burning", "Protect Village",
         "Pick Up Water", "Drop Water", "Find Fire", "Find Village"]
LEVELS = list(range(1, 11))

TRAIN_COLOR = "#ff1d25"
TEST_COLOR = "#14dfb4"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("hivex", ["#14dfb4", "#fe931e", "#ff1d25"])

RETURN = "Environment/Cumulative Reward"
SAVED = f"{EXP}/Forest Saved"
METRIC_PANELS = [
    "Policy/Entropy", "Policy/Extrinsic Value Estimate", "Losses/Policy Loss", "Losses/Value Loss",
    "Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta", "Environment/Episode Length",
    SAVED, f"{EXP}/Trees Extinguished", f"{EXP}/Trees Protected", f"{EXP}/Water Drops",
    f"{EXP}/Drops On Fire", f"{EXP}/Crashes", f"{EXP}/Village Reached", f"{EXP}/Fire Duration",
    RETURN, "Policy/Extrinsic Reward",
]
HYPERPARAMETERS = {"Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta"}
ABLATIONS = [("own_weight_1", "Own reward only"), ("neighbour_observations_0", "No neighbour observations"),
             ("fire_observation_range_150", "Local fire observation")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})


def parse_run(run):
    keys = dict((k, int(v)) for k, v in re.findall(
        r"(terrain_elevation|task|run_id|agent_count|from)_(\d+)", run))
    m = re.search(r"task_\d+_(own_weight_1|neighbour_observations_0|fire_observation_range_150)", run)
    keys["ablation"] = m.group(1) if m else ""
    return keys


def load(scalars_csv):
    d = pd.read_csv(scalars_csv)
    d = d[d.experiment.str.startswith(EXP)].copy()
    keys = d.run.map(parse_run)
    for k in ["terrain_elevation", "task", "run_id", "agent_count", "from"]:
        d[k] = keys.map(lambda m: m.get(k, -1))
    d["ablation"] = keys.map(lambda m: m["ablation"])
    return d


def test_values(d, experiment, tag):
    """Per test run: mean over all test summaries."""
    t = d[(d.experiment == experiment) & (d.phase == "test") & (d.tag == tag)]
    return t.groupby(["terrain_elevation", "task", "agent_count", "from", "ablation", "run_id"]).value.mean().reset_index()


def mean_std(values, by):
    g = values.groupby(by).value
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0), "n": g.count()})


def load_reference(path):
    ref = {}
    if not Path(path).exists():
        return ref
    for line in open(path):
        r = json.loads(line)
        key = (r["task"], r["elevation"], r["policy"], r["extra"].get("agent_count", -1))
        ref[key] = r
    return ref


# ---------------------------------------------------------------- figures

def train_test_figure(d, level, task, out_dir):
    sel = d[(d.experiment == EXP) & (d.terrain_elevation == level) & (d.task == task)]
    if sel.empty:
        return False
    tags = [t for t in METRIC_PANELS if t in set(sel.tag)]
    cols = 4
    rows = int(np.ceil(len(tags) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 2.1 * rows))
    for ax, tag in zip(axes.flat, tags):
        tr = sel[(sel.phase == "train") & (sel.tag == tag)]
        for run_id, g in tr.groupby("run_id"):
            g = g.sort_values("step")
            ax.plot(g.step, g.value, color=TRAIN_COLOR, lw=0.8, alpha=0.8,
                    label="train" if run_id == tr.run_id.min() else None)
        te = sel[(sel.phase == "test") & (sel.tag == tag)]
        if not te.empty and tag not in HYPERPARAMETERS:
            m = te.groupby("run_id").value.mean()
            ax.axhline(m.mean(), color=TEST_COLOR, lw=1.2, label="test (mean)")
        ax.set_title(tag.split("/")[-1])
        ax.tick_params(labelsize=6)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes.flat[len(tags):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, loc="best")
    fig.suptitle(f"{EXP}: Terrain Elevation {level}, Task {task} ({TASKS[task]})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"{EXP}_results_terrain_elevation_{level}_task_{task}.pdf")
    plt.close(fig)
    return True


def heatmap(ax, cax, table, title, fmt):
    data = table.values.astype(float)
    im = ax.imshow(data, cmap=HEATMAP_CMAP, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        if not np.isnan(v):
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel("Terrain Elevation")
    ax.set_ylabel("Task")
    ax.set_title(title, fontsize=13)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=11)


def heatmap_figure(d, out_dir):
    ret = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])["mean"].unstack()
    sav = mean_std(test_values(d, EXP, SAVED), ["task", "terrain_elevation"])["mean"].unstack()
    # One row of cumulative_reward_multiple.pdf (1296 x 146 pt), axes where the other rows sit.
    W, H = 1296.0, 146.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    bottom, height = 39.6 / H, 84.0 / H
    for (x0, x1, c0, c1), table, title, fmt in [
        ((42.1, 534.6, 565.6, 569.9), ret, f"{EXP}: Cumulative Reward", ".1f"),
        ((668.9, 1161.4, 1193.0, 1196.6), sav, f"{EXP}: Forest Saved (%)", ".1f"),
    ]:
        ax = fig.add_axes([x0 / W, bottom, (x1 - x0) / W, height])
        cax = fig.add_axes([c0 / W, bottom, (c1 - c0) / W, height])
        heatmap(ax, cax, table, title, fmt)
    fig.savefig(out_dir / f"{EXP}_heatmaps.pdf")
    plt.close(fig)


def scalability_figure(d, ref, out_dir):
    v = test_values(d, EXP + "_agent_count", RETURN)
    if v.empty:
        return None
    s = mean_std(v, "agent_count")
    fig, ax = plt.subplots(figsize=(4.7, 2.6))
    ax.errorbar(s.index, s["mean"], yerr=s["std"], color=TEST_COLOR, marker="D", ms=5, lw=1.5,
                capsize=2, label="Environment/Cumulative Reward")
    rb = sorted((k[3], r["return"]) for k, r in ref.items() if k[2] == "rulebased" and k[3] > 0 and k[0] == 0)
    if rb:
        ax.plot([n for n, _ in rb], [r for _, r in rb], color="#fe931e", ls="--", marker="o", ms=4, lw=1.2,
                label="Rule-based reference")
    ax.set_title("Aerial Wildfire Suppression")
    ax.set_xlabel("Agent Count")
    ax.set_ylabel("Average Value")
    ax.set_xticks(s.index)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=True, ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"{EXP}_scalability.pdf")
    plt.close(fig)
    return s


# ---------------------------------------------------------------- tables

def cell(s, key):
    return f"{s.loc[key, 'mean']:.1f} $\\pm$ {s.loc[key, 'std']:.1f}" if key in s.index else "--"


def returns_table(d, ref, out_dir):
    s = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    lines = [r"\begin{tabular}{l l " + "r " * len(LEVELS) + "}", r"\toprule",
             "Task & Policy & " + " & ".join(str(e) for e in LEVELS) + r" \\", r"\midrule"]
    for task in range(len(TASKS)):
        rows = [("PPO", [cell(s, (task, e)) for e in LEVELS])]
        for policy, name in (("rulebased", "rule-based"), ("random", "random"), ("noop", "no-op")):
            rows.append((name, [f"{ref[(task, e, policy, -1)]['return']:.1f}"
                                if (task, e, policy, -1) in ref else "--" for e in LEVELS]))
        for k, (name, vals) in enumerate(rows):
            lead = f"{task}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"{lead} & {name} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if task < len(TASKS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out_dir / "aws_test_returns.tex").write_text("\n".join(lines) + "\n")
    return s


def reference_table(ref, out_dir):
    """Appendix table: no-op, random and rule-based returns per task and elevation, plus the
    share of the forest the unattended fire burns (from the no-op runs' Forest Saved)."""
    if not ref:
        return False
    lines = [r"\begin{table}[h!]",
             r"  \caption{Aerial Wildfire Suppression reference returns by terrain elevation level (seed 1234, eight episodes, mean over planes).}",
             r"  \label{aws-reference-returns}", r"  \centering", r"  \scriptsize", r"  \setlength{\tabcolsep}{3pt}",
             r"  \begin{tabular}{l l " + "r " * len(LEVELS) + "}", r"    \toprule",
             "    Task & Policy & " + " & ".join(str(e) for e in LEVELS) + r" \\", r"    \midrule"]
    for task in range(len(TASKS)):
        rows = []
        for policy, name in (("noop", "no-op"), ("random", "random"), ("rulebased", "rule-based")):
            vals = [f"{ref[(task, e, policy, -1)]['return']:.1f}" if (task, e, policy, -1) in ref else "--" for e in LEVELS]
            rows.append((name, vals))
        if task == 0:
            rows.append((r"burnt (\%)", [f"{100 - ref[(0, e, 'noop', -1)]['Forest Saved']:.0f}"
                                                  if (0, e, "noop", -1) in ref else "--" for e in LEVELS]))
        for k, (name, vals) in enumerate(rows):
            lead = f"{task + 1}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"    {lead} & {name} & " + " & ".join(vals) + r" \\")
        lines.append(r"    \midrule" if task < len(TASKS) - 1 else r"    \bottomrule")
    lines += [r"  \end{tabular}", r"\end{table}"]
    (out_dir / "aws_reference_returns.tex").write_text("\n".join(lines) + "\n")
    return True


def torchrl_rows():
    """TorchRL IPPO/MAPPO test returns per plane (agent_return) on elevation 10, camera off:
    mean +- sd over the seed runs, or None when the runs are missing."""
    import glob
    rows = []
    for algo, name in (("ppo", "IPPO (TorchRL, no camera)"), ("mappo", "MAPPO (TorchRL, no camera)")):
        seeds = []
        for f in sorted(glob.glob(f"D:/dev/hivex/results_torchrl/{algo}/AerialWildfireSuppression_coordination_seed*/test/*/metrics.jsonl")):
            vals = [json.loads(l).get("test/agent_return") for l in open(f) if l.strip()]
            vals = [v for v in vals if v is not None]  # the last line is a summary without it
            if vals:
                seeds.append(float(np.mean(vals)))
        if seeds:
            rows.append((name, float(np.mean(seeds)), float(np.std(seeds)), len(seeds)))
    return rows


def ablation_table(d, out_dir):
    full_ret = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    full_sav = mean_std(test_values(d, EXP, SAVED), ["task", "terrain_elevation"])
    abl_ret = mean_std(test_values(d, EXP + "_ablation", RETURN), ["ablation", "terrain_elevation"])
    abl_sav = mean_std(test_values(d, EXP + "_ablation", SAVED), ["ablation", "terrain_elevation"])
    if abl_ret.empty:
        return False
    levels = [5, 10]
    lines = [r"\begin{tabular}{l " + "r r " * len(levels) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Elevation {e}}}" for e in levels) + r" \\",
             " & " + " & ".join("Return & Saved (\\%)" for _ in levels) + r" \\", r"\midrule"]
    lines.append("Full model & " + " & ".join(f"{cell(full_ret, (0, e))} & {cell(full_sav, (0, e))}" for e in levels) + r" \\")
    for key, name in ABLATIONS:
        lines.append(f"{name} & " + " & ".join(f"{cell(abl_ret, (key, e))} & {cell(abl_sav, (key, e))}" for e in levels) + r" \\")
    tr = torchrl_rows()
    if tr:
        lines.append(r"\midrule")
        for name, m, sd, n in tr:
            lines.append(f"{name} & -- & -- & {m:.1f} $\\pm$ {sd:.1f} & -- " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "aws_ablation.tex").write_text("\n".join(lines) + "\n")
    return True


def heldout_table(d, out_dir):
    h = mean_std(test_values(d, EXP + "_heldout", RETURN), ["from", "terrain_elevation"])
    if h.empty:
        return False
    full = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    levels = [2, 4, 6, 8, 10]
    lines = [r"\begin{tabular}{l " + "r " * len(levels) + "}", r"\toprule",
             "Trained on & " + " & ".join(f"Elev. {e}" for e in levels) + r" \\", r"\midrule"]
    for src in sorted(set(h.index.get_level_values(0))):
        lines.append(f"Elevation {src} & " + " & ".join(cell(h, (src, e)) for e in levels) + r" \\")
    lines.append(r"\midrule")
    lines.append("Same elevation & " + " & ".join(cell(full, (0, e)) for e in levels) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "aws_heldout.tex").write_text("\n".join(lines) + "\n")
    return True


def main(scalars_csv, reference_jsonl, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(scalars_csv)
    ref = load_reference(reference_jsonl)

    done = [(e, t) for t in range(len(TASKS)) for e in LEVELS if train_test_figure(d, e, t, out_dir)]
    print(f"train/test figures: {len(done)} of {len(TASKS) * len(LEVELS)} elevation/task pairs")

    returns = returns_table(d, ref, out_dir)
    print("test runs per task/elevation:", returns["n"].value_counts().to_dict())
    heatmap_figure(d, out_dir)
    print("reference table:", reference_table(ref, out_dir))
    print("ablation table:", ablation_table(d, out_dir))
    print("held-out table:", heldout_table(d, out_dir))
    sc = scalability_figure(d, ref, out_dir)
    print("scalability:", "no runs yet" if sc is None else sc["mean"].round(1).to_dict())
    print(returns.round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

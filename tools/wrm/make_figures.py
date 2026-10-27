"""Wildfire Resource Management figures and LaTeX tables for the HIVEX paper.

Reads the scalar dump written by tools/wfc/extract_scalars.py and the reference returns
(tools/wrm/reference_returns.py jsonl), and writes into OUT_DIR:

- WildfireResourceManagement_results_terrain_elevation_<L>_task_<T>.pdf  train vs test (appendix)
- WildfireResourceManagement_heatmaps.pdf   test return and Resources at Threat, task x level;
                                            one row of cumulative_reward_multiple.pdf
- wrm_test_returns.tex   PPO (mean +- sd over seeds), rule-based, random and zero action per task and level
- wrm_ablation.tex       full model vs own reward only / team reward only / no neighbour observations /
                         no support coupling (level 3): own return, Team Performance, Resources at
                         Threat, Transfers
- wrm_heldout.tex        policies trained on levels 1, 3, 5 tested on 2 and 4

Team Performance is 100 x the episode mean of (1/9) sum_k threat_k x support_k, the quantity the
collective term pays, independent of the task's reward weights. The player logs it in reward
units as "Collective Performance" = 100 / M x that mean, M the task's largest step value (main
10, own reward 9, team reward 1, support coupling off 2), so it is multiplied back by M here.

    python tools/wrm/make_figures.py results/wrm_scalars.csv tools/wrm/ref_v4.jsonl OUT_DIR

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

EXP = "WildfireResourceManagement"
TASKS = ["Main", "Own Reward", "Team Reward"]
LEVELS = list(range(1, 6))
ABLATION_LEVEL = 3

TRAIN_COLOR = "#ff1d25"
TEST_COLOR = "#14dfb4"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("hivex", ["#14dfb4", "#fe931e", "#ff1d25"])

RETURN = "Environment/Cumulative Reward"
AT_THREAT = f"{EXP}/Resources at Threat"
COLLECTIVE = f"{EXP}/Collective Performance"
TRANSFERS = f"{EXP}/Transfers"
METRIC_PANELS = [
    "Policy/Entropy", "Policy/Extrinsic Value Estimate", "Losses/Policy Loss", "Losses/Value Loss",
    "Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta", "Environment/Episode Length",
    AT_THREAT, f"{EXP}/Unallocated Resources", TRANSFERS, f"{EXP}/Self Reward",
    f"{EXP}/Neighbour Reward", COLLECTIVE, f"{EXP}/Towers Seeing Fire", f"{EXP}/Mean Threat",
    f"{EXP}/Trees Burnt", f"{EXP}/Fire Starts", RETURN, "Policy/Extrinsic Reward",
]
HYPERPARAMETERS = {"Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta"}
# (key, label, M): ablation runs are task 0 with one env param changed
ABLATIONS = [("neighbour_observations_0", "No neighbour observations", 10.0),
             ("support_coupling_0", "No support coupling", 2.0)]
TASK_M = {0: 10.0, 1: 9.0, 2: 1.0}
REFERENCE_POLICIES = (("rule", "rule-based"), ("random", "random"), ("noop", "zero action"))

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})


def parse_run(run):
    keys = dict((k, int(v)) for k, v in re.findall(r"(terrain_elevation|task|run_id|from)_(\d+)", run))
    m = re.search(r"task_\d+_(" + "|".join(k for k, _, _ in ABLATIONS) + ")", run)
    keys["ablation"] = m.group(1) if m else ""
    r = re.search(r"task_\d+_(rule|random)_run_id", run)
    keys["refpol"] = r.group(1) if r else ""
    return keys


def load(scalars_csv):
    d = pd.read_csv(scalars_csv)
    d = d[d.experiment.str.startswith(EXP)].copy()
    keys = d.run.map(parse_run)
    for k in ["terrain_elevation", "task", "run_id", "from"]:
        d[k] = keys.map(lambda m: m.get(k, -1))
    d["ablation"] = keys.map(lambda m: m["ablation"])
    d["refpol"] = keys.map(lambda m: m["refpol"])
    # Team Performance from the logged collective term (see the module docstring)
    coll = d[d.tag == COLLECTIVE].copy()
    m_abl = {k: m for k, _, m in ABLATIONS}
    coll["value"] = coll.value * [m_abl.get(a, TASK_M.get(t, 10.0)) for a, t in zip(coll.ablation, coll.task)]
    coll["tag"] = "Team Performance"
    return pd.concat([d, coll], ignore_index=True)


def test_values(d, experiment, tag):
    """Per test run: mean over all test summaries."""
    t = d[(d.experiment == experiment) & (d.phase == "test") & (d.tag == tag)]
    return t.groupby(["terrain_elevation", "task", "from", "ablation", "refpol", "run_id"]).value.mean().reset_index()


def reference_tests(d, tag):
    """Built-in policies run through the PPO test protocol (experiment ..._reference)."""
    v = test_values(d, EXP + "_reference", tag)
    return mean_std(v, ["refpol", "task", "terrain_elevation"]) if not v.empty else None


def mean_std(values, by):
    g = values.groupby(by).value
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0), "n": g.count()})


def load_reference(path):
    ref = {}
    if not Path(path).exists():
        return ref
    for line in open(path):
        r = json.loads(line)
        r["Team Performance"] = r.get("Collective Performance", 0.0) * TASK_M[r["task"]]
        ref[(r["task"], r["level"], r["policy"])] = r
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


def task_level_grid(d, tag):
    """Test mean over seeds, task x level, with every task and level present (missing = NaN)."""
    v = test_values(d, EXP, tag)
    grid = pd.DataFrame(np.nan, index=range(len(TASKS)), columns=LEVELS)
    if not v.empty:
        m = mean_std(v, ["task", "terrain_elevation"])["mean"]
        for (task, level), x in m.items():
            if task in grid.index and level in grid.columns:
                grid.loc[task, level] = x
    return grid


def heatmap(ax, cax, table, title, fmt):
    data = table.values.astype(float)
    # pcolormesh rather than imshow (matplotlib 3.7.0 writes few-colour PDF images sheared)
    im = ax.pcolormesh(np.arange(data.shape[1] + 1) - 0.5, np.arange(data.shape[0] + 1) - 0.5,
                       np.ma.masked_invalid(data), cmap=HEATMAP_CMAP)
    ax.set_xlim(-0.5, data.shape[1] - 0.5)
    ax.set_ylim(data.shape[0] - 0.5, -0.5)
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
    ret = task_level_grid(d, RETURN)
    at_threat = task_level_grid(d, AT_THREAT)
    # One row of cumulative_reward_multiple.pdf (1296 x 146 pt), axes where the other rows sit.
    W, H = 1296.0, 146.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    bottom, height = 39.6 / H, 84.0 / H
    for (x0, x1, c0, c1), table, title, fmt in [
        ((42.1, 534.6, 565.6, 569.9), ret, f"{EXP}: Cumulative Reward", ".1f"),
        ((668.9, 1161.4, 1193.0, 1196.6), at_threat, f"{EXP}: Resources at Threat (%)", ".1f"),
    ]:
        ax = fig.add_axes([x0 / W, bottom, (x1 - x0) / W, height])
        cax = fig.add_axes([c0 / W, bottom, (c1 - c0) / W, height])
        heatmap(ax, cax, table, title, fmt)
    fig.savefig(out_dir / f"{EXP}_heatmaps.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- tables

def cell(s, key, fmt=".1f"):
    return f"{s.loc[key, 'mean']:{fmt}} $\\pm$ {s.loc[key, 'std']:{fmt}}" if key in s.index else "--"


def returns_table(d, ref, out_dir):
    s = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    rt = reference_tests(d, RETURN)
    lines = [r"\begin{tabular}{l l " + "r " * len(LEVELS) + "}", r"\toprule",
             "Task & Policy & " + " & ".join(str(e) for e in LEVELS) + r" \\", r"\midrule"]
    for task in range(len(TASKS)):
        rows = [("PPO", [cell(s, (task, e)) for e in LEVELS])]
        for policy, name in REFERENCE_POLICIES:
            if rt is not None and policy in ("rule", "random") and (policy, task, LEVELS[0]) in rt.index:
                rows.append((name, [cell(rt, (policy, task, e)) for e in LEVELS]))
            else:
                rows.append((name, [f"{ref[(task, e, policy)]['return']:.1f}" if (task, e, policy) in ref else "--"
                                    for e in LEVELS]))
        for k, (name, vals) in enumerate(rows):
            lead = f"{task + 1}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"{lead} & {name} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if task < len(TASKS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out_dir / "wrm_test_returns.tex").write_text("\n".join(lines) + "\n")
    return s


def ablation_table(d, ref, out_dir):
    e = ABLATION_LEVEL
    metrics = [RETURN, "Team Performance", AT_THREAT, TRANSFERS]
    full = {m: mean_std(test_values(d, EXP, m), ["task", "terrain_elevation"]) for m in metrics}
    abl = {m: mean_std(test_values(d, EXP + "_ablation", m), ["ablation", "terrain_elevation"]) for m in metrics}
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule",
             r"Variant & Return & Team Perf. & At Threat (\%) & Transfers \\",
             r"\midrule"]
    for task, name in [(0, "Full model (main task)"), (1, "Own reward only (task 2)"), (2, "Team reward only (task 3)")]:
        lines.append(f"{name} & " + " & ".join(cell(full[m], (task, e), ".2f" if m == TRANSFERS else ".1f")
                                               for m in metrics) + r" \\")
    for key, name, _ in ABLATIONS:
        lines.append(f"{name} & " + " & ".join(cell(abl[m], (key, e), ".2f" if m == TRANSFERS else ".1f")
                                               for m in metrics) + r" \\")
    lines.append(r"\midrule")
    rts = {m: reference_tests(d, m) for m in metrics}
    if rts[RETURN] is not None and ("rule", 0, e) in rts[RETURN].index:
        lines.append("Rule-based (main task) & " + " & ".join(cell(rts[m], ("rule", 0, e), ".2f" if m == TRANSFERS else ".1f")
                                                         for m in metrics) + r" \\")
        r = None
    else:
        r = ref.get((0, e, "rule"))
    if r:
        lines.append(f"Rule-based (main task) & {r['return']:.1f} & {r['Team Performance']:.1f} & "
                     f"{r['Resources at Threat']:.1f} & {r['Transfers']:.2f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "wrm_ablation.tex").write_text("\n".join(lines) + "\n")
    return not abl[RETURN].empty


def heldout_table(d, out_dir):
    h_ret = mean_std(test_values(d, EXP + "_heldout", RETURN), ["from", "terrain_elevation"])
    h_thr = mean_std(test_values(d, EXP + "_heldout", AT_THREAT), ["from", "terrain_elevation"])
    if h_ret.empty:
        return False
    full_ret = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    full_thr = mean_std(test_values(d, EXP, AT_THREAT), ["task", "terrain_elevation"])
    levels = [2, 4]
    lines = [r"\begin{tabular}{l " + "r r " * len(levels) + "}", r"\toprule",
             "Trained on & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Level {e}}}" for e in levels) + r" \\",
             " & " + " & ".join("Return & At Threat (\\%)" for _ in levels) + r" \\", r"\midrule"]
    for src in sorted(set(h_ret.index.get_level_values(0))):
        lines.append(f"Level {src} & " + " & ".join(f"{cell(h_ret, (src, e))} & {cell(h_thr, (src, e))}"
                                                     for e in levels) + r" \\")
    lines.append(r"\midrule")
    lines.append("Same level & " + " & ".join(f"{cell(full_ret, (0, e))} & {cell(full_thr, (0, e))}"
                                               for e in levels) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "wrm_heldout.tex").write_text("\n".join(lines) + "\n")
    return True


def main(scalars_csv, reference_jsonl, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(scalars_csv)
    ref = load_reference(reference_jsonl)

    done = [(e, t) for t in range(len(TASKS)) for e in LEVELS if train_test_figure(d, e, t, out_dir)]
    print(f"train/test figures: {len(done)} of {len(TASKS) * len(LEVELS)} level/task pairs")
    returns = returns_table(d, ref, out_dir)
    print("test runs per task/level:", returns["n"].value_counts().to_dict())
    heatmap_figure(d, out_dir)
    print("ablation table:", ablation_table(d, ref, out_dir))
    print("held-out table:", heldout_table(d, out_dir))
    print(returns.round(1).to_string())
    for m in ["Team Performance", AT_THREAT, TRANSFERS, f"{EXP}/Unallocated Resources"]:
        s = mean_std(test_values(d, EXP, m), ["task", "terrain_elevation"])
        print(m, s["mean"].round(2).unstack().to_string(), sep="\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

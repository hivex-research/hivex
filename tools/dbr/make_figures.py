"""Drone-Based Reforestation figures and LaTeX tables for the HIVEX paper.

Reads the scalar dump written by tools/wfc/extract_scalars.py, the reference-policy returns
(tools/dbr/reference_policies.py) and the agent-count references in tools/dbr/coupling_v13,
and writes into OUT_DIR:

- DroneBasedReforestation_results_terrain_elevation_<L>_task_<T>.pdf  train vs test (appendix)
- DroneBasedReforestation_heatmaps.pdf   test return and restored area (surveyed area for
                                         task 2), task x level; one row of cumulative_reward_multiple.pdf
- DroneBasedReforestation_scalability.pdf  test return per drone, restored area and restored area
                                           per drone vs agent count, with the rule-based reference
- dbr_test_returns.tex    PPO (mean +- sd over seeds), rule-based, random and zero action per task and level
- dbr_ablation.tex        full model vs own reward only / private survey maps / no neighbour
                          observations / no map camera / no queue at the pad (level 3, task 0),
                          return and restored area
- dbr_heldout.tex         policies trained on levels 1, 3, 5 tested on 2 and 4

    python tools/dbr/make_figures.py results/dbr_scalars.csv tools/dbr/reference_returns.jsonl OUT_DIR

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

EXP = "DroneBasedReforestation"
TASKS = ["Main", "No Battery", "Survey", "Return Home", "Find Site"]
LEVELS = list(range(1, 6))
SURVEY_TASK = 2  # nothing is planted: its area metric is the surveyed area
ABLATION_LEVEL = 3

TRAIN_COLOR = "#ff1d25"
TEST_COLOR = "#14dfb4"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("hivex", ["#14dfb4", "#fe931e", "#ff1d25"])

RETURN = "Environment/Cumulative Reward"
RESTORED = f"{EXP}/Restored Area"
SURVEYED = f"{EXP}/Surveyed Area"
METRIC_PANELS = [
    "Policy/Entropy", "Policy/Extrinsic Value Estimate", "Losses/Policy Loss", "Losses/Value Loss",
    "Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta", "Environment/Episode Length",
    RESTORED, SURVEYED, f"{EXP}/Pods Planted", f"{EXP}/Viable Pods",
    f"{EXP}/Wasted Pods", f"{EXP}/Mean Pod Quality", f"{EXP}/Sorties", f"{EXP}/Queue Steps",
    f"{EXP}/Forced Landings", f"{EXP}/Forced Landing Distance", f"{EXP}/Distance Flown", f"{EXP}/Tasks Completed",
    RETURN, "Policy/Extrinsic Reward",
]
HYPERPARAMETERS = {"Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta"}
ABLATIONS = [("own_weight_1", "Own reward only"), ("shared_survey_0", "Private survey maps"),
             ("neighbour_observations_0", "No neighbour observations"),
             ("visual_observations_0", "No map camera"), ("station_capacity_99", "No queue at the pad")]
REFERENCE_POLICIES = (("rulebased", "rule-based"), ("random", "random"), ("noop", "zero action"))
# agent-count references, task 0 level 3 (rule-based with the shared survey map; noop/random at 2 and 9)
AGENT_COUNT_REFERENCES = [Path(__file__).parent / "coupling_v13" / f for f in
                          ("n1_s1.jsonl", "agent_count_2.jsonl", "n3_s1.jsonl", "n6_s1.jsonl", "agent_count_9.jsonl")]

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})


def parse_run(run):
    keys = dict((k, int(v)) for k, v in re.findall(
        r"(terrain_elevation|task|run_id|agent_count|from)_(\d+)", run))
    m = re.search(r"task_\d+_(" + "|".join(k for k, _ in ABLATIONS) + ")", run)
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
        key = (r["task"], r["level"], r["policy"], int(r["extra"].get("agent_count", -1)))
        ref[key] = r
    return ref


def load_agent_count_reference():
    ref = {}
    for path in AGENT_COUNT_REFERENCES:
        if path.exists():
            ref.update(load_reference(path))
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
    # pcolormesh rather than imshow: with missing runs the image has <= 16 colours, and matplotlib
    # 3.7.0 writes such 4-bit PDF images with a wrong row length (sheared cells). Same layout as imshow.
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
    area = task_level_grid(d, RESTORED)
    area.loc[SURVEY_TASK] = task_level_grid(d, SURVEYED).loc[SURVEY_TASK]
    area.index = [f"{t}*" if t == SURVEY_TASK else str(t) for t in area.index]
    # One row of cumulative_reward_multiple.pdf (1296 x 146 pt), axes where the other rows sit.
    W, H = 1296.0, 146.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    bottom, height = 39.6 / H, 84.0 / H
    for (x0, x1, c0, c1), table, title, fmt in [
        ((42.1, 534.6, 565.6, 569.9), ret, f"{EXP}: Cumulative Reward", ".1f"),
        ((668.9, 1161.4, 1193.0, 1196.6), area, f"{EXP}: Restored Area (%), *Surveyed", ".1f"),
    ]:
        ax = fig.add_axes([x0 / W, bottom, (x1 - x0) / W, height])
        cax = fig.add_axes([c0 / W, bottom, (c1 - c0) / W, height])
        heatmap(ax, cax, table, title, fmt)
    fig.savefig(out_dir / f"{EXP}_heatmaps.pdf")
    plt.close(fig)


def scalability_figure(d, ref, out_dir):
    ret = test_values(d, EXP + "_agent_count", RETURN)
    if ret.empty:
        return None
    area = test_values(d, EXP + "_agent_count", RESTORED)
    area_per_drone = area.assign(value=area.value / area.agent_count)
    rb = {k[3]: r for k, r in ref.items() if k[2] == "rulebased" and k[3] > 0 and k[0] == 0}
    counts = sorted(rb)
    panels = [
        (ret, "Return per drone", "Cumulative Reward", [rb[n]["return"] for n in counts]),
        (area, "Restored Area (team)", "Restored Area (%)", [rb[n]["Restored Area"] for n in counts]),
        (area_per_drone, "Restored Area per drone", "Restored Area (%) / drone",
         [rb[n]["Restored Area"] / n for n in counts]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.6))
    s_ret = None
    for ax, (values, title, ylabel, ref_values) in zip(axes, panels):
        if values.empty:
            ax.axis("off")
            continue
        s = mean_std(values, "agent_count")
        s_ret = s if s_ret is None else s_ret
        ax.errorbar(s.index, s["mean"], yerr=s["std"], color=TEST_COLOR, marker="D", ms=5, lw=1.5,
                    capsize=2, label="PPO (test)")
        if counts:
            ax.plot(counts, ref_values, color="#fe931e", ls="--", marker="o", ms=4, lw=1.2,
                    label="Rule-based reference")
        ax.set_title(title)
        ax.set_xlabel("Agent Count")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(set(s.index) | set(counts)))
        ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=True, ncol=2, fontsize=7)
    fig.suptitle("Drone-Based Reforestation", fontsize=10)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out_dir / f"{EXP}_scalability.pdf")
    plt.close(fig)
    return s_ret


# ---------------------------------------------------------------- tables

def cell(s, key):
    return f"{s.loc[key, 'mean']:.1f} $\\pm$ {s.loc[key, 'std']:.1f}" if key in s.index else "--"


def returns_table(d, ref, out_dir):
    s = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    lines = [r"\begin{tabular}{l l " + "r " * len(LEVELS) + "}", r"\toprule",
             "Task & Policy & " + " & ".join(str(e) for e in LEVELS) + r" \\", r"\midrule"]
    for task in range(len(TASKS)):
        rows = [("PPO", [cell(s, (task, e)) for e in LEVELS])]
        for policy, name in REFERENCE_POLICIES:
            rows.append((name, [f"{ref[(task, e, policy, -1)]['return']:.1f}"
                                if (task, e, policy, -1) in ref else "--" for e in LEVELS]))
        for k, (name, vals) in enumerate(rows):
            lead = f"{task}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"{lead} & {name} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if task < len(TASKS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out_dir / "dbr_test_returns.tex").write_text("\n".join(lines) + "\n")
    return s


def ablation_table(d, out_dir):
    full_ret = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    full_area = mean_std(test_values(d, EXP, RESTORED), ["task", "terrain_elevation"])
    abl_ret = mean_std(test_values(d, EXP + "_ablation", RETURN), ["ablation", "terrain_elevation"])
    abl_area = mean_std(test_values(d, EXP + "_ablation", RESTORED), ["ablation", "terrain_elevation"])
    if abl_ret.empty:
        return False
    e = ABLATION_LEVEL
    lines = [r"\begin{tabular}{l r r}", r"\toprule",
             r"Variant & Return & Restored Area (\%) \\", r"\midrule"]
    lines.append(f"Full model & {cell(full_ret, (0, e))} & {cell(full_area, (0, e))}" + r" \\")
    for key, name in ABLATIONS:
        lines.append(f"{name} & {cell(abl_ret, (key, e))} & {cell(abl_area, (key, e))}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "dbr_ablation.tex").write_text("\n".join(lines) + "\n")
    return True


def heldout_table(d, out_dir):
    h_ret = mean_std(test_values(d, EXP + "_heldout", RETURN), ["from", "terrain_elevation"])
    h_area = mean_std(test_values(d, EXP + "_heldout", RESTORED), ["from", "terrain_elevation"])
    if h_ret.empty:
        return False
    full_ret = mean_std(test_values(d, EXP, RETURN), ["task", "terrain_elevation"])
    full_area = mean_std(test_values(d, EXP, RESTORED), ["task", "terrain_elevation"])
    levels = [2, 4]
    lines = [r"\begin{tabular}{l " + "r r " * len(levels) + "}", r"\toprule",
             "Trained on & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{Level {e}}}" for e in levels) + r" \\",
             " & " + " & ".join("Return & Restored (\\%)" for _ in levels) + r" \\", r"\midrule"]
    for src in sorted(set(h_ret.index.get_level_values(0))):
        lines.append(f"Level {src} & " + " & ".join(f"{cell(h_ret, (src, e))} & {cell(h_area, (src, e))}"
                                                     for e in levels) + r" \\")
    lines.append(r"\midrule")
    lines.append("Same level & " + " & ".join(f"{cell(full_ret, (0, e))} & {cell(full_area, (0, e))}"
                                               for e in levels) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "dbr_heldout.tex").write_text("\n".join(lines) + "\n")
    return True


def main(scalars_csv, reference_jsonl, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(scalars_csv)
    ref = load_reference(reference_jsonl)
    ref_counts = load_agent_count_reference()

    done = [(e, t) for t in range(len(TASKS)) for e in LEVELS if train_test_figure(d, e, t, out_dir)]
    print(f"train/test figures: {len(done)} of {len(TASKS) * len(LEVELS)} level/task pairs")

    returns = returns_table(d, ref, out_dir)
    print("test runs per task/level:", returns["n"].value_counts().to_dict())
    heatmap_figure(d, out_dir)
    print("ablation table:", ablation_table(d, out_dir))
    print("held-out table:", heldout_table(d, out_dir))
    sc = scalability_figure(d, ref_counts, out_dir)
    print("scalability:", "no runs yet" if sc is None else sc["mean"].round(1).to_dict())
    print(returns.round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

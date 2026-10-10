"""Wind Farm Control figures and LaTeX tables for the HIVEX paper.

Reads the scalar dump written by extract_scalars.py and the reference-policy returns,
and writes into OUT_DIR:

- WindFarmControl_results_pattern_<P>_task_<T>.pdf   train vs test metrics (appendix)
- WindFarmControl_heatmaps.pdf      test return and farm efficiency, task x pattern; same
                                    style as the WFC row of cumulative_reward_multiple.pdf
- WindFarmControl_scalability.pdf   test return vs agent count (WFC panel of the
                                    scalability figure)
- WindFarmControl_wake_steering.pdf test farm power and wake loss: shared reward (task 0)
                                    vs own reward (task 2) vs the greedy controller
- wfc_test_returns.tex, wfc_wake_steering.tex   LaTeX tables

    python tools/wfc/make_figures.py results/hivex_scalars.csv \
        tools/wfc/reference_returns.jsonl OUT_DIR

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

PATTERNS = ["Default", "Grid", "Chain", "Circle", "Square", "Cross", "Two Rows", "Field", "Random"]
TASKS = ["Farm Energy", "Avoid Damage", "Individual Energy"]

# styles of the existing paper figures
TRAIN_COLOR = "#ff1d25"
TEST_COLOR = "#14dfb4"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("hivex", ["#14dfb4", "#fe931e", "#ff1d25"])
# categorical slots 1-3 of the reference palette (validated all-pairs, light mode)
SERIES = {"greedy": "#2a78d6", "own": "#eb6834", "shared": "#1baf7a"}

RETURN = "Environment/Cumulative Reward"
METRIC_PANELS = [
    "Policy/Entropy", "Policy/Extrinsic Value Estimate", "Losses/Policy Loss", "Losses/Value Loss",
    "Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta", "Environment/Episode Length",
    "WindFarmControl/Mean Turbine Power", "WindFarmControl/Farm Efficiency",
    "WindFarmControl/Wake Loss", "WindFarmControl/Yaw Misalignment (deg)",
    "WindFarmControl/Damage", "WindFarmControl/Gust Exposure",
    RETURN, "Policy/Extrinsic Reward",
]
HYPERPARAMETERS = {"Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})


def parse_run(run):
    keys = dict((k, int(v)) for k, v in re.findall(r"(pattern|task|run_id|agent_count)_(\d+)", run))
    return keys


def load(scalars_csv):
    d = pd.read_csv(scalars_csv)
    d = d[d.experiment.isin(["WindFarmControl", "WindFarmControl_agent_count"])].copy()
    keys = d.run.map(parse_run)
    for k in ["pattern", "task", "run_id", "agent_count"]:
        d[k] = keys.map(lambda m: m.get(k, -1))
    return d


def test_values(d, experiment, tag):
    """Per test run: mean over all test summaries (as in the existing paper figures)."""
    t = d[(d.experiment == experiment) & (d.phase == "test") & (d.tag == tag)]
    return t.groupby(["pattern", "task", "agent_count", "run_id"]).value.mean().reset_index()


def mean_std(values, by):
    g = values.groupby(by).value
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0), "n": g.count()})


def load_reference(path):
    rows = [json.loads(line) for line in open(path)]
    ref = {}
    for r in rows:
        ref[(r["task"], r["pattern"], r["policy"])] = r
    return ref


# ---------------------------------------------------------------- figures

def train_test_figure(d, pattern, task, out_dir):
    sel = d[(d.experiment == "WindFarmControl") & (d.pattern == pattern) & (d.task == task)]
    if sel.empty:
        return False
    tags = [t for t in METRIC_PANELS if t in set(sel.tag)]
    cols = 6
    rows = int(np.ceil(len(tags) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.3, rows * 1.75), squeeze=False)
    for ax, tag in zip(axes.flat, tags):
        tr = sel[(sel.phase == "train") & (sel.tag == tag)]
        if not tr.empty:
            g = tr.groupby("step").value
            steps = g.mean().index.values
            ax.plot(steps, g.mean().values, color=TRAIN_COLOR, lw=1.2, label="training")
            ax.fill_between(steps, g.min().values, g.max().values, color=TRAIN_COLOR, alpha=0.2, lw=0)
        te = sel[(sel.phase == "test") & (sel.tag == tag)]
        if not te.empty and tag not in HYPERPARAMETERS:
            per_run = te.groupby("run_id").value.mean()
            x0, x1 = (steps.min(), steps.max()) if not tr.empty else (0, 1)
            ax.hlines(per_run.mean(), x0, x1, color=TEST_COLOR, lw=1.4, label="test (mean)")
            ax.fill_between([x0, x1], per_run.min(), per_run.max(), color=TEST_COLOR, alpha=0.25, lw=0)
        ax.set_title(tag.split("/")[-1])
        ax.set_xlabel("Step")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes.flat[len(tags):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    for ax in axes.flat:
        h, l = ax.get_legend_handles_labels()
        if len(h) > len(handles):
            handles, labels = h, l
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False)
    fig.suptitle(f"WindFarmControl Train & Test Metrics: Pattern: {pattern}, Task: {task}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_dir / f"WindFarmControl_results_pattern_{pattern}_task_{task}.pdf")
    plt.close(fig)
    return True


def heatmap(ax, cax, table, title, fmt):
    data = table.values.astype(float)
    im = ax.imshow(data, cmap=HEATMAP_CMAP, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        if not np.isnan(v):
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=11)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel("Pattern")
    ax.set_ylabel("Task")
    ax.set_title(title, fontsize=13)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=11)


def heatmap_figure(d, out_dir):
    ret = mean_std(test_values(d, "WindFarmControl", RETURN), ["task", "pattern"])["mean"].unstack()
    eff = mean_std(test_values(d, "WindFarmControl", "WindFarmControl/Farm Efficiency"),
                   ["task", "pattern"])["mean"].unstack()
    # One row of cumulative_reward_multiple.pdf (1296 x 146 pt); axes placed where the other
    # rows' heatmaps and colorbars sit (measured in pt) so the spliced row lines up.
    W, H = 1296.0, 146.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    bottom, height = 39.6 / H, 84.0 / H
    for (x0, x1, c0, c1), table, title, fmt in [
        ((42.1, 534.6, 565.6, 569.9), ret, "WindFarmControl: Cumulative Reward", ".1f"),
        ((668.9, 1161.4, 1193.0, 1196.6), eff, "WindFarmControl: Farm Efficiency", ".3f"),
    ]:
        ax = fig.add_axes([x0 / W, bottom, (x1 - x0) / W, height])
        cax = fig.add_axes([c0 / W, bottom, (c1 - c0) / W, height])
        heatmap(ax, cax, table, title, fmt)
    fig.savefig(out_dir / "WindFarmControl_heatmaps.pdf")
    plt.close(fig)


def scalability_figure(d, out_dir):
    v = test_values(d, "WindFarmControl_agent_count", RETURN)
    if v.empty:
        return None
    s = mean_std(v, "agent_count")
    fig, ax = plt.subplots(figsize=(4.7, 2.6))
    ax.errorbar(s.index, s["mean"], yerr=s["std"], color=TEST_COLOR, marker="D", ms=5, lw=1.5,
                capsize=2, label="Environment/Cumulative Reward")
    # greedy controller at the same agent counts (reference_policies.py with agent_count)
    ref_path = Path(__file__).with_name("reference_returns_agent_count.jsonl")
    if ref_path.exists():
        greedy = sorted((r["extra"]["agent_count"], r["return"]) for r in map(json.loads, open(ref_path))
                        if r["policy"] == "greedy")
        ax.plot([n for n, _ in greedy], [v for _, v in greedy], color="#fe931e", ls="--", marker="o",
                ms=4, lw=1.2, label="Greedy controller")
    ax.set_title("Wind Farm Control")
    ax.set_xlabel("Agent Count")
    ax.set_ylabel("Average Value")
    ax.set_xticks(s.index)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=True, ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "WindFarmControl_scalability.pdf")
    plt.close(fig)
    return s


def wake_steering_figure(d, ref, out_dir):
    power = mean_std(test_values(d, "WindFarmControl", "WindFarmControl/Mean Turbine Power"), ["task", "pattern"])
    wake = mean_std(test_values(d, "WindFarmControl", "WindFarmControl/Wake Loss"), ["task", "pattern"])
    patterns = sorted(set(power.loc[0].index) & set(power.loc[2].index)) if {0, 2} <= set(power.index.get_level_values(0)) else []
    if not patterns:
        return None
    x = np.arange(len(patterns))
    width = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(10, 2.8))
    series = [
        ("greedy", "Greedy controller",
         lambda p, q: (ref[(0, p, "greedy")]["Mean Turbine Power"] if q == "power" else ref[(0, p, "greedy")]["Wake Loss"]) * 100, None),
        ("own", "PPO, own reward (task 3)", None, 2),
        ("shared", "PPO, shared reward (task 1)", None, 0),
    ]
    for ax, (quantity, table, ylabel) in zip(axes, [("power", power, "Mean turbine power (% rated)"),
                                                     ("wake", wake, "Wake loss (%)")]):
        for k, (key, label, ref_fn, task) in enumerate(series):
            if ref_fn is not None:
                vals, errs = [ref_fn(p, quantity) for p in patterns], None
            else:
                vals = [table.loc[(task, p), "mean"] * 100 for p in patterns]
                errs = [table.loc[(task, p), "std"] * 100 for p in patterns]
            ax.bar(x + (k - 1) * width, vals, width - 0.03, yerr=errs, color=SERIES[key], label=label,
                   error_kw={"lw": 0.8, "capsize": 1.5})
        ax.set_xticks(x, [PATTERNS[p] for p in patterns], rotation=30, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylim(50, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out_dir / "WindFarmControl_wake_steering.pdf")
    plt.close(fig)
    return power, wake, patterns


# ---------------------------------------------------------------- tables

def returns_table(d, ref, out_dir):
    s = mean_std(test_values(d, "WindFarmControl", RETURN), ["task", "pattern"])
    lines = [r"\begin{tabular}{l l " + "r " * 9 + "}", r"\toprule",
             "Task & Policy & " + " & ".join(str(p) for p in range(9)) + r" \\", r"\midrule"]
    for task in range(3):
        # Individual Energy shares Farm Energy's physics; for the fixed reference policies both
        # returns equal the farm-mean power, so it reuses the Farm Energy references
        ref_task = 1 if task == 1 else 0
        rows = [("PPO", [f"{s.loc[(task, p), 'mean']:.1f} $\\pm$ {s.loc[(task, p), 'std']:.1f}"
                         if (task, p) in s.index else "--" for p in range(9)])]
        for policy in ("greedy", "random"):
            rows.append((policy, [f"{ref[(ref_task, p, policy)]['return']:.1f}"
                                  if (ref_task, p, policy) in ref else "--" for p in range(9)]))
        for k, (name, vals) in enumerate(rows):
            lead = f"{task + 1}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"{lead} & {name} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if task < 2 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out_dir / "wfc_test_returns.tex").write_text("\n".join(lines) + "\n")
    return s


def wake_table(power, wake, ref, patterns, out_dir):
    lines = [r"\begin{tabular}{l " + "r " * len(patterns) + "}", r"\toprule",
             " & " + " & ".join(PATTERNS[p] for p in patterns) + r" \\", r"\midrule",
             r"\multicolumn{" + str(len(patterns) + 1) + r"}{l}{\textit{Mean turbine power (\% rated)}} \\"]
    def row(name, fn):
        return name + " & " + " & ".join(fn(p) for p in patterns) + r" \\"
    lines.append(row("Greedy", lambda p: f"{100 * ref[(0, p, 'greedy')]['Mean Turbine Power']:.1f}"))
    lines.append(row("PPO, own reward", lambda p: f"{100 * power.loc[(2, p), 'mean']:.1f}"))
    lines.append(row("PPO, shared reward", lambda p: f"{100 * power.loc[(0, p), 'mean']:.1f}"))
    lines += [r"\midrule", r"\multicolumn{" + str(len(patterns) + 1) + r"}{l}{\textit{Wake loss (\%)}} \\"]
    lines.append(row("Greedy", lambda p: f"{100 * ref[(0, p, 'greedy')]['Wake Loss']:.1f}"))
    lines.append(row("PPO, own reward", lambda p: f"{100 * wake.loc[(2, p), 'mean']:.1f}"))
    lines.append(row("PPO, shared reward", lambda p: f"{100 * wake.loc[(0, p), 'mean']:.1f}"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "wfc_wake_steering.tex").write_text("\n".join(lines) + "\n")


def main(scalars_csv, reference_jsonl, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(scalars_csv)
    ref = load_reference(reference_jsonl)

    done = [(p, t) for t in range(3) for p in range(9) if train_test_figure(d, p, t, out_dir)]
    print(f"train/test figures: {len(done)} of 27 pattern/task pairs")

    returns = returns_table(d, ref, out_dir)
    print("test runs per pattern/task:", returns["n"].value_counts().to_dict())
    heatmap_figure(d, out_dir)

    ws = wake_steering_figure(d, ref, out_dir)
    if ws:
        wake_table(ws[0], ws[1], ref, ws[2], out_dir)
        print("wake-steering comparison over patterns:", ws[2])
    else:
        print("wake-steering comparison: needs tasks 0 and 2")

    sc = scalability_figure(d, out_dir)
    print("scalability:", "no runs yet" if sc is None else sc["mean"].round(1).to_dict())

    print(returns.round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

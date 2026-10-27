"""Ocean Plastic Collection figures and LaTeX tables for the HIVEX paper.

Reads the scalar dump written by tools/wfc/extract_scalars.py and the reference-policy
returns (tools/opc/reference_policies.py), and writes into OUT_DIR:

- OceanPlasticCollection_results_pattern_None_task_<T>.pdf  train vs test (appendix)
- OceanPlasticCollection_heatmaps.pdf   test return and crash rate per task;
                                        one row of cumulative_reward_multiple.pdf
- OceanPlasticCollection_scalability.pdf  test return per vessel vs vessel count, with the rule-based reference
- opc_test_returns.tex    PPO (mean +- sd over seeds), rule-based, random and no-op per task
- opc_ablation.tex        full model vs own reward only / no neighbour observations / no collision
                          penalty, return, collected per vessel and crash rate; TorchRL IPPO/MAPPO rows
- opc_heldout.tex         policies trained with vessels spawned anywhere, tested on a tight spawn
                          (rule-based column from tools/opc/reference_returns_heldout.jsonl)
- opc_reference_returns.tex  reference returns by task, policy and vessel count

    python tools/opc/make_figures.py results/opc_scalars.csv tools/opc/reference_returns.jsonl OUT_DIR

Runs that have not finished yet are simply missing; the script reports what it used.
"""
import glob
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

EXP = "OceanPlasticCollection"
TASKS = ["Plastic Collection", "Find Polluted Area", "Group Up", "Avoid Plastic"]

TRAIN_COLOR = "#ff1d25"
TEST_COLOR = "#14dfb4"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("hivex", ["#14dfb4", "#fe931e", "#ff1d25"])

RETURN = "Environment/Cumulative Reward"
COLLECTED = f"{EXP}/Collected Per Vessel"
FRACTION = f"{EXP}/Collection Fraction"
CRASH = f"{EXP}/Crash Rate"
COLLISIONS = f"{EXP}/Collisions"
BORDER = f"{EXP}/Border Exits"
METRIC_PANELS = [
    "Policy/Entropy", "Policy/Extrinsic Value Estimate", "Losses/Policy Loss", "Losses/Value Loss",
    "Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta", "Environment/Episode Length",
    FRACTION, COLLECTED, CRASH, COLLISIONS, BORDER, f"{EXP}/Mean Density", f"{EXP}/Distance Travelled",
    f"{EXP}/Plastic Hits", f"{EXP}/Min Group Spread", f"{EXP}/Group Success Rate",
    RETURN, "Policy/Extrinsic Reward",
]
HYPERPARAMETERS = {"Policy/Learning Rate", "Policy/Epsilon", "Policy/Beta"}
ABLATIONS = [("own_reward_weight_1", "Own reward only"), ("neighbour_observations_0", "No neighbour observations"),
             ("collision_penalty_0", "No collision penalty")]
# metric shown next to the return per task in the heat map and the returns table
TASK_METRIC = {0: (FRACTION, "Collected (\%)", 100.0), 1: (f"{EXP}/Mean Density", "Density", 1.0),
               2: (f"{EXP}/Group Success Rate", "Success (\%)", 100.0), 3: (f"{EXP}/Plastic Hits", "Hits", 1.0)}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "pdf.fonttype": 42})


def parse_run(run):
    keys = dict((k, int(v)) for k, v in re.findall(r"(task|run_id|agent_count|from)_(\d+)", run))
    m = re.search(r"task_\d+_(own_reward_weight_1|neighbour_observations_0|collision_penalty_0|spawn_spread_\d+)", run)
    keys["ablation"] = m.group(1) if m else ""
    return keys


def load(scalars_csv):
    d = pd.read_csv(scalars_csv)
    d = d[d.experiment.str.startswith(EXP)].copy()
    keys = d.run.map(parse_run)
    for k in ["task", "run_id", "agent_count", "from"]:
        d[k] = keys.map(lambda m: m.get(k, -1))
    d["ablation"] = keys.map(lambda m: m["ablation"])
    return d


def test_values(d, experiment, tag):
    """Per test run: mean over all test summaries."""
    t = d[(d.experiment == experiment) & (d.phase == "test") & (d.tag == tag)]
    return t.groupby(["task", "agent_count", "from", "ablation", "run_id"]).value.mean().reset_index()


def mean_std(values, by):
    g = values.groupby(by).value
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0), "n": g.count()})


def load_reference(path):
    ref = {}
    if not Path(path).exists():
        return ref
    for line in open(path):
        r = json.loads(line)
        ref[(r["task"], r["policy"], r["agent_count"])] = r
    return ref


# ---------------------------------------------------------------- figures

def train_test_figure(d, task, out_dir):
    sel = d[(d.experiment == EXP) & (d.task == task)]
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
    fig.suptitle(f"{EXP}: Task {task} ({TASKS[task]})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / f"{EXP}_results_pattern_None_task_{task}.pdf")
    plt.close(fig)
    return True


def heatmap(ax, cax, table, title, fmt, xlabel):
    data = table.values.astype(float)
    im = ax.imshow(data, cmap=HEATMAP_CMAP, aspect="auto")
    for (i, j), v in np.ndenumerate(data):
        if not np.isnan(v):
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=13)
    ax.tick_params(labelsize=11)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    cbar = plt.colorbar(im, cax=cax)
    cbar.ax.tick_params(labelsize=11)


def heatmap_figure(d, out_dir):
    ret = mean_std(test_values(d, EXP, RETURN), ["task"])["mean"].to_frame("Return")
    col = (100 * mean_std(test_values(d, EXP, CRASH), ["task"])["mean"]).to_frame("Crashed")
    # One row of cumulative_reward_multiple.pdf (1296 x 146 pt), axes where the other rows sit.
    W, H = 1296.0, 146.0
    fig = plt.figure(figsize=(W / 72, H / 72))
    bottom, height = 39.6 / H, 84.0 / H
    for (x0, x1, c0, c1), table, title, fmt in [
        ((42.1, 534.6, 565.6, 569.9), ret.T, f"{EXP}: Cumulative Reward", ".1f"),
        ((668.9, 1161.4, 1193.0, 1196.6), col.T, f"{EXP}: Vessels Crashed (%)", ".1f"),
    ]:
        ax = fig.add_axes([x0 / W, bottom, (x1 - x0) / W, height])
        cax = fig.add_axes([c0 / W, bottom, (c1 - c0) / W, height])
        heatmap(ax, cax, table, title, fmt, "Task")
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
    rb = sorted((k[2], r["return"]) for k, r in ref.items() if k[1] == "greedy" and k[0] == 0)
    if rb:
        ax.plot([n for n, _ in rb], [r for _, r in rb], color="#fe931e", ls="--", marker="o", ms=4, lw=1.2,
                label="Rule-based reference")
    ax.set_title("Ocean Plastic Collection")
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

def cell(s, key, fmt=".1f"):
    return f"{s.loc[key, 'mean']:{fmt}} $\\pm$ {s.loc[key, 'std']:{fmt}}" if key in s.index else "--"


def returns_table(d, ref, out_dir):
    s = mean_std(test_values(d, EXP, RETURN), ["task"])
    lines = [r"\begin{tabular}{l l r r}", r"\toprule", r"Task & Policy & Return & Task metric \\", r"\midrule"]
    for task in range(len(TASKS)):
        tag, label, scale = TASK_METRIC[task]
        m = mean_std(test_values(d, EXP, tag), ["task"])
        m["mean"] *= scale
        m["std"] *= scale
        rows = [("PPO", cell(s, task), f"{cell(m, task)} ({label})")]
        for policy, name in (("greedy", "rule-based"), ("random", "random"), ("noop", "no-op")):
            r = ref.get((task, policy, 3))
            metric = f"{r[tag.split('/')[-1]] * scale:.1f} ({label})" if r and tag.split("/")[-1] in r else "--"
            rows.append((name, f"{r['return']:.1f}" if r else "--", metric))
        for k, (name, ret, metric) in enumerate(rows):
            lead = f"{task + 1}. {TASKS[task]}" if k == 0 else ""
            lines.append(f"{lead} & {name} & {ret} & {metric} " + r"\\")
        lines.append(r"\midrule" if task < len(TASKS) - 1 else r"\bottomrule")
    lines.append(r"\end{tabular}")
    (out_dir / "opc_test_returns.tex").write_text("\n".join(lines) + "\n")
    return s


def reference_table(ref, out_dir):
    if not ref:
        return False
    counts = sorted({k[2] for k in ref})
    lines = [r"\begin{tabular}{l l " + " ".join("r" for _ in counts) + "}", r"  \toprule",
             "  Task & Policy & " + " & ".join(f"{c} vessel{'s' if c > 1 else ''}" for c in counts) + r" \\", r"  \midrule"]
    for task in range(len(TASKS)):
        for k, (key, label) in enumerate((("random", "random"), ("noop", "no-op"), ("greedy", "rule-based"))):
            cells = []
            for c in counts:
                r = ref.get((task, key, c))
                cells.append("--" if r is None or (task == 2 and c == 1) else f"{r['return']:.1f}")
            lines.append(f"  {task + 1}. {TASKS[task]} & {label} & " + " & ".join(cells) + r" \\" if k == 0
                         else f"   & {label} & " + " & ".join(cells) + r" \\")
        if task != len(TASKS) - 1:
            lines.append(r"  \midrule")
    lines += [r"  \bottomrule", r"\end{tabular}"]
    (out_dir / "opc_reference_returns.tex").write_text("\n".join(lines) + "\n")
    return True


def torchrl_rows():
    """TorchRL IPPO/MAPPO test returns per vessel on the main task, grid sensor off:
    mean +- sd over the seed runs, or None when the runs are missing."""
    rows = []
    for algo, name in (("ppo", "IPPO (TorchRL, no grid)"), ("mappo", "MAPPO (TorchRL, no grid)")):
        seeds = []
        for f in sorted(glob.glob(f"D:/dev/hivex/results_torchrl/{algo}/{EXP}_coordination_seed*/test/*/metrics.jsonl")):
            vals = [json.loads(l).get("test/agent_return") for l in open(f) if l.strip()]
            vals = [v for v in vals if v is not None]
            if vals:
                seeds.append(float(np.mean(vals)))
        if seeds:
            rows.append((name, float(np.mean(seeds)), float(np.std(seeds)), len(seeds)))
    return rows


def ablation_table(d, out_dir):
    # columns: return, pieces per vessel, and the two causes of a crash per vessel and episode
    cols = ((RETURN, ".1f"), (COLLECTED, ".1f"), (COLLISIONS, ".2f"), (BORDER, ".2f"))
    full = {tag: mean_std(test_values(d, EXP, tag), ["task"]) for tag, _ in cols}
    abl = {tag: mean_std(test_values(d, EXP + "_ablation", tag), ["ablation", "task"]) for tag, _ in cols}
    if abl[RETURN].empty:
        return False
    lines = [r"\begin{tabular}{l r r r r}", r"\toprule", r"Variant & Return & Collected & Collisions & Border exits \\", r"\midrule",
             "Full model & " + " & ".join(cell(full[t], 0, f) for t, f in cols) + r" \\"]
    for key, name in ABLATIONS:
        lines.append(f"{name} & " + " & ".join(cell(abl[t], (key, 0), f) for t, f in cols) + r" \\")
    tr = torchrl_rows()
    if tr:
        lines.append(r"\midrule")
        for name, m, sd, n in tr:
            lines.append(f"{name} & {m:.1f} $\\pm$ {sd:.1f} & -- & -- & -- " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "opc_ablation.tex").write_text("\n".join(lines) + "\n")
    return True


def heldout_table(d, ref_heldout, out_dir):
    """Main-grid policies (vessels spawned anywhere) tested without further training on a tight
    40 x 40 spawn; task metrics rather than returns, since Group Up's shaping depends on the spawn."""
    rows = [(0, RETURN, "Return", ".1f", 1.0), (0, COLLECTED, "Collected per vessel", ".1f", 1.0),
            (0, CRASH, r"Vessels crashed (\%)", ".1f", 100.0),
            (2, f"{EXP}/Group Success Rate", r"Success (\%)", ".1f", 100.0),
            (2, f"{EXP}/Episode Steps", "Steps to goal", ".0f", 1.0)]
    if mean_std(test_values(d, EXP + "_heldout", RETURN), ["task"]).empty:
        return False
    lines = [r"\begin{tabular}{l l r r r}", r"\toprule",
             r"Task & Metric & As trained & Tight spawn & Rule-based, tight \\", r"\midrule"]
    for k, (task, tag, label, fmt, scale) in enumerate(rows):
        full = mean_std(test_values(d, EXP, tag), ["task"])
        held = mean_std(test_values(d, EXP + "_heldout", tag), ["task"])
        for t in (full, held):
            t["mean"] *= scale
            t["std"] *= scale
        r = ref_heldout.get((task, "greedy", 3))
        key = tag.split("/")[-1]
        rb = "--"
        if r is not None:
            rb = format(r["return"] if tag == RETURN else r.get(key, float("nan")) * scale, fmt)
        lead = f"{task + 1}. {TASKS[task]}" if k in (0, 3) else ""
        lines.append(f"{lead} & {label} & {cell(full, task, fmt)} & {cell(held, task, fmt)} & {rb} " + r"\\")
        if k == 2:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "opc_heldout.tex").write_text("\n".join(lines) + "\n")
    return True


def main(scalars_csv, reference_jsonl, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load(scalars_csv)
    ref = load_reference(reference_jsonl)
    # rule-based references on the held-out tight spawn, next to the main reference file
    ref_heldout = load_reference(Path(reference_jsonl).with_name("reference_returns_heldout.jsonl"))

    done = [t for t in range(len(TASKS)) if train_test_figure(d, t, out_dir)]
    print(f"train/test figures: {len(done)} of {len(TASKS)} tasks")

    returns = returns_table(d, ref, out_dir)
    print("test runs per task:", returns["n"].to_dict())
    heatmap_figure(d, out_dir)
    print("reference table:", reference_table(ref, out_dir))
    print("ablation table:", ablation_table(d, out_dir))
    print("held-out table:", heldout_table(d, ref_heldout, out_dir))
    sc = scalability_figure(d, ref, out_dir)
    print("scalability:", "no runs yet" if sc is None else sc["mean"].round(1).to_dict())
    print(returns.round(1).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])

"""Summarise the published WRM baseline: test means per task/level, first and last train values."""
import glob, os, re, json, sys
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ROOT = "results/WildfireResourceManagement"
TAGS = ["Environment/Cumulative Reward", "Environment/Episode Length", "WildfireResourceManagement/Individual Performance",
        "WildfireResourceManagement/Collective Performance", "WildfireResourceManagement/Individual Resource Count",
        "Policy/Learning Rate"]
def load(run):
    f = glob.glob(os.path.join(run, "**", "events.out.tfevents.*"), recursive=True)
    if not f: return None
    acc = EventAccumulator(max(f, key=os.path.getsize), size_guidance={"scalars": 0}); acc.Reload()
    return {t: [(e.step, e.value) for e in acc.Scalars(t)] for t in TAGS if t in acc.Tags()["scalars"]}
rows = []
for split in ["train", "test"]:
    for run in sorted(glob.glob(f"{ROOT}/{split}/*")):
        m = re.search(r"difficulty_(\d+)_task_(\d+)_run_id_(\d+)", run)
        s = load(run)
        if s is None: continue
        r = {"split": split, "level": int(m[1]), "task": int(m[2]), "run": int(m[3])}
        for t, ev in s.items():
            v = [x[1] for x in ev]
            r[t.split("/")[-1]] = [round(v[0], 3), round(float(np.mean(v)), 3), round(v[-1], 3), len(v), ev[-1][0]]
        cfg = open(os.path.join(run, "configuration.yaml")).read() if os.path.exists(os.path.join(run, "configuration.yaml")) else ""
        r["init_path_null"] = "init_path: null" in cfg
        r["seed"] = re.findall(r"seed: (\d+)", cfg)[:1]
        rows.append(r)
json.dump(rows, open("tools/wrm/old_baseline.json", "w"))
for task in range(3):
    for split in ["train", "test"]:
        line = []
        for lvl in range(1, 11):
            v = [r["Cumulative Reward"][1 if split == "test" else 2] for r in rows if r["split"] == split and r["task"] == task and r["level"] == lvl and "Cumulative Reward" in r]
            line.append(f"{np.mean(v):.0f}" if v else "-")
        print(task, split, " ".join(line))

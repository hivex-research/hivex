"""Print selected scalars of ML-Agents runs (tfevents) at a few points of training.

    python read_scalars.py <run_dir> [<run_dir> ...]

Run with the ML-Agents conda python (tensorboard's EventAccumulator).
"""
import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ["Environment/Cumulative Reward", "Environment/Episode Length",
        "WildfireResourceManagement/Resources at Threat", "WildfireResourceManagement/Unallocated Resources",
        "WildfireResourceManagement/Transfers", "WildfireResourceManagement/Self Reward",
        "WildfireResourceManagement/Neighbour Reward", "WildfireResourceManagement/Collective Performance", "WildfireResourceManagement/Towers Seeing Fire"]

for run in sys.argv[1:]:
    files = glob.glob(os.path.join(run, "**", "events.out.tfevents.*"), recursive=True)
    if not files:
        print(run, "no events"); continue
    acc = EventAccumulator(max(files, key=os.path.getmtime), size_guidance={"scalars": 0})
    acc.Reload()
    print("==", os.path.basename(run.rstrip("/\\")))
    for tag in TAGS:
        if tag not in acc.Tags()["scalars"]:
            continue
        ev = acc.Scalars(tag)
        n = len(ev)
        picks = sorted(set([0, n // 4, n // 2, 3 * n // 4, n - 1]))
        last5 = sum(e.value for e in ev[-5:]) / min(5, n)
        print(f"  {tag.split('/')[-1]:22s} " + "  ".join(f"{ev[i].step // 1000}k:{ev[i].value:.2f}" for i in picks)
              + f"  | mean of last 5: {last5:.2f}")

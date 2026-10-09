"""Dump TensorBoard scalars of HIVEX ML-Agents runs to one CSV.

Needs tensorboard (use the ML-Agents environment). Output columns:
experiment, phase (train/test), run (folder name), tag, step, value.

    python tools/wfc/extract_scalars.py results tools/wfc/scalars.csv \
        WindFarmControl WindFarmControl_agent_count \
        WildfireResourceManagement:test DroneBasedReforestation:test \
        OceanPlasticCollection:test AerialWildfireSuppression:test

An experiment given as NAME:PHASE only reads that phase. Runs without event files
(e.g. still training) are skipped.
"""
import csv
import glob
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def runs(results_dir, experiment, phases):
    for phase in phases:
        for run_dir in sorted(glob.glob(os.path.join(results_dir, experiment, phase, "*"))):
            events = sorted(glob.glob(os.path.join(run_dir, "Agent", "events.out.tfevents.*")))
            if events:
                yield phase, os.path.basename(run_dir), events


def main(results_dir, out_csv, experiments):
    count = 0
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "phase", "run", "tag", "step", "value"])
        for spec in experiments:
            experiment, _, phase = spec.partition(":")
            phases = [phase] if phase else ["train", "test"]
            for phase, run, events in runs(results_dir, experiment, phases):
                for event_file in events:
                    acc = EventAccumulator(event_file, size_guidance={"scalars": 0})
                    acc.Reload()
                    for tag in acc.Tags()["scalars"]:
                        for s in acc.Scalars(tag):
                            writer.writerow([experiment, phase, run, tag, s.step, s.value])
                count += 1
    print(f"{count} runs -> {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

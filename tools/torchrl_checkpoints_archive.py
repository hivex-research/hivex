"""Zip the TorchRL checkpoints (policy.pt, policy_best.pt, done.json of every finished training
run) per algorithm and experiment for upload next to the ML-Agents checkpoints.

    python tools/torchrl_checkpoints_archive.py results_torchrl <out_dir>
"""
import json
import sys
import zipfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
manifest = {}
for algo_dir in sorted(root.iterdir()):
    if not algo_dir.is_dir() or algo_dir.name.startswith(("_", "sweep", "tables")):
        continue
    for exp_dir in sorted(algo_dir.iterdir()):
        train = exp_dir / "train"
        if not train.is_dir() or "_" in exp_dir.name.replace("_camera", ""):
            continue  # main sweep only: no _budget, _smoke, _coordination experiments
        runs = [r for r in sorted(train.iterdir()) if (r / "done.json").exists()]
        if not runs:
            continue
        name = f"torchrl_{exp_dir.name}_{algo_dir.name}_checkpoints.zip"
        path = out / name
        if path.exists():
            print("exists", name)
            continue
        n = 0
        with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
            for r in runs:
                for f in ("policy.pt", "policy_best.pt", "done.json"):
                    if (r / f).exists():
                        z.write(r / f, f"{r.name}/{f}")
                        n += 1
        manifest[name] = {"runs": len(runs), "files": n, "bytes": path.stat().st_size}
        print(f"{name}: {len(runs)} runs, {path.stat().st_size / 1e9:.2f} GB", flush=True)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("done")

"""Zip the ML-Agents checkpoints of the reworked environments per experiment for upload.

    python tools/mlagents_checkpoints_archive.py results <out_dir>

Every training run contributes Agent.onnx (the exported policy), Agent/checkpoint.pt (the
trainer state, resumable) and configuration.yaml. Experiments: the main grid, _agent_count and
_ablation of each environment (the held-out and reference experiments are test-only).
"""
import json
import sys
import zipfile
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
ENVS = ("WindFarmControl", "WildfireResourceManagement", "OceanPlasticCollection",
        "DroneBasedReforestation", "AerialWildfireSuppression")
manifest = {}
for exp_dir in sorted(root.iterdir()):
    name = exp_dir.name
    base = name.split("_")[0]
    if base not in ENVS or name not in (base, base + "_agent_count", base + "_ablation"):
        continue
    train = exp_dir / "train"
    runs = [r for r in sorted(train.iterdir()) if (r / "Agent.onnx").exists()] if train.is_dir() else []
    if not runs:
        continue
    path = out / f"ml_agents_{name}_checkpoints.zip"
    if path.exists():
        print("exists", path.name)
        continue
    n = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for r in runs:
            for f in ("Agent.onnx", "configuration.yaml", "Agent/checkpoint.pt"):
                if (r / f).exists():
                    z.write(r / f, f"{r.name}/{f}")
                    n += 1
    manifest[path.name] = {"runs": len(runs), "files": n, "bytes": path.stat().st_size}
    print(f"{path.name}: {len(runs)} runs, {path.stat().st_size / 1e9:.2f} GB", flush=True)
(out / "manifest_ml_agents.json").write_text(json.dumps(manifest, indent=2))
print("done")

"""Fetch the exact unmodified SAM source used by the paper; no weight download."""

import json
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
cfg = json.loads((root / "configs/checkpoints.json").read_text())["sam_source"]
target = root / "third_party/ReA-OVCD"
if not target.exists():
    target.parent.mkdir(exist_ok=True)
    subprocess.run(
        ["git", "clone", "--no-checkout", cfg["repository"], str(target)], check=True
    )
subprocess.run(
    ["git", "-C", str(target), "checkout", "--detach", cfg["revision"]], check=True
)
actual = subprocess.check_output(
    ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
).strip()
if actual != cfg["revision"]:
    raise RuntimeError("Source revision mismatch")
print("SAM source ready:", target)

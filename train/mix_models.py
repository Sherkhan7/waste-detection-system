"""Average the weights of model 2 (yolo26s) and model 4 (yolo26s_v4) half and half. No training."""
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WEIGHTS = HERE.parents[1] / "backend/weights"
OUT = WEIGHTS / "yolo26s_mix.pt"

a = YOLO(str(WEIGHTS / "yolo26s.pt"))
b = YOLO(str(HERE / "yolo26s_v4.pt"))
sa, sb = a.model.float().state_dict(), b.model.float().state_dict()
assert a.names == b.names and sa.keys() == sb.keys()
a.model.load_state_dict({k: (sa[k] + sb[k]) / 2 if sa[k].dtype.is_floating_point else sb[k] for k in sa})
a.save(str(OUT))
print(f"\n=== MODEL SAVED: {OUT} ===\n", flush=True)

if "--no-test" not in sys.argv:
    import train_run4
    old = (HERE / "results.csv").read_bytes()  # compare() writes results.csv, so keep the run 4 table
    try:
        train_run4.compare({"mix": OUT}, sys.argv[1] if len(sys.argv) > 1 else "mps")
        (HERE / "results_mix.csv").write_bytes((HERE / "results.csv").read_bytes())
    finally:
        (HERE / "results.csv").write_bytes(old)
    print("\n=== DONE ===")

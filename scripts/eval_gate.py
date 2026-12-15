"""Phase 14B: regression gate on the deterministic synthetic benchmark.

    python scripts/eval_gate.py --save-baseline      # on a version you trust: records data/eval/baseline_synthetic.json
    python scripts/eval_gate.py                      # later: re-runs and exits 1 if quality dropped more than --tolerance
It protects against accidental breakage (a chunking change, a retriever refactor). It does NOT say how good the system is on real contracts.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation import gate  # noqa: E402
from app.evaluation.pipeline import eval_settings, run_evaluation  # noqa: E402
from app.evaluation.synthetic import make_synthetic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--save-baseline", action="store_true")
ap.add_argument("--contracts", type=int, default=20)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--tolerance", type=float, default=0.03, help="allowed drop, absolute (0.03 = 3 percentage points)")
ap.add_argument("--baseline", default=str(ROOT / "data" / "eval" / "baseline_synthetic.json"))
a = ap.parse_args()

s = eval_settings()
setup = {"contracts": a.contracts, "seed": a.seed, "embedder": f"{s.embedding_provider}/{s.embedding_model if s.embedding_provider != 'local-hashing' else s.embedding_dim}",
         "chunking": f"{s.chunk_strategy}/{s.chunk_size}/{s.chunk_overlap}", "min_coverage": s.min_retrieval_coverage, "min_dense": s.min_dense_score}
contracts, items = make_synthetic(a.contracts, a.seed)
summary, _ = run_evaluation(contracts, items, dataset_name="gate", log=lambda m: None)
path = Path(a.baseline)
if a.save_baseline:
    gate.save(path, gate.make_baseline(summary, setup))
    print(f"Baseline saved to {path}\n{gate.key_metrics(summary)}")
    sys.exit(0)
res = gate.compare(summary, gate.load(path), setup, a.tolerance)
for n in res.notes:
    print("note:", n)
for p in res.problems:
    print("FAIL:", p)
print("GATE PASSED" if res.passed else "GATE FAILED")
sys.exit(0 if res.passed else 1)

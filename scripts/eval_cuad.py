"""Phase 14: evaluate retrieval (and optionally answers) on the real CUAD dataset.

1. Download CUAD v1 from https://www.atticusprojectai.org/cuad and unzip it. You need CUAD_v1.json (about 40 MB).
2. Run (PowerShell), from the project root:
       python scripts/eval_cuad.py --cuad-json C:\\data\\CUAD_v1\\CUAD_v1.json --contracts 25
       python scripts/eval_cuad.py --cuad-json C:\\data\\CUAD_v1\\CUAD_v1.json --contracts 25 --answers
       python scripts/eval_cuad.py --cuad-json ... --categories "Governing Law" "Cap On Liability" "Termination For Convenience"
   The same --seed always picks the same contracts, so two runs (before/after a change) are comparable.
Results: data/eval/cuad/report.md and results.json. Nothing is uploaded anywhere; your own .env chunking/embedding settings are used,
but never your database.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.dataset import DatasetError, dataset_stats, load_cuad, select_subset  # noqa: E402
from app.evaluation.pipeline import run_evaluation  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cuad-json", required=True, help="path to CUAD_v1.json (or a flat JSON/JSONL export with the same fields)")
ap.add_argument("--contracts", type=int, default=25, help="how many contracts to sample (default 25; the full set has 510)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--categories", nargs="*", default=None, help='only these categories, e.g. "Governing Law" "Insurance"')
ap.add_argument("--query-style", choices=["plain", "category", "cuad"], default="plain")
ap.add_argument("--top-k", type=int, nargs="+", default=[1, 3, 5, 10])
ap.add_argument("--answers", action="store_true", help="also run the full question-answering path (slower)")
ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "cuad"))
a = ap.parse_args()

try:
    contracts, items = load_cuad(a.cuad_json)
    contracts, items = select_subset(contracts, items, a.contracts, a.seed, a.categories)
except DatasetError as exc:
    sys.exit(f"Error: {exc}")
print(dataset_stats(contracts, items), file=sys.stderr)
summary, md = run_evaluation(contracts, items, dataset_name="CUAD v1 (Atticus Project, CC BY 4.0)", ks=tuple(sorted(a.top_k)), query_style=a.query_style,
                             with_answers=a.answers, out_dir=Path(a.out), extra_meta={"seed": a.seed, "source file": Path(a.cuad_json).name})
print(md)
print(f"\nSaved to {a.out}")

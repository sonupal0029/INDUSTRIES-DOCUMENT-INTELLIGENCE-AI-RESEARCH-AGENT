"""Phase 14: run the evaluation on the SYNTHETIC benchmark (not CUAD). Works anywhere, in seconds.

    python scripts/eval_synthetic.py                         # 20 generated contracts, writes data/eval/synthetic/report.md
    python scripts/eval_synthetic.py --contracts 40 --answers
It is a smoke test and regression alarm. It says nothing about how the system performs on real contracts: use scripts/eval_cuad.py for that.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.pipeline import run_evaluation  # noqa: E402
from app.evaluation.synthetic import make_synthetic  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--contracts", type=int, default=20)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--query-style", choices=["plain", "category", "cuad"], default="plain")
ap.add_argument("--answers", action="store_true", help="also run the full question-answering path")
ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "synthetic"))
a = ap.parse_args()

contracts, items = make_synthetic(a.contracts, a.seed)
summary, md = run_evaluation(contracts, items, dataset_name="SYNTHETIC benchmark (generated, not CUAD)", with_answers=a.answers, query_style=a.query_style,
                             banner="Synthetic data. These numbers do NOT describe performance on real contracts.", out_dir=Path(a.out),
                             extra_meta={"seed": a.seed})
print(md)
print(f"\nSaved to {a.out}")

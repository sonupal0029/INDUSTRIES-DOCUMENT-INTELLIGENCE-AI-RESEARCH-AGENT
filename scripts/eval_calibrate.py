"""Phase 14B: calibrate MIN_RETRIEVAL_COVERAGE from a saved results.json (from eval_cuad.py or eval_synthetic.py).

    python scripts/eval_calibrate.py data/eval/cuad/results.json --max-false-answer 0.05
Picks the threshold on half of the contracts and reports it on the other half. No re-run of retrieval is needed.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.calibrate import calibrate, sweep  # noqa: E402
from app.evaluation.runner import ItemResult  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("results_json")
ap.add_argument("--max-false-answer", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

data = json.loads(Path(a.results_json).read_text(encoding="utf-8"))
rs = [ItemResult(**{**i, "covered": {int(k): v for k, v in i["covered"].items()}}) for i in data["items"]]
print(f"Dataset: {data['meta'].get('dataset')}  ({len(rs)} questions)\n")
print("threshold | answers when clause present | answers when clause ABSENT (false)")
for p in sweep(rs, [round(0.1 * i, 1) for i in range(2, 10)]):
    print(f"   {p.threshold:.1f}    |        {p.answer_rate:6.1%}              |        {p.false_answer_rate:6.1%}")
c = calibrate(rs, a.max_false_answer, seed=a.seed)
if not c["chosen"]:
    print(f"\nNo threshold keeps false answers within {a.max_false_answer:.0%} on the tuning half.")
else:
    ch = c["chosen"]
    print(f"\nChosen on tuning half (false-answer budget {a.max_false_answer:.0%}): MIN_RETRIEVAL_COVERAGE={ch['threshold']}")
    print(f"  tuning half : answers {ch['tune']['answer_rate']:.1%}, false {ch['tune']['false_answer_rate']:.1%}")
    print(f"  HOLDOUT half: answers {ch['holdout']['answer_rate']:.1%}, false {ch['holdout']['false_answer_rate']:.1%}   <- trust this one")
print("\nCaveat: a threshold calibrated on one embedder/dataset is not valid for another. Re-run after changing either.")

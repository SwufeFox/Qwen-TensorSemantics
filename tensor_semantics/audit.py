"""Write program-ceiling predictions with the same scorer used for models."""
import argparse
import json
import time
from pathlib import Path

from .dataset import compact, load_rows
from .scoring import report, score
from .tasks import oracle


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data)
    predictions = []
    begin = time.monotonic()
    with (root / "oracle.predictions.jsonl").open("w") as f:
        for row in rows:
            start = time.monotonic()
            text = compact(oracle(row["input"], row["query"]))
            pred = {k: row[k] for k in ("id", "group", "family", "region", "condition")}
            pred.update(decoded=text, score=score(row, text), seconds=time.monotonic() - start)
            f.write(compact(pred) + "\n")
            predictions.append(pred)
    summary = report(predictions)
    summary.update(seconds=time.monotonic() - begin, groups=len({r["group"] for r in rows}),
                   all_match=all(r["score"]["joint"] for r in predictions))
    (root / "oracle.metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["all_match"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

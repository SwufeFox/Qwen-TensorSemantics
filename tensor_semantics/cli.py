import argparse
import json

from .dataset import generate, load_rows
from .scoring import compare, report, score


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    data = sub.add_parser("generate")
    data.add_argument("--out", required=True)
    data.add_argument("--profile", choices=["core", "extension"], default="core")
    train = sub.add_parser("train")
    for name in ("config", "data", "out"):
        train.add_argument("--" + name, required=True)
    train.add_argument("--variant", choices=["A", "B"], required=True)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    train.add_argument("--source")
    train.add_argument("--language-init")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--eval-split", choices=["none", "dev", "test"])
    train.add_argument("--steps", type=int)
    train.add_argument("--eval-group-limit", type=int)
    infer = sub.add_parser("infer")
    for name in ("checkpoint", "input", "out"):
        infer.add_argument("--" + name, required=True)
    infer.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    infer.add_argument("--source")
    infer.add_argument("--batch", type=int, default=16)
    infer.add_argument("--max-new-tokens", type=int, default=80)
    scoring = sub.add_parser("score")
    scoring.add_argument("--data", required=True)
    scoring.add_argument("--predictions", required=True)
    scoring.add_argument("--allow-partial", action="store_true")
    scoring.add_argument("--trend-trace", action="store_true")
    diff = sub.add_parser("compare")
    diff.add_argument("a")
    diff.add_argument("b")
    args = p.parse_args()
    if args.cmd == "generate":
        result = generate(args.out, args.profile)
    elif args.cmd == "compare":
        result = compare(load_rows(args.a), load_rows(args.b))
    elif args.cmd == "infer":
        from .infer import infer as decode
        result = decode(args.checkpoint, args.input, args.out, args.device, args.source,
                        args.batch, args.max_new_tokens)
    elif args.cmd == "score":
        from .trend_trace import score_trace
        scorer = score_trace if args.trend_trace else score
        rows = {r["id"]: r for r in load_rows(args.data)}
        preds = load_rows(args.predictions)
        ids = {p["id"] for p in preds}
        if len(ids) != len(preds) or not ids <= rows.keys() or (not args.allow_partial and ids != rows.keys()):
            p.error("prediction IDs must be unique and match the data; use --allow-partial for a known subset")
        rescored = []
        for pred in preds:
            r = rows[pred["id"]]
            rescored.append(dict(r, score=scorer(r, pred["decoded"])))
        result = dict(report(rescored), evaluated_rows=len(rescored), data_rows=len(rows))
    else:
        from .train import run
        with open(args.config) as f:
            cfg = json.load(f)
        if args.steps is not None:
            cfg["steps"] = args.steps
        if args.eval_group_limit is not None:
            cfg["eval_group_limit"] = args.eval_group_limit
        result = run(args.variant, cfg, args.data, args.out, args.device,
                     args.source, args.resume, args.eval_split, language_init=args.language_init)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

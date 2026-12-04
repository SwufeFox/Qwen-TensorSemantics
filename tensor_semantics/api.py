"""Optional metered chat-completions tool adapter."""
import argparse
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

from .dataset import compact, load_rows
from .render import serialize
from .scoring import report, score
from .tools import tool, tool_schemas


def ask(row, cfg, remaining, remaining_requests):
    messages = [{"role": "user", "content": serialize(row)}]
    schemas = tool_schemas() if cfg.get("tools_enabled", True) else None
    counts, cost, calls, network_calls = {"prompt_tokens": 0, "completion_tokens": 0}, 0., [], 0
    text, status = "", "turn_limit"
    began = time.monotonic()
    for _ in range(cfg["max_turns"]):
        if network_calls >= remaining_requests:
            status = "request_limit"
            break
        payload = {"model": cfg["model"], "messages": messages,
                   "temperature": 0, "max_tokens": cfg["max_tokens"]}
        if schemas is not None:
            payload["tools"] = schemas
        data = compact(payload).encode()
        # Caller supplies a billable input ceiling for the chosen provider. Use a
        # conservative byte guard in addition to the explicitly provisioned ceiling.
        if len(data) > cfg["input_token_ceiling"]:
            status = "input_ceiling"
            break
        if cost + (cfg["input_token_ceiling"] * cfg["input_per_million"] +
                   cfg["max_tokens"] * cfg["output_per_million"]) / 1e6 > remaining:
            status = "budget"
            break
        request = Request(cfg["endpoint"], data=data, method="POST",
                          headers={"Authorization": "Bearer " + os.environ["TSL_API_KEY"],
                                   "Content-Type": "application/json"})
        network_calls += 1
        try:
            with urlopen(request, timeout=cfg["timeout_seconds"]) as response:
                result = json.load(response)
            usage = result["usage"]
            message = result["choices"][0]["message"]
            for key in counts:
                counts[key] += usage[key]
            cost += (usage["prompt_tokens"] * cfg["input_per_million"] +
                     usage["completion_tokens"] * cfg["output_per_million"]) / 1e6
            if usage["prompt_tokens"] > cfg["input_token_ceiling"] or usage["completion_tokens"] > cfg["max_tokens"]:
                status = "provider_ceiling_exceeded"
                break
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            # Charge may be unknown. Stop the entire run instead of retrying.
            status = "unmetered_error:" + type(exc).__name__
            break
        requested = message.get("tool_calls") or []
        if not requested:
            text = message.get("content") or ""
            status = "completed"
            break
        if schemas is None:
            status = "unexpected_tool_call"
            break
        if len(calls) + len(requested) > cfg["max_tool_calls"]:
            status = "tool_limit"
            break
        messages.append(message)
        for call in requested:
            name = call["function"]["name"]
            supplied = call["function"]["arguments"]
            try:
                result = tool(row["input"], name, json.loads(supplied))
                valid = True
            except (ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError):
                result = {"error": "invalid tool arguments"}
                valid = False
            calls.append({"tool": name, "arguments": supplied, "result": result, "valid": valid})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": compact(result)})
    return {"decoded": text, "api_status": status, "tool_calls": calls,
            "requests": network_calls, "usage": counts, "cost_usd": cost,
            "seconds": time.monotonic() - began}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-tools", action="store_true", help="omit tools from provider requests")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    cfg["tools_enabled"] = not args.no_tools
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (not os.getenv("TSL_API_KEY") or not cfg.get("endpoint") or not cfg.get("model")
            or cfg.get("budget_usd", 0) <= 0 or cfg.get("max_requests", 0) <= 0):
        summary = {"status": "not_run", "tools_enabled": cfg["tools_enabled"], "requests": 0,
                   "reason": "requires explicit monetary and request budgets, model, endpoint, and TSL_API_KEY"}
        (out / "api.json").write_text(json.dumps(summary, indent=2) + "\n")
        return
    if not cfg["endpoint"].startswith("https://") or min(cfg["input_per_million"], cfg["output_per_million"]) < 0:
        raise ValueError("HTTPS and nonnegative prices required")
    total, requests, preds = 0., 0, []
    rows = load_rows(args.test)
    with (out / "api.predictions.jsonl").open("x") as f:
        for row in rows:
            p = ask(row, cfg, cfg["budget_usd"] - total, cfg["max_requests"] - requests)
            if p["api_status"] in {"budget", "request_limit"} and not p["requests"]:
                break
            p.update({k: row[k] for k in ("id", "group", "family", "region", "condition")})
            p.update(score=score(row, p["decoded"]), target=row["target"])
            f.write(compact(p) + "\n")
            f.flush()
            preds.append(p)
            total += p["cost_usd"]
            requests += p["requests"]
            if p["api_status"].startswith(("unmetered_error", "provider_ceiling_exceeded", "budget",
                                            "request_limit", "unexpected_tool_call")):
                break
    calls = [c for p in preds for c in p["tool_calls"]]
    summary = {"status": "complete" if len(preds) == len(rows) else "partial",
               "tools_enabled": cfg["tools_enabled"],
               "priced_usage_usd": total, "evaluated_rows": len(preds), "test_rows": len(rows),
               "requests": sum(p["requests"] for p in preds), "tool_calls": len(calls),
               "valid_tool_calls": sum(c["valid"] for c in calls), **report(preds)}
    (out / "api.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

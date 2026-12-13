"""Validate and evaluate the statistical-comparability benchmark."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shutil
from subprocess import SubprocessError
import sys
from time import perf_counter
import uuid

from . import budget
from .compare import compare_runs
from .dataset import case_keys, evidence_aliases, load_cases, prompt_for_batch
from .metrics import score, score_program, summarize
from .models import run_subscription
from .transport import parse_answer, run_local


DATA_ROOT = Path(__file__).resolve().parent / "data"


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("A positive integer is required.")
    return parsed


def _paths(command):
    command.add_argument("--data", nargs="+", type=Path)
    command.add_argument("--distractors", nargs="+", type=Path, default=[])


def _write(path, content):
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    pending.replace(path)


def _reference(case, view):
    gold = case["gold"]
    if view == "question-only":
        return {"verdict": gold["verdict"]}
    result = {
        "verdict": gold["verdict"],
        "evidence_ids": list(dict.fromkeys(group[0] for group in gold["required_evidence_groups"])),
        "repair": gold["repair"],
    }
    if case.get("numeric_target") is not None:
        numeric = gold.get("numeric_result")
        number = Decimal(numeric["value"]) if numeric is not None else None
        if number is None:
            result["result"] = None
        elif number == number.to_integral_value():
            result["result"] = int(number)
        else:
            result["result"] = float(number)
    return result


def _map_evidence(answer, aliases):
    if not isinstance(answer, dict) or not isinstance(answer.get("evidence_ids"), list):
        return answer
    return {
        **answer,
        "evidence_ids": [
            aliases.get(item) if isinstance(item, str) else item
            for item in answer["evidence_ids"]
        ],
    }


def _run_batch(args, run_id, index, cases, retry_id=None):
    call_id = f"{run_id}-{index:03d}"
    if retry_id is not None:
        call_id += f"-retry-{retry_id}"
    started = perf_counter()
    record = {
        "call_id": call_id,
        "cases": [case["id"] for case in cases],
        "backend": args.backend,
    }
    numeric_mode = getattr(args, "numeric_mode", "direct")
    opaque_case_ids = getattr(args, "opaque_case_ids", False)
    verdict_only = getattr(args, "verdict_only", False)
    score_view = "question-only" if verdict_only else args.view
    prompt = prompt_for_batch(
        cases, args.view, numeric_mode, opaque_case_ids, verdict_only=verdict_only,
        audit_checklist=getattr(args, "audit_checklist", False),
    )
    record["prompt"] = prompt
    results = {}
    reserved = False
    execution_error = None
    parse_error = None
    model_violation = None
    try:
        if args.backend in {"reference", "cite-all"}:
            for case in cases:
                answer = _reference(case, score_view)
                if args.backend == "cite-all":
                    answer["evidence_ids"] = [item["id"] for item in case["evidence"]]
                results[case["id"]] = answer
        elif args.backend == "always-valid":
            results = {
                case["id"]: {
                    **_reference(case, score_view), "verdict": "valid",
                }
                for case in cases
            }
            if score_view == "full":
                for answer in results.values():
                    answer.update({"repair": "none", "evidence_ids": []})
                    if "result" in answer:
                        answer["result"] = None
        else:
            if args.backend == "codex":
                budget.reserve(args.ledger, call_id, args.model, args.pro_cap)
                reserved = True
                response, metadata = run_subscription(
                    prompt, args.model, args.timeout, args.effort,
                )
            else:
                response, metadata = run_local(
                    prompt, args.model, args.base_url, args.max_tokens, args.timeout,
                )
            record["response"] = response
            record["model_metadata"] = metadata
            if metadata.get("tool_types"):
                model_violation = "The model invoked tools in a closed-evidence run."
                record["model_violation"] = model_violation
            else:
                try:
                    parsed = parse_answer(response)
                    if len(cases) == 1:
                        results = {cases[0]["id"]: parsed}
                    elif isinstance(parsed, dict):
                        keys = case_keys(cases, opaque_case_ids)
                        expected = set(keys)
                        found = set(parsed)
                        if found != expected:
                            record["batch_envelope_error"] = {
                                "missing_case_ids": sorted(keys[key] for key in expected - found),
                                "unexpected_case_ids": sorted(found - expected),
                            }
                        results = {keys[key]: parsed[key] for key in expected & found}
                    else:
                        raise ValueError("Batch response must be keyed by case ID.")
                except ValueError as exc:
                    parse_error = str(exc)
    except (OSError, RuntimeError, ValueError, LookupError, SubprocessError) as exc:
        execution_error = f"{type(exc).__name__}: {exc}"
        record["execution_error"] = execution_error
    finally:
        if reserved:
            usage = record.get("model_metadata", {}).get("usage") or {}
            budget.finish(args.ledger, call_id, execution_error is None, usage)
    record["elapsed_seconds"] = round(perf_counter() - started, 3)
    if parse_error:
        record["parse_error"] = parse_error
    rows = []
    for case in cases:
        case_id = case["id"]
        raw_answer = results.get(case_id)
        answer = raw_answer
        if args.backend in {"local", "codex"} and args.view == "full":
            aliases = {alias: item["id"] for alias, item in evidence_aliases(case).items()}
            record.setdefault("evidence_aliases", {})[case_id] = aliases
            answer = _map_evidence(raw_answer, aliases)
        row = {
            "id": case_id, "family": case["family"], "call_id": call_id,
            "answer": answer,
            "score": score_program(case, answer) if numeric_mode == "program" else score(case, answer, score_view),
        }
        if execution_error:
            row["execution_error"] = execution_error
        if parse_error:
            row["parse_error"] = parse_error
        elif "batch_envelope_error" in record and case_id not in results:
            row["parse_error"] = "The batch response omitted this case."
        if model_violation:
            row["model_violation"] = model_violation
        rows.append(row)
    _write(args.output / f"call-{index:03d}.json", {**record, "rows": rows})
    return rows


def _run(args, cases, paths):
    if args.backend in {"local", "codex"} and not args.model:
        raise ValueError("Inference requires a model identifier.")
    if args.backend == "codex" and not args.model.startswith("gpt-"):
        raise ValueError("This subscription adapter is configured for the GPT model series.")
    if args.backend == "cite-all" and args.view != "full":
        raise ValueError("Cite-all requires full source evidence.")
    if args.verdict_only and (args.numeric_mode == "program" or args.backend == "cite-all"):
        raise ValueError("Verdict-only evaluation does not request programs or citations.")
    if args.audit_checklist and (args.verdict_only or args.view != "full"):
        raise ValueError("The statistical audit checklist requires full-evidence joint answers.")
    if args.numeric_mode == "program" and (args.view != "full" or args.backend not in {"local", "codex"}):
        raise ValueError("Program mode requires a model backend and full evidence.")
    if args.numeric_mode == "program" and any("measurements" not in case for case in cases):
        raise ValueError("Program mode requires measurement catalogs, including an empty list when applicable.")
    if args.ids is not None:
        selected = set(args.ids)
        missing = selected - {case["id"] for case in cases}
        if missing:
            raise ValueError(f"Unknown case IDs: {', '.join(sorted(missing))}.")
        cases = [case for case in cases if case["id"] in selected]
    if args.seed is not None:
        random.Random(args.seed).shuffle(cases)
    if args.limit is not None:
        cases = cases[:args.limit]
    chunks = [cases[index:index + args.batch_size] for index in range(0, len(cases), args.batch_size)]
    if len(chunks) > args.max_calls:
        raise ValueError(f"Plan needs {len(chunks)} calls with a limit of {args.max_calls}.")
    protocol = "measurements-v4" if any("measurements" in case for case in cases) else "shared-instructions-v2"
    if args.opaque_case_ids:
        protocol += "-opaque-ids"
    if args.verdict_only:
        protocol += "-matched-verdict-v3"
    if args.audit_checklist:
        protocol += "-audit-checklist"
    config = {
            "run_id": uuid.uuid4().hex,
            "prompt_protocol": protocol,
            "numeric_mode": args.numeric_mode,
            "backend": args.backend, "model": args.model, "view": args.view,
            "effort": args.effort, "batch_size": args.batch_size, "workers": args.workers,
            "case_ids": [case["id"] for case in cases], "seed": args.seed,
            "source_hashes": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
            },
            "expected_batches": len(chunks),
            "local_output_token_cap": args.max_tokens if args.backend == "local" else None,
            "timeout_seconds": args.timeout,
    }
    args.output.mkdir(parents=True, exist_ok=args.resume)
    with (args.output / ".run-lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("An evaluator is already writing that run directory.") from exc
        path = args.output / "config.json"
        if args.resume:
            previous = json.loads(path.read_text(encoding="utf-8"))
            if {k: v for k, v in config.items() if k != "run_id"} != {
                k: v for k, v in previous.items() if k != "run_id"
            }:
                raise ValueError("A resumed run must use its original choices, inputs and case order.")
            config = previous
        else:
            _write(path, config)
        return _execute(args, config["run_id"], chunks, len(cases))


def _execute(args, run_id, chunks, planned_cases):
    pending = []
    rows = []
    history = args.output / "transport-history"
    for index, chunk in enumerate(chunks, start=1):
        path = args.output / f"call-{index:03d}.json"
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            expected_ids = [case["id"] for case in chunk]
            if previous["cases"] != expected_ids:
                raise ValueError(f"Saved batch {index} differs from the frozen case grouping.")
            if "execution_error" not in previous:
                rows.extend(previous["rows"])
                continue
            history.mkdir(exist_ok=True)
            shutil.copyfile(path, history / f"{previous['call_id']}.json")
        # A fresh retry identifier also avoids reusing a slot from a process that was interrupted.
        attempt = uuid.uuid4().hex[:12] if args.resume else None
        pending.append((index, chunk, attempt))
    if args.backend == "codex":
        remaining = args.pro_cap - budget.summary(args.ledger)["subscription_calls_reserved"]
        if len(pending) > remaining:
            raise ValueError(f"Plan needs {len(pending)} calls; {remaining} subscription slots remain.")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for offset in range(0, len(pending), args.workers):
            wave = pending[offset:offset + args.workers]
            jobs = [
                pool.submit(_run_batch, args, run_id, index, chunk, attempt)
                for index, chunk, attempt in wave
            ]
            current = [row for job in jobs for row in job.result()]
            rows.extend(current)
            if all("execution_error" in row for row in current):
                break
    score_view = "question-only" if args.verdict_only else args.view
    result = summarize(rows, planned_cases, score_view)
    result["view"] = args.view
    if args.verdict_only:
        result["evaluation_target"] = "verdict only"
    result["batch_envelope_errors"] = sum(
        "batch_envelope_error" in json.loads(path.read_text(encoding="utf-8"))
        for path in args.output.glob("call-*.json")
    )
    result["retained_transport_failure_attempts"] = len(list(history.glob("*.json")))
    _write(args.output / "summary.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    _paths(validate)
    compare = commands.add_parser("compare")
    compare.add_argument("left", type=Path)
    compare.add_argument("right", type=Path)
    budget_command = commands.add_parser("budget")
    budget_command.add_argument("--ledger", type=Path, default=budget.DEFAULT_LEDGER)

    run = commands.add_parser("run")
    _paths(run)
    run.add_argument("--backend", required=True, choices=(
        "reference", "always-valid", "cite-all", "local", "codex",
    ))
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--resume", action="store_true", help="Retry missing or infrastructure-failed batches without rerunning scored cases.")
    run.add_argument("--model")
    run.add_argument("--view", choices=("full", "question-only"), default="full")
    run.add_argument("--numeric-mode", choices=("direct", "program"), default="direct")
    run.add_argument("--opaque-case-ids", action="store_true", help="Use positional batch keys in prompts and retain source case IDs in results.")
    run.add_argument("--verdict-only", action="store_true", help="Use identical verdict instructions and scoring in both evidence views.")
    run.add_argument("--audit-checklist", action="store_true", help="Add a statistical comparability checklist to the full-evidence instructions.")
    run.add_argument("--seed", type=int)
    run.add_argument("--ids", nargs="+")
    run.add_argument("--limit", type=positive_int)
    run.add_argument("--batch-size", type=positive_int, default=1)
    run.add_argument("--max-calls", type=positive_int, default=4)
    run.add_argument("--workers", type=positive_int, default=1)
    run.add_argument("--pro-cap", type=positive_int, default=budget.DEFAULT_PRO_CAP)
    run.add_argument("--ledger", type=Path, default=budget.DEFAULT_LEDGER)
    run.add_argument("--effort", choices=("low", "medium"), default="low")
    run.add_argument("--timeout", type=positive_int, default=240)
    run.add_argument("--max-tokens", type=positive_int, default=384)
    run.add_argument("--base-url", default="http://127.0.0.1:18731/v1")

    args = parser.parse_args(argv)
    try:
        if args.command == "budget":
            result = budget.summary(args.ledger)
        elif args.command == "compare":
            result = compare_runs(args.left, args.right)
        else:
            paths = args.data or sorted((DATA_ROOT / "anchored").glob("pilot_*.jsonl"))
            cases = load_cases(paths, args.distractors)
            if args.command == "validate":
                result = {
                    "cases": len(cases),
                    "families": dict(sorted(Counter(case["family"] for case in cases).items())),
                    "verdicts": dict(Counter(case["gold"]["verdict"] for case in cases)),
                    "sources": sorted({evidence["url"] for case in cases for evidence in case["evidence"]}),
                }
            else:
                result = _run(args, cases, paths + args.distractors)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result.get("execution_errors") else 0


if __name__ == "__main__":
    sys.exit(main())

"""Run sealed Chat Completions rounds with the authorized two-model gateway."""

import argparse
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from http.client import IncompleteRead
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_bench.transport import parse_answer

URL = "https://token.ai-galaxy.com/v1/chat/completions"
RATES = {"qwen3.8-flash": (0.48, 1.62), "deepseek-v4.1-flash-1017": (0.76, 3.04)}
RESERVED_COMPLETION_TOKENS = {"qwen3.8-flash": 131072, "deepseek-v4.1-flash-1017": 65536}
MAX_TOKENS = 4096
BUDGET_LOG = Path(".runtime/ai-galaxy-run-budget.jsonl")
BUDGET_LIMIT = 110.0
MAX_BODY_BYTES = 16 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def read_key():
    result = subprocess.run(
        ["/usr/bin/security", "find-generic-password", "-a", "ethan", "-s", "ai-galaxy-scb-api", "-w"],
        capture_output=True, text=True, check=False,
    )
    candidate = result.stdout.strip()
    if result.returncode or not candidate or any(char.isspace() for char in candidate):
        raise ValueError("The authorized gateway credential is unavailable.")
    return candidate


def collect_body(response, chunks, streamed, limit=MAX_BODY_BYTES):
    if streamed:
        while len(chunks) <= limit:
            line = response.readline(limit + 1 - len(chunks))
            if not line:
                return
            chunks.extend(line)
            if line.strip() == b"data: [DONE]":
                return
    else:
        while len(chunks) <= limit:
            chunk = response.read1(min(64 * 1024, limit + 1 - len(chunks)))
            if not chunk:
                return
            chunks.extend(chunk)


def decode_stream(body):
    model = request_id = reason = None
    usage, content = {}, []
    tool_calls = False
    complete = False
    for line in body.splitlines():
        if not line.startswith(b"data:"):
            continue
        data = line.removeprefix(b"data:").strip()
        if data == b"[DONE]":
            complete = True
            break
        event = json.loads(data)
        model = event.get("model") or model
        request_id = event.get("id") or request_id
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            if choice.get("index", 0) != 0:
                raise ValueError("Stream returned more than one answer.")
            reason = choice.get("finish_reason") or reason
            delta = choice.get("delta", {})
            tool_calls |= bool(delta.get("tool_calls"))
            if isinstance(delta.get("content"), str):
                content.append(delta["content"])
    if not content or not (complete or reason):
        raise ValueError("Incomplete gateway answer stream.")
    return {"id": request_id, "model": model, "usage": usage,
            "choices": [{"finish_reason": reason, "message": {"content": "".join(content), "tool_calls": tool_calls}}]}


def reserve_request(model, request_path, prompt, max_tokens):
    # A 16,384-cap Qwen request has reported more than 65,536 completion tokens.
    input_rate, output_rate = RATES[model]
    completion_allowance = max(RESERVED_COMPLETION_TOKENS[model], 4 * max_tokens)
    allowance = (input_rate * (len(prompt) + 4096) + output_rate * completion_allowance) / 1_000_000
    BUDGET_LOG.parent.mkdir(parents=True, exist_ok=True)
    with BUDGET_LOG.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        reserved = 0.25 + sum(json.loads(line)["reserved_cny"] for line in stream if line.strip())
        if reserved + allowance > BUDGET_LIMIT:
            raise ValueError("The conservative shared gateway allowance is exhausted.")
        stream.write(json.dumps({"model": model, "request": str(request_path.resolve()), "created_utc": now(),
                                 "reserved_cny": allowance}) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return allowance


def submit(spec, output, model, batch_ids, stream=False, max_tokens=MAX_TOKENS, reasoning_effort=None):
    source = spec / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    index = {batch["batch_id"]: batch for batch in manifest["batches"]}
    if not batch_ids or len(set(batch_ids)) != len(batch_ids) or set(batch_ids) - index.keys():
        raise ValueError("Choose distinct batches listed in the freeze.")
    if not 1 <= max_tokens <= 16384:
        raise ValueError("Set an output cap between 1 and 16384 tokens.")
    if reasoning_effort is not None and not model.startswith("deepseek-"):
        raise ValueError("Only the DeepSeek Chat Completions request accepts the selected reasoning profile.")
    key = read_key()
    output.mkdir(parents=True, exist_ok=True)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    finished = []
    consecutive_transport_errors = 0
    for batch_id in batch_ids:
        batch = index[batch_id]
        prompt = (spec / batch["prompt_path"]).read_bytes()
        if sha256(prompt).hexdigest() != batch["prompt_sha256"]:
            raise ValueError(f"Batch {batch_id} does not match the freeze.")
        directory = output / batch_id
        if directory.exists():
            raise ValueError(f"Batch {batch_id} already exists. Retrieve its evidence before scheduling a retry.")
        payload = {"model": model, "max_tokens": max_tokens,
                   "messages": [{"role": "user", "content": prompt.decode("utf-8")}]}
        if stream:
            payload.update(stream=True, stream_options={"include_usage": True})
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        directory.mkdir()
        reserved = reserve_request(model, directory / "request.json", prompt, max_tokens)
        (directory / "request.json").write_bytes(encoded)
        record = {"spec_version": manifest["spec_version"], "spec_sha256": sha256(source.read_bytes()).hexdigest(),
                  "view": manifest["view"], "numeric_mode": manifest["numeric_mode"], "batch_id": batch_id,
                  "prompt_sha256": batch["prompt_sha256"], "api_endpoint": URL, "request_model": model,
                  "proxy_route": "direct",
                  "requested_tool_configuration": [], "requested_reasoning": reasoning_effort or "gateway_default",
                  "conservative_budget_reservation_cny": reserved,
                  "request_max_tokens": max_tokens, "stream": stream, "started_utc": now(), "transport_error": None,
                  "parse_error": None}
        started = time.monotonic()
        request = Request(URL, data=encoded, method="POST",
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        chunks = bytearray()
        streamed = False
        try:
            try:
                with opener.open(request, timeout=240) as response:
                    record["http_status"] = response.status
                    record["request_id_header"] = response.headers.get("x-request-id")
                    streamed = stream and response.headers.get("Content-Type", "").partition(";")[0] == "text/event-stream"
                    collect_body(response, chunks, streamed)
            except HTTPError as error:
                record["http_status"] = error.code
                record["request_id_header"] = error.headers.get("x-request-id")
                record["transport_error"] = f"HTTP {error.code}"
                with error:
                    collect_body(error, chunks, False, limit=1024 * 1024)
        except IncompleteRead as error:
            chunks.extend(error.partial)
            record["transport_error"] = type(error).__name__
        except (URLError, TimeoutError, OSError) as error:
            record["transport_error"] = type(error).__name__
        body = bytes(chunks)
        contains_key = key.encode() in body
        if contains_key:
            record["provider_body_capture"] = "withheld"
        elif body:
            record["provider_body_capture"] = "archived"
            name = "provider-response.sse" if streamed else "provider-response.json"
            (directory / name).write_bytes(body)
        else:
            record["provider_body_capture"] = "empty"
        if not record["transport_error"]:
            try:
                if len(body) > MAX_BODY_BYTES or contains_key:
                    raise ValueError("Gateway response failed size or redaction validation.")
                reply = decode_stream(body) if streamed else json.loads(body)
                if streamed:
                    save(directory / "decoded-response.json", reply)
                choice, = reply["choices"]
                content = choice["message"]["content"]
                if not isinstance(content, str):
                    raise ValueError("Gateway did not return text content.")
                (directory / "response.txt").write_text(content, encoding="utf-8")
                usage = reply.get("usage") or {}
                record.update({"returned_model": reply.get("model"), "provider_id": reply.get("id"),
                               "usage": usage, "finish_reason": choice.get("finish_reason"),
                               "observed_tool_calls": bool(choice["message"].get("tool_calls"))})
                rates = RATES[model]
                if all(type(usage.get(field)) is int for field in ("prompt_tokens", "completion_tokens")):
                    record["cost_upper_estimate_cny"] = (
                        rates[0] * usage["prompt_tokens"] + rates[1] * usage["completion_tokens"]) / 1_000_000
                parsed = parse_answer(content)
                expected = set(batch["visible_case_ids"])
                if not isinstance(parsed, dict) or set(parsed) != expected:
                    raise ValueError("Response did not contain the exact frozen case IDs.")
                record["parsed_cases"] = len(expected)
            except (KeyError, ValueError, TypeError) as error:
                record["parse_error"] = type(error).__name__
        record.update({"finished_utc": now(), "elapsed_seconds": round(time.monotonic() - started, 3)})
        save(directory / "status.json", record)
        finished.append(record)
        consecutive_transport_errors = consecutive_transport_errors + 1 if record["transport_error"] else 0
        if record.get("http_status") in (401, 402, 403, 429) or consecutive_transport_errors >= 3:
            break
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=RATES, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--batches", nargs="+")
    selection.add_argument("--all-unattempted", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--reasoning-effort", choices=("none", "low"))
    args = parser.parse_args()
    try:
        jobs = []
        for spec in args.spec:
            out = args.output / spec.name if len(args.spec) > 1 else args.output
            if args.all_unattempted:
                manifest = json.loads((spec / "manifest.json").read_text(encoding="utf-8"))
                batch_ids = [row["batch_id"] for row in manifest["batches"] if not (out / row["batch_id"]).exists()]
            else:
                batch_ids = args.batches
            if not batch_ids:
                continue
            results = submit(spec, out, args.model, batch_ids, args.stream, args.max_tokens, args.reasoning_effort)
            jobs.extend(results)
            if results and (len(results) < len(batch_ids) or results[-1].get("http_status") in (401, 402, 403, 429)):
                break
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(jobs, ensure_ascii=False, indent=2))
    raise SystemExit(any(j.get("transport_error") or j.get("parse_error") for j in jobs))

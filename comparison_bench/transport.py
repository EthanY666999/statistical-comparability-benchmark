"""Strict JSON decoding and a loopback-only inference client."""

import json
import math
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


def _unique_keys(members):
    result = {}
    for key, value in members:
        if key in result:
            raise ValueError(f"Repeated JSON field {key!r}.")
        result[key] = value
    return result


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Invalid JSON number {value!r}.")
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant {value!r}.")


def parse_answer(response):
    text = response.strip()
    fence = re.fullmatch(r"\x60{3}(?:json)?[ \t]*\n(.*?)\n\x60{3}", text, flags=re.S | re.I)
    if fence:
        text = fence[1].strip()
    return json.loads(
        text,
        object_pairs_hook=_unique_keys,
        parse_float=_finite_float,
        parse_constant=_invalid_constant,
    )


class _RejectRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "The loopback endpoint redirected.", headers, fp)


def run_local(prompt, model, base_url, max_tokens, timeout):
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Local inference requires a loopback HTTP base URL.")

    request = Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0,
                "stream": False,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = build_opener(ProxyHandler({}), _RejectRedirects())
    try:
        with opener.open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Local endpoint returned HTTP {exc.code}.") from exc
    choice = result["choices"][0]
    content = choice["message"]["content"]
    if not isinstance(content, str):
        raise ValueError("The local endpoint returned no answer text.")
    return content, {
        "reported_model": result.get("model"),
        "finish_reason": choice.get("finish_reason"),
        "usage": result.get("usage"),
    }

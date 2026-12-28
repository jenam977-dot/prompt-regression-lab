"""Prompt Regression Lab core: scoring, comparison and drift detection.

Zero dependencies.  The lab answers three questions with numbers, not vibes:

1. How good is each prompt variant's output?  (assertion + rubric +
   reference-similarity + format + numeric scoring, 0-100 per case)
2. Which variant actually wins?  (per-case wins, mean/median, pass rate,
   latency p95, cost, run-to-run consistency)
3. Did anything regress since the baseline snapshot?  (score delta,
   pass/fail flips, output drift, latency regression, Cohen's d effect size)

API keys are read from the environment only and are never stored in a
report.  Offline/recorded outputs are a first-class input, so CI can gate
on prompt changes without spending a single token.
"""
from __future__ import annotations

import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field

__version__ = "0.2.0"

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?", re.I)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")


class LabError(Exception):
    """User-facing error (exit code 2)."""


# --------------------------------------------------------------------------
# Text similarity primitives
# --------------------------------------------------------------------------

def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def token_f1(a: str, b: str) -> float:
    ta, tb = Counter(tokens(a)), Counter(tokens(b))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    overlap = sum((ta & tb).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(ta.values())
    recall = overlap / sum(tb.values())
    return 2 * precision * recall / (precision + recall)


def cosine_similarity(a: str, b: str) -> float:
    ta, tb = Counter(tokens(a)), Counter(tokens(b))
    if not ta or not tb:
        return 1.0 if not ta and not tb else 0.0
    dot = sum(ta[t] * tb[t] for t in ta.keys() & tb.keys())
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    return dot / (na * nb) if na and nb else 0.0


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def edit_similarity(a: str, b: str) -> float:
    a, b = (a or "")[:2000], (b or "")[:2000]
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def text_similarity(a: str, b: str) -> float:
    """Blend of token F1, TF cosine and edit similarity, 0..1."""
    return (0.45 * token_f1(a, b) + 0.35 * cosine_similarity(a, b)
            + 0.20 * edit_similarity(a, b))


def extract_numbers(text: str) -> list[float]:
    out = []
    for m in _NUMBER_RE.findall(text or ""):
        try:
            out.append(float(m))
        except ValueError:
            pass
    return out


# --------------------------------------------------------------------------
# Suite model
# --------------------------------------------------------------------------

@dataclass
class Case:
    id: str
    input: str = ""
    prompt: str = ""
    reference: str = ""
    contains: list = field(default_factory=list)
    regex: list = field(default_factory=list)
    forbidden: list = field(default_factory=list)
    exact: str | None = None
    rubric: list = field(default_factory=list)          # [{term, weight}]
    json_keys: list = field(default_factory=list)
    numbers: list = field(default_factory=list)         # [{value, tolerance}]
    min_words: int | None = None
    max_words: int | None = None
    pass_score: float = 70.0
    weight: float = 1.0
    tags: list = field(default_factory=list)


@dataclass
class Suite:
    name: str
    cases: list
    variants: dict = field(default_factory=dict)  # name -> template
    pass_score: float = 70.0


def parse_suite(data: dict) -> Suite:
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) \
            or not data["cases"]:
        raise LabError("suite must be a JSON object with a non-empty 'cases' list")
    default_pass = float(data.get("pass_score", 70))
    cases, seen = [], set()
    for i, raw in enumerate(data["cases"]):
        if not isinstance(raw, dict):
            raise LabError(f"case #{i} is not an object")
        cid = str(raw.get("id") or f"case-{i + 1}")
        if cid in seen:
            raise LabError(f"duplicate case id: {cid}")
        seen.add(cid)
        rubric = []
        for item in raw.get("rubric", []) or []:
            if isinstance(item, str):
                rubric.append({"term": item, "weight": 1.0})
            elif isinstance(item, dict) and item.get("term"):
                rubric.append({"term": str(item["term"]),
                               "weight": float(item.get("weight", 1))})
        numbers = []
        for item in raw.get("numbers", []) or []:
            if isinstance(item, (int, float)):
                numbers.append({"value": float(item), "tolerance": 0.01})
            elif isinstance(item, dict) and "value" in item:
                numbers.append({"value": float(item["value"]),
                                "tolerance": float(item.get("tolerance", 0.01))})
        cases.append(Case(
            id=cid,
            input=str(raw.get("input", "")),
            prompt=str(raw.get("prompt", "")),
            reference=str(raw.get("reference", "")),
            contains=[str(x) for x in raw.get("contains", []) or []],
            regex=[str(x) for x in raw.get("regex", []) or []],
            forbidden=[str(x) for x in raw.get("forbidden", []) or []],
            exact=(None if raw.get("exact") is None else str(raw["exact"])),
            rubric=rubric,
            json_keys=[str(x) for x in raw.get("json_keys", []) or []],
            numbers=numbers,
            min_words=raw.get("min_words"),
            max_words=raw.get("max_words"),
            pass_score=float(raw.get("pass_score", default_pass)),
            weight=float(raw.get("weight", 1)),
            tags=[str(x) for x in raw.get("tags", []) or []],
        ))
    variants = {}
    raw_variants = data.get("variants") or {}
    if isinstance(raw_variants, dict):
        variants = {str(k): str(v) for k, v in raw_variants.items()}
    elif isinstance(raw_variants, list):
        for v in raw_variants:
            if isinstance(v, dict) and v.get("name"):
                variants[str(v["name"])] = str(v.get("template", "{input}"))
    return Suite(name=str(data.get("name", "prompt-suite")), cases=cases,
                 variants=variants, pass_score=default_pass)


def render_prompt(template: str, case: Case) -> str:
    text = template or case.prompt or "{input}"
    return (text.replace("{{input}}", case.input)
                .replace("{input}", case.input)
                .replace("{{prompt}}", case.prompt)
                .replace("{prompt}", case.prompt))


# --------------------------------------------------------------------------
# Scoring one output
# --------------------------------------------------------------------------

def _check(name, passed, score, detail=""):
    return {"name": name, "passed": bool(passed),
            "score": round(float(score), 2), "detail": detail}


def score_output(case: Case, text: str) -> dict:
    """Score one output 0-100.  Components renormalise over what the case
    actually specifies, so a case with only a reference is judged purely on
    similarity and a case with only assertions purely on assertions."""
    text = text or ""
    lowered = text.lower()
    components: list[tuple[str, float, float]] = []  # name, weight, 0..1
    checks: list[dict] = []
    critical_fail = False

    if case.exact is not None:
        ok = text.strip() == case.exact.strip()
        sim = text_similarity(text, case.exact)
        components.append(("exact", 3.0, 1.0 if ok else sim * 0.5))
        checks.append(_check("exact", ok, 100 if ok else sim * 50,
                             "exact match" if ok else "not an exact match"))
        critical_fail = critical_fail or not ok

    if case.contains:
        hits = [c for c in case.contains if c.lower() in lowered]
        frac = len(hits) / len(case.contains)
        components.append(("contains", 2.0, frac))
        missing = [c for c in case.contains if c not in hits]
        checks.append(_check("contains", frac == 1, frac * 100,
                             f"{len(hits)}/{len(case.contains)} present"
                             + (f"; missing: {', '.join(missing[:4])}" if missing else "")))

    if case.regex:
        hits = 0
        for pattern in case.regex:
            try:
                hits += bool(re.search(pattern, text, re.I | re.S))
            except re.error as exc:
                raise LabError(f"case {case.id}: bad regex {pattern!r}: {exc}")
        frac = hits / len(case.regex)
        components.append(("regex", 2.0, frac))
        checks.append(_check("regex", frac == 1, frac * 100,
                             f"{hits}/{len(case.regex)} patterns matched"))

    if case.forbidden:
        found = [f for f in case.forbidden if f.lower() in lowered]
        frac = 1.0 - len(found) / len(case.forbidden)
        components.append(("forbidden", 2.0, frac))
        checks.append(_check("forbidden", not found, frac * 100,
                             "clean" if not found
                             else f"forbidden present: {', '.join(found[:4])}"))
        critical_fail = critical_fail or bool(found)

    if case.rubric:
        total_w = sum(r["weight"] for r in case.rubric) or 1.0
        got = sum(r["weight"] for r in case.rubric
                  if r["term"].lower() in lowered)
        frac = got / total_w
        components.append(("rubric", 2.0, frac))
        missed = [r["term"] for r in case.rubric
                  if r["term"].lower() not in lowered]
        checks.append(_check("rubric", frac >= 0.999, frac * 100,
                             f"weighted coverage {frac:.0%}"
                             + (f"; missed: {', '.join(missed[:4])}" if missed else "")))

    if case.reference:
        sim = text_similarity(text, case.reference)
        components.append(("reference", 3.0, sim))
        checks.append(_check(
            "reference", sim >= 0.7, sim * 100,
            f"similarity {sim:.2f} (F1 {token_f1(text, case.reference):.2f}, "
            f"cos {cosine_similarity(text, case.reference):.2f}, "
            f"edit {edit_similarity(text, case.reference):.2f})"))

    if case.json_keys:
        parsed, frac, detail = None, 0.0, "not valid JSON"
        candidate = text.strip()
        fence = re.search(r"```(?:json)?\s*(.*?)```", candidate, re.S)
        if fence:
            candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate)
        except (ValueError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            present = [k for k in case.json_keys if k in parsed]
            frac = len(present) / len(case.json_keys)
            detail = f"{len(present)}/{len(case.json_keys)} keys present"
        elif parsed is not None:
            detail = "valid JSON but not an object"
        components.append(("json", 2.0, frac))
        checks.append(_check("json_keys", frac == 1, frac * 100, detail))

    if case.numbers:
        found_numbers = extract_numbers(text)
        hits = 0
        for want in case.numbers:
            tol = max(want["tolerance"], abs(want["value"]) * want["tolerance"]
                      if want["tolerance"] < 1 else want["tolerance"])
            hits += any(abs(n - want["value"]) <= tol for n in found_numbers)
        frac = hits / len(case.numbers)
        components.append(("numbers", 2.0, frac))
        checks.append(_check("numbers", frac == 1, frac * 100,
                             f"{hits}/{len(case.numbers)} expected numbers found"))

    word_count = len(tokens(text))
    if case.min_words is not None or case.max_words is not None:
        lo = case.min_words or 0
        hi = case.max_words if case.max_words is not None else math.inf
        if lo <= word_count <= hi:
            frac = 1.0
        elif word_count < lo:
            frac = word_count / lo if lo else 0.0
        else:
            frac = max(0.0, 1.0 - (word_count - hi) / hi) if hi else 0.0
        components.append(("length", 1.0, frac))
        checks.append(_check("length", frac == 1, frac * 100,
                             f"{word_count} words (want {lo}.."
                             f"{'∞' if hi == math.inf else hi})"))

    if not components:
        frac = 1.0 if text.strip() else 0.0
        components.append(("non_empty", 1.0, frac))
        checks.append(_check("non_empty", bool(text.strip()), frac * 100,
                             "output present" if text.strip() else "empty output"))

    total_w = sum(w for _, w, _ in components)
    score = 100.0 * sum(w * v for _, w, v in components) / total_w
    if critical_fail:
        score = min(score, 40.0)
    if not text.strip():
        score = 0.0
    return {
        "score": round(score, 2),
        "passed": bool(score >= case.pass_score and not critical_fail),
        "critical_fail": critical_fail,
        "word_count": word_count,
        "components": {name: round(v * 100, 2) for name, _, v in components},
        "checks": checks,
    }


# --------------------------------------------------------------------------
# Collecting outputs: recorded file or live OpenAI-compatible endpoint
# --------------------------------------------------------------------------

def _normalise_output(raw) -> dict:
    if isinstance(raw, str):
        return {"text": raw}
    if isinstance(raw, dict):
        return {"text": str(raw.get("text", raw.get("output", ""))),
                "latency_ms": raw.get("latency_ms"),
                "tokens": raw.get("tokens"),
                "cost": raw.get("cost")}
    return {"text": str(raw)}


def normalise_outputs(data) -> dict:
    """Accept {variant: {case: text|[runs]}} or {case: text} (one variant)."""
    if not isinstance(data, dict) or not data:
        raise LabError("outputs must be a non-empty JSON object")
    values = list(data.values())
    if all(isinstance(v, (str, list)) or
           (isinstance(v, dict) and ("text" in v or "output" in v))
           for v in values):
        data = {"default": data}
    result: dict[str, dict[str, list[dict]]] = {}
    for variant, per_case in data.items():
        if not isinstance(per_case, dict):
            raise LabError(f"outputs[{variant!r}] must map case id -> output")
        result[str(variant)] = {}
        for cid, raw in per_case.items():
            runs = raw if isinstance(raw, list) else [raw]
            result[str(variant)][str(cid)] = [_normalise_output(r) for r in runs]
    return result


def fetch_live_outputs(suite: Suite, base_url: str, model: str,
                       api_key: str, timeout: float = 60.0,
                       temperature: float = 0.0) -> dict:
    """Call an OpenAI-compatible /chat/completions endpoint per variant×case.
    The key travels in the Authorization header only."""
    variants = suite.variants or {"default": "{input}"}
    url = base_url.rstrip("/") + "/chat/completions"
    result: dict[str, dict[str, list[dict]]] = {}
    for vname, template in variants.items():
        result[vname] = {}
        for case in suite.cases:
            payload = json.dumps({
                "model": model, "temperature": temperature,
                "messages": [{"role": "user",
                              "content": render_prompt(template, case)}],
            }).encode()
            req = urllib.request.Request(
                url, data=payload, method="POST",
                headers={"Content-Type": "application/json",
                         "Authorization": f"Bearer {api_key}"})
            started = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8", "replace"))
            except urllib.error.HTTPError as exc:
                raise LabError(f"endpoint HTTP {exc.code} for variant "
                               f"{vname!r} case {case.id!r}")
            except (urllib.error.URLError, TimeoutError, ValueError) as exc:
                raise LabError(f"endpoint call failed for variant {vname!r} "
                               f"case {case.id!r}: {type(exc).__name__}")
            latency = (time.monotonic() - started) * 1000
            try:
                text = body["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                raise LabError("endpoint reply had no choices[0].message.content")
            usage = body.get("usage") or {}
            result[vname][case.id] = [{
                "text": str(text), "latency_ms": round(latency, 1),
                "tokens": usage.get("total_tokens"), "cost": None}]
    return result


# --------------------------------------------------------------------------
# Evaluation, variant summary, pairwise comparison
# --------------------------------------------------------------------------

def _percentile(values, pct):
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1,
              max(0, math.ceil(pct / 100 * len(ordered)) - 1))
    return ordered[idx]


def evaluate(suite: Suite, outputs: dict) -> dict:
    case_by_id = {c.id: c for c in suite.cases}
    variants_out = {}
    for vname, per_case in outputs.items():
        case_rows = []
        for case in suite.cases:
            runs_raw = per_case.get(case.id)
            if not runs_raw:
                case_rows.append({
                    "case": case.id, "missing": True, "score": 0.0,
                    "passed": False, "runs": [], "output": "",
                    "consistency": None, "latency_ms": None})
                continue
            runs = []
            for raw in runs_raw:
                scored = score_output(case, raw["text"])
                runs.append({**scored, "output": raw["text"],
                             "latency_ms": raw.get("latency_ms"),
                             "tokens": raw.get("tokens"),
                             "cost": raw.get("cost")})
            scores = [r["score"] for r in runs]
            mean = statistics.fmean(scores)
            consistency = None
            if len(scores) > 1:
                sd = statistics.pstdev(scores)
                consistency = round(max(0.0, 100.0 - sd * 2), 2)
            latencies = [r["latency_ms"] for r in runs
                         if isinstance(r.get("latency_ms"), (int, float))]
            case_rows.append({
                "case": case.id, "missing": False,
                "score": round(mean, 2),
                "passed": bool(mean >= case.pass_score
                               and not any(r["critical_fail"] for r in runs)),
                "weight": case.weight, "tags": case.tags,
                "output": runs[0]["output"], "runs": runs,
                "consistency": consistency,
                "latency_ms": (round(statistics.fmean(latencies), 1)
                               if latencies else None),
            })
        present = [r for r in case_rows if not r["missing"]]
        scores = [r["score"] for r in present]
        weights = [case_by_id[r["case"]].weight for r in present]
        weighted = (sum(s * w for s, w in zip(scores, weights)) / sum(weights)
                    if scores and sum(weights) else 0.0)
        latencies = [r["latency_ms"] for r in present
                     if isinstance(r.get("latency_ms"), (int, float))]
        costs = [run["cost"] for r in present for run in r["runs"]
                 if isinstance(run.get("cost"), (int, float))]
        consistencies = [r["consistency"] for r in present
                         if r["consistency"] is not None]
        variants_out[vname] = {
            "cases": case_rows,
            "mean_score": round(weighted, 2),
            "median_score": round(statistics.median(scores), 2) if scores else 0.0,
            "pass_rate": round(100.0 * sum(r["passed"] for r in present)
                               / len(present), 2) if present else 0.0,
            "passed": sum(r["passed"] for r in present),
            "total": len(present),
            "missing": [r["case"] for r in case_rows if r["missing"]],
            "latency_p50_ms": _percentile(latencies, 50),
            "latency_p95_ms": _percentile(latencies, 95),
            "total_cost": round(sum(costs), 6) if costs else None,
            "consistency": (round(statistics.fmean(consistencies), 2)
                            if consistencies else None),
            "worst_cases": [r["case"] for r in
                            sorted(present, key=lambda r: r["score"])[:3]],
        }
    # per-case wins
    wins = Counter()
    for case in suite.cases:
        scored = [(v, next(r["score"] for r in data["cases"]
                           if r["case"] == case.id))
                  for v, data in variants_out.items()
                  if not next(r["missing"] for r in data["cases"]
                              if r["case"] == case.id)]
        if scored:
            best = max(s for _, s in scored)
            for v, s in scored:
                if s == best:
                    wins[v] += 1
    for vname, data in variants_out.items():
        data["wins"] = wins.get(vname, 0)
    ranking = sorted(variants_out,
                     key=lambda v: (-variants_out[v]["mean_score"],
                                    -variants_out[v]["pass_rate"], v))
    return {"suite": suite.name, "variants": variants_out, "ranking": ranking,
            "winner": ranking[0] if ranking else None}


def pairwise(report: dict) -> list[dict]:
    names = report["ranking"]
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rows_a = {r["case"]: r for r in report["variants"][a]["cases"]}
            rows_b = {r["case"]: r for r in report["variants"][b]["cases"]}
            shared = [c for c in rows_a if c in rows_b
                      and not rows_a[c]["missing"] and not rows_b[c]["missing"]]
            deltas = [rows_a[c]["score"] - rows_b[c]["score"] for c in shared]
            out.append({
                "a": a, "b": b, "cases": len(shared),
                "a_wins": sum(d > 0.001 for d in deltas),
                "b_wins": sum(d < -0.001 for d in deltas),
                "ties": sum(abs(d) <= 0.001 for d in deltas),
                "mean_delta": round(statistics.fmean(deltas), 2) if deltas else 0.0,
            })
    return out


# --------------------------------------------------------------------------
# Baseline snapshot + drift
# --------------------------------------------------------------------------

def make_snapshot(report: dict) -> dict:
    return {
        "kind": "prompt-regression-lab/snapshot", "version": 1,
        "suite": report["suite"],
        "variants": {
            v: {r["case"]: {"score": r["score"], "passed": r["passed"],
                            "output": r["output"],
                            "latency_ms": r.get("latency_ms")}
                for r in data["cases"] if not r["missing"]}
            for v, data in report["variants"].items()},
    }


def _snapshot_variants(data: dict) -> dict:
    if isinstance(data, dict) and isinstance(data.get("variants"), dict):
        # either a snapshot or a full JSON report
        out = {}
        for v, per_case in data["variants"].items():
            if isinstance(per_case, dict) and isinstance(per_case.get("cases"), list):
                out[v] = {r["case"]: {"score": r["score"],
                                      "passed": r["passed"],
                                      "output": r.get("output", ""),
                                      "latency_ms": r.get("latency_ms")}
                          for r in per_case["cases"] if not r.get("missing")}
            elif isinstance(per_case, dict):
                out[v] = per_case
        return out
    raise LabError("baseline must be a snapshot or report JSON from this tool")


def drift(report: dict, baseline_data: dict) -> dict:
    base = _snapshot_variants(baseline_data)
    per_variant = {}
    for vname, data in report["variants"].items():
        base_cases = base.get(vname)
        if not base_cases:
            per_variant[vname] = {"verdict": "NO_BASELINE", "cases": []}
            continue
        rows, deltas, drifts, flips = [], [], [], []
        latency_deltas = []
        for row in data["cases"]:
            if row["missing"] or row["case"] not in base_cases:
                continue
            old = base_cases[row["case"]]
            delta = row["score"] - float(old.get("score", 0))
            output_drift = round(
                100.0 * (1.0 - text_similarity(row["output"],
                                               str(old.get("output", "")))), 2)
            flip = None
            if old.get("passed") and not row["passed"]:
                flip = "pass→fail"
            elif not old.get("passed") and row["passed"]:
                flip = "fail→pass"
            if flip:
                flips.append({"case": row["case"], "flip": flip})
            lat_delta = None
            if isinstance(row.get("latency_ms"), (int, float)) and \
                    isinstance(old.get("latency_ms"), (int, float)) \
                    and old["latency_ms"]:
                lat_delta = round(100.0 * (row["latency_ms"]
                                           - old["latency_ms"])
                                  / old["latency_ms"], 2)
                latency_deltas.append(lat_delta)
            deltas.append(delta)
            drifts.append(output_drift)
            rows.append({"case": row["case"], "score_delta": round(delta, 2),
                         "output_drift": output_drift, "flip": flip,
                         "latency_delta_pct": lat_delta})
        mean_delta = statistics.fmean(deltas) if deltas else 0.0
        mean_drift = statistics.fmean(drifts) if drifts else 0.0
        # Cohen's d of the paired deltas (effect size, not just raw points)
        effect = None
        if len(deltas) > 1 and statistics.pstdev(deltas) > 0:
            effect = round(mean_delta / statistics.pstdev(deltas), 3)
        bad_flips = sum(f["flip"] == "pass→fail" for f in flips)
        if mean_delta <= -5 or bad_flips:
            verdict = "REGRESSION"
        elif mean_delta >= 5:
            verdict = "IMPROVED"
        elif mean_drift >= 40:
            verdict = "DRIFTED"   # same score, very different words
        else:
            verdict = "STABLE"
        per_variant[vname] = {
            "verdict": verdict, "cases": rows,
            "mean_score_delta": round(mean_delta, 2),
            "mean_output_drift": round(mean_drift, 2),
            "flips": flips, "effect_size_d": effect,
            "mean_latency_delta_pct": (round(statistics.fmean(latency_deltas), 2)
                                       if latency_deltas else None),
            "new_cases": [r["case"] for r in data["cases"]
                          if not r["missing"] and r["case"] not in base_cases],
            "removed_cases": [c for c in base_cases
                              if c not in {r["case"] for r in data["cases"]}],
        }
    verdicts = [v["verdict"] for v in per_variant.values()]
    overall = ("REGRESSION" if "REGRESSION" in verdicts else
               "IMPROVED" if verdicts and all(v in ("IMPROVED", "STABLE")
                                              for v in verdicts)
               and "IMPROVED" in verdicts else
               "DRIFTED" if "DRIFTED" in verdicts else
               "STABLE" if verdicts else "NO_BASELINE")
    return {"overall": overall, "variants": per_variant}

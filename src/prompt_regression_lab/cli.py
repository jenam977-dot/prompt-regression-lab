"""prompt-lab command line interface.  Exit 0 pass, 1 gate failed, 2 error."""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import core
from .render import render_html, render_json, render_markdown, render_table

EXAMPLE_SUITE = {
    "name": "support-replies",
    "pass_score": 70,
    "variants": {
        "plain": "Answer the customer: {input}",
        "structured": "Answer the customer politely, give the refund window "
                      "and next step: {input}",
    },
    "cases": [
        {"id": "refund", "input": "I want my money back for order 42",
         "contains": ["30 days"], "forbidden": ["as an AI"],
         "rubric": [{"term": "sorry", "weight": 1},
                    {"term": "refund", "weight": 2}],
         "reference": "Sorry about that. You can get a refund within "
                      "30 days; we will email the label today."},
        {"id": "json-status", "input": "status of order 42 as JSON",
         "json_keys": ["order", "status"], "max_words": 30},
    ],
}
EXAMPLE_OUTPUTS = {
    "plain": {
        "refund": "As an AI I cannot help with refunds.",
        "json-status": "Your order is shipping soon.",
    },
    "structured": {
        "refund": "Sorry about that — you can get a refund within 30 days; "
                  "we will email the return label today.",
        "json-status": "{\"order\": 42, \"status\": \"shipped\"}",
    },
}


def _load_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        raise core.LabError(f"file not found: {path}")
    except json.JSONDecodeError as exc:
        raise core.LabError(f"{path} is not valid JSON: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prompt-lab",
        description="Compare prompt variants, score outputs, detect drift "
                    "and regressions against a baseline snapshot.")
    parser.add_argument("--version", action="version",
                        version=f"prompt-lab {core.__version__}")
    sub = parser.add_subparsers(dest="command")

    run = sub.add_parser("run", help="score outputs (recorded or live)")
    run.add_argument("suite", help="suite JSON file")
    run.add_argument("--outputs", help="recorded outputs JSON "
                                       "{variant: {case: text}}")
    run.add_argument("--endpoint", help="OpenAI-compatible base URL, "
                                        "e.g. https://api.openai.com/v1")
    run.add_argument("--model", help="model name for --endpoint")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--baseline", help="baseline snapshot/report JSON "
                                        "for drift + regression detection")
    run.add_argument("--snapshot-out", help="write a baseline snapshot here")
    run.add_argument("--format", choices=("table", "json", "markdown", "html"),
                     default="table")
    run.add_argument("--output", help="write the report to this file")
    run.add_argument("--fail-under", type=float, default=None,
                     help="exit 1 if the winner's mean score is below this")
    run.add_argument("--fail-on-regression", action="store_true",
                     help="exit 1 when drift verdict is REGRESSION")

    init = sub.add_parser("init", help="write an example suite + outputs")
    init.add_argument("--dir", default=".", help="directory to write into")
    return parser


def _cmd_init(args) -> int:
    os.makedirs(args.dir, exist_ok=True)
    for name, payload in (("suite.json", EXAMPLE_SUITE),
                          ("outputs.json", EXAMPLE_OUTPUTS)):
        path = os.path.join(args.dir, name)
        if os.path.exists(path):
            raise core.LabError(f"{path} already exists; not overwriting")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        print(f"wrote {path}")
    print("run: prompt-lab run suite.json --outputs outputs.json")
    return 0


def _cmd_run(args) -> int:
    suite = core.parse_suite(_load_json(args.suite))
    if args.outputs and args.endpoint:
        raise core.LabError("use either --outputs or --endpoint, not both")
    if args.outputs:
        outputs = core.normalise_outputs(_load_json(args.outputs))
    elif args.endpoint:
        if not args.model:
            raise core.LabError("--endpoint needs --model")
        api_key = (os.environ.get("PROMPT_LAB_API_KEY")
                   or os.environ.get("OPENAI_API_KEY") or "")
        if not api_key:
            raise core.LabError("set PROMPT_LAB_API_KEY (or OPENAI_API_KEY) "
                                "in the environment; keys are never taken "
                                "as arguments")
        outputs = core.fetch_live_outputs(
            suite, args.endpoint, args.model, api_key,
            temperature=args.temperature)
    else:
        raise core.LabError("give --outputs FILE (recorded, free) or "
                            "--endpoint URL --model NAME (live)")
    report = core.evaluate(suite, outputs)
    report["pairwise"] = core.pairwise(report)
    drift_data = None
    if args.baseline:
        drift_data = core.drift(report, _load_json(args.baseline))
    if args.snapshot_out:
        with open(args.snapshot_out, "w", encoding="utf-8") as fh:
            json.dump(core.make_snapshot(report), fh, indent=2)
            fh.write("\n")
    renderers = {"table": render_table, "json": render_json,
                 "markdown": render_markdown, "html": render_html}
    text = renderers[args.format](report, drift_data)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {args.output} (winner: {report['winner']})")
    else:
        sys.stdout.write(text)
    winner_score = report["variants"][report["winner"]]["mean_score"]
    if args.fail_under is not None and winner_score < args.fail_under:
        print(f"gate: winner score {winner_score:.1f} < {args.fail_under}",
              file=sys.stderr)
        return 1
    if args.fail_on_regression and drift_data \
            and drift_data["overall"] == "REGRESSION":
        print("gate: REGRESSION vs baseline", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    try:
        if args.command == "init":
            return _cmd_init(args)
        return _cmd_run(args)
    except core.LabError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

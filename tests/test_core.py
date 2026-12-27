import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from prompt_regression_lab import core
from prompt_regression_lab.cli import main
from prompt_regression_lab.render import render_html, render_markdown, render_table

SUITE = {
    "name": "demo",
    "variants": {"a": "Answer: {input}", "b": "Answer well: {input}"},
    "cases": [
        {"id": "refund", "input": "money back", "contains": ["30 days"],
         "forbidden": ["as an AI"],
         "rubric": [{"term": "sorry", "weight": 1},
                    {"term": "refund", "weight": 2}],
         "reference": "Sorry, refund within 30 days."},
        {"id": "math", "input": "6*7", "numbers": [{"value": 42}]},
        {"id": "json", "input": "status", "json_keys": ["order", "status"]},
    ],
}
OUTPUTS = {
    "a": {"refund": "As an AI, no.", "math": "41",
          "json": "shipping soon"},
    "b": {"refund": "Sorry — refund within 30 days.",
          "math": "The answer is 42.",
          "json": '{"order": 1, "status": "shipped"}'},
}


def report():
    suite = core.parse_suite(SUITE)
    rep = core.evaluate(suite, core.normalise_outputs(OUTPUTS))
    rep["pairwise"] = core.pairwise(rep)
    return rep


def test_similarity_primitives():
    assert core.text_similarity("same words here", "same words here") == 1.0
    assert core.text_similarity("alpha beta", "gamma delta") < 0.2
    assert core.levenshtein("kitten", "sitting") == 3
    assert core.extract_numbers("pay 1,250.5 or -3") == [1.0, 250.5, -3.0]


def test_scoring_components():
    case = core.parse_suite(SUITE).cases[0]
    good = core.score_output(case, "Sorry — refund within 30 days.")
    bad = core.score_output(case, "As an AI, no refund for you in 30 days, sorry.")
    assert good["score"] > 90 and good["passed"]
    assert bad["critical_fail"] and bad["score"] <= 40 and not bad["passed"]
    assert core.score_output(case, "")["score"] == 0.0


def test_exact_regex_length_and_numbers():
    suite = core.parse_suite({"cases": [
        {"id": "x", "exact": "yes", "regex": [r"^y"], "max_words": 2,
         "numbers": [7]}]})
    case = suite.cases[0]
    assert core.score_output(case, "yes")["components"]["exact"] == 100
    long = core.score_output(case, "yes " + "word " * 10)
    assert long["components"]["length"] < 100
    with pytest.raises(core.LabError):
        core.score_output(core.parse_suite(
            {"cases": [{"id": "y", "regex": ["("]}]}).cases[0], "hi")


def test_winner_wins_and_pairwise():
    rep = report()
    assert rep["winner"] == "b"
    assert rep["variants"]["b"]["wins"] == 3
    assert rep["variants"]["b"]["pass_rate"] == 100
    pair = rep["pairwise"][0]
    assert (pair["a"], pair["b"]) == ("b", "a")
    assert pair["a_wins"] == 3 and pair["mean_delta"] > 0


def test_missing_and_multiple_runs_consistency():
    suite = core.parse_suite(SUITE)
    outputs = core.normalise_outputs({"b": {
        "refund": [{"text": "Sorry — refund within 30 days.",
                    "latency_ms": 100, "cost": 0.001},
                   {"text": "Sorry — refund within 30 days.",
                    "latency_ms": 300, "cost": 0.001}],
        "math": "42"}})
    rep = core.evaluate(suite, outputs)
    v = rep["variants"]["b"]
    assert v["missing"] == ["json"]
    assert v["consistency"] == 100
    assert v["latency_p95_ms"] == 200.0  # mean of the two runs
    assert v["total_cost"] == 0.002


def test_single_variant_output_shape():
    outputs = core.normalise_outputs({"refund": "Sorry, refund in 30 days."})
    assert list(outputs) == ["default"]


def test_drift_regression_improved_drifted_stable():
    rep = report()
    snap = core.make_snapshot(rep)
    assert core.drift(rep, snap)["overall"] == "STABLE"

    worse = json.loads(json.dumps(OUTPUTS))
    worse["b"]["refund"] = "No."
    worse["b"]["math"] = "41"
    suite = core.parse_suite(SUITE)
    rep2 = core.evaluate(suite, core.normalise_outputs(worse))
    d = core.drift(rep2, snap)
    assert d["overall"] == "REGRESSION"
    assert d["variants"]["b"]["flips"]

    # same assertions satisfied, completely different words -> DRIFTED
    reworded = json.loads(json.dumps(OUTPUTS))
    reworded["b"]["refund"] = ("Apologies! sorry, your refund is approved; "
                               "30 days is the window, truly sorry, refund "
                               "refund refund sorry sorry.")
    rep3 = core.evaluate(suite, core.normalise_outputs(reworded))
    d3 = core.drift(rep3, snap)
    assert d3["variants"]["b"]["mean_output_drift"] > 0


def test_bad_suite_and_outputs_rejected():
    with pytest.raises(core.LabError):
        core.parse_suite({"cases": []})
    with pytest.raises(core.LabError):
        core.parse_suite({"cases": [{"id": "x"}, {"id": "x"}]})
    with pytest.raises(core.LabError):
        core.normalise_outputs({})
    with pytest.raises(core.LabError):
        core.drift(report(), {"nope": 1})


def test_renderers_escape_html():
    suite = core.parse_suite({"name": "<script>x</script>", "cases": [
        {"id": "c", "contains": ["ok"]}]})
    rep = core.evaluate(suite, core.normalise_outputs(
        {"v": {"c": "<script>alert(1)</script> ok"}}))
    rep["pairwise"] = []
    page = render_html(rep)
    assert "<script>alert" not in page and "&lt;script&gt;" in page
    assert "Winner" in render_table(rep)
    assert "| v |" in render_markdown(rep)


def test_cli_run_gates_and_snapshot(tmp_path):
    suite_p = tmp_path / "suite.json"
    out_p = tmp_path / "outputs.json"
    snap_p = tmp_path / "baseline.json"
    suite_p.write_text(json.dumps(SUITE))
    out_p.write_text(json.dumps(OUTPUTS))
    assert main(["run", str(suite_p), "--outputs", str(out_p),
                 "--snapshot-out", str(snap_p)]) == 0
    assert json.loads(snap_p.read_text())["kind"].endswith("snapshot")
    assert main(["run", str(suite_p), "--outputs", str(out_p),
                 "--baseline", str(snap_p),
                 "--fail-on-regression"]) == 0
    assert main(["run", str(suite_p), "--outputs", str(out_p),
                 "--fail-under", "101"]) == 1
    html_p = tmp_path / "report.html"
    assert main(["run", str(suite_p), "--outputs", str(out_p),
                 "--format", "html", "--output", str(html_p)]) == 0
    assert "Prompt Regression Lab" in html_p.read_text()
    assert main(["run", str(suite_p)]) == 2          # no outputs/endpoint
    assert main(["run", str(tmp_path / "nope.json"),
                 "--outputs", str(out_p)]) == 2


def test_cli_init(tmp_path):
    assert main(["init", "--dir", str(tmp_path)]) == 0
    assert (tmp_path / "suite.json").exists()
    assert main(["init", "--dir", str(tmp_path)]) == 2  # refuses overwrite
    assert main(["run", str(tmp_path / "suite.json"), "--outputs",
                 str(tmp_path / "outputs.json"), "--fail-under", "80"]) == 0


def test_live_endpoint_key_never_in_report(monkeypatch):
    suite = core.parse_suite(SUITE)

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {
                "content": "Sorry — refund within 30 days. 42 "
                           '{"order":1,"status":"ok"}'}}],
                "usage": {"total_tokens": 9}}).encode()

    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["auth"] = req.headers.get("Authorization")
        return FakeResp()

    monkeypatch.setattr(core.urllib.request, "urlopen", fake_urlopen)
    outputs = core.fetch_live_outputs(suite, "https://example.invalid/v1",
                                      "m", "dummy-key-for-test")
    assert seen["auth"] == "Bearer dummy-key-for-test"
    rep = core.evaluate(suite, outputs)
    assert "dummy-key-for-test" not in json.dumps(rep)
    assert rep["variants"]["a"]["latency_p95_ms"] is not None

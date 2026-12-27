"""Table / Markdown / JSON / self-contained HTML rendering."""
from __future__ import annotations

import html
import json


def _fmt(value, suffix=""):
    return "—" if value is None else f"{value}{suffix}"


def render_table(report: dict, drift_data: dict | None = None) -> str:
    lines = [f"Prompt Regression Lab — {report['suite']}", ""]
    lines.append(f"{'variant':<22}{'score':>8}{'median':>8}{'pass':>10}"
                 f"{'wins':>6}{'p95 ms':>10}{'cost':>10}{'consist':>9}")
    for name in report["ranking"]:
        v = report["variants"][name]
        pass_str = f"{v['passed']}/{v['total']} {v['pass_rate']:.0f}%"
        lines.append(
            f"{name:<22}{v['mean_score']:>8.1f}{v['median_score']:>8.1f}"
            f"{pass_str:>10}"
            f"{v['wins']:>6}{_fmt(v['latency_p95_ms']):>10}"
            f"{_fmt(v['total_cost']):>10}{_fmt(v['consistency']):>9}")
        if v["missing"]:
            lines.append(f"  missing outputs: {', '.join(v['missing'])}")
        if v["worst_cases"]:
            lines.append(f"  worst cases: {', '.join(v['worst_cases'])}")
    lines.append("")
    lines.append(f"Winner: {report['winner']}")
    for pair in report.get("pairwise", []):
        lines.append(f"  {pair['a']} vs {pair['b']}: {pair['a_wins']}W-"
                     f"{pair['ties']}T-{pair['b_wins']}L, "
                     f"mean delta {pair['mean_delta']:+.1f}")
    if drift_data:
        lines.append("")
        lines.append(f"Drift vs baseline: {drift_data['overall']}")
        for name, d in drift_data["variants"].items():
            if d["verdict"] == "NO_BASELINE":
                lines.append(f"  {name}: no baseline")
                continue
            flips = ", ".join(f"{f['case']} {f['flip']}" for f in d["flips"])
            lines.append(
                f"  {name}: {d['verdict']}  score {d['mean_score_delta']:+.1f}, "
                f"output drift {d['mean_output_drift']:.0f}/100"
                + (f", latency {d['mean_latency_delta_pct']:+.0f}%"
                   if d.get("mean_latency_delta_pct") is not None else "")
                + (f", flips: {flips}" if flips else ""))
    # per-case detail for the winner keeps the table readable
    winner = report["variants"].get(report["winner"] or "", {})
    if winner:
        lines.append("")
        lines.append(f"Cases ({report['winner']}):")
        for row in winner["cases"]:
            mark = "PASS" if row["passed"] else "FAIL"
            lines.append(f"  [{mark}] {row['case']:<24} {row['score']:>6.1f}")
    return "\n".join(lines) + "\n"


def render_markdown(report: dict, drift_data: dict | None = None) -> str:
    lines = [f"# Prompt Regression Lab — {report['suite']}", "",
             "| Variant | Score | Median | Pass | Wins | p95 ms | Cost |",
             "|---|---:|---:|---|---:|---:|---:|"]
    for name in report["ranking"]:
        v = report["variants"][name]
        lines.append(f"| {name} | {v['mean_score']:.1f} | {v['median_score']:.1f} "
                     f"| {v['passed']}/{v['total']} ({v['pass_rate']:.0f}%) "
                     f"| {v['wins']} | {_fmt(v['latency_p95_ms'])} "
                     f"| {_fmt(v['total_cost'])} |")
    lines += ["", f"**Winner: {report['winner']}**", ""]
    if drift_data:
        lines += [f"## Drift vs baseline: {drift_data['overall']}", ""]
        for name, d in drift_data["variants"].items():
            if d["verdict"] == "NO_BASELINE":
                lines.append(f"- {name}: no baseline")
            else:
                lines.append(f"- {name}: **{d['verdict']}**, score "
                             f"{d['mean_score_delta']:+.1f}, output drift "
                             f"{d['mean_output_drift']:.0f}/100")
        lines.append("")
    for name in report["ranking"]:
        lines += [f"## {name}", "", "| Case | Score | Result |",
                  "|---|---:|---|"]
        for row in report["variants"][name]["cases"]:
            lines.append(f"| {row['case']} | {row['score']:.1f} | "
                         f"{'PASS' if row['passed'] else 'FAIL'} |")
        lines.append("")
    return "\n".join(lines)


def render_json(report: dict, drift_data: dict | None = None) -> str:
    payload = dict(report)
    if drift_data:
        payload["drift"] = drift_data
    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def _bar(score: float) -> str:
    colour = "#1a9850" if score >= 80 else "#e8a13a" if score >= 60 else "#d64545"
    width = max(0.0, min(100.0, score))
    return (f'<div class="bar"><div class="fill" style="width:{width:.0f}%;'
            f'background:{colour}"></div></div>')


def render_html(report: dict, drift_data: dict | None = None) -> str:
    e = html.escape
    cards = []
    for rank, name in enumerate(report["ranking"], 1):
        v = report["variants"][name]
        cards.append(
            f'<section class="card"><h2>#{rank} {e(name)}</h2>'
            f'<div class="big">{v["mean_score"]:.1f}</div>{_bar(v["mean_score"])}'
            f'<p>median {v["median_score"]:.1f} · pass {v["passed"]}/{v["total"]}'
            f' ({v["pass_rate"]:.0f}%) · wins {v["wins"]}'
            f' · p95 {_fmt(v["latency_p95_ms"], " ms")}'
            f' · cost {_fmt(v["total_cost"])}'
            f' · consistency {_fmt(v["consistency"])}</p>'
            + (f'<p class="warn">missing: {e(", ".join(v["missing"]))}</p>'
               if v["missing"] else "")
            + f'<p>worst: {e(", ".join(v["worst_cases"]))}</p></section>')
    drift_html = ""
    if drift_data:
        rows = []
        for name, d in drift_data["variants"].items():
            if d["verdict"] == "NO_BASELINE":
                rows.append(f"<tr><td>{e(name)}</td><td>NO_BASELINE</td>"
                            "<td>—</td><td>—</td><td></td></tr>")
                continue
            flips = ", ".join(f"{f['case']} {f['flip']}" for f in d["flips"])
            rows.append(
                f"<tr><td>{e(name)}</td><td><b>{e(d['verdict'])}</b></td>"
                f"<td>{d['mean_score_delta']:+.1f}</td>"
                f"<td>{d['mean_output_drift']:.0f}/100</td>"
                f"<td>{e(flips)}</td></tr>")
        drift_html = (f"<h2>Drift vs baseline: {e(drift_data['overall'])}</h2>"
                      "<table><tr><th>Variant</th><th>Verdict</th>"
                      "<th>Score Δ</th><th>Output drift</th><th>Flips</th></tr>"
                      + "".join(rows) + "</table>")
    case_sections = []
    for name in report["ranking"]:
        rows = []
        for row in report["variants"][name]["cases"]:
            checks = ""
            if row["runs"]:
                checks = "<br>".join(
                    f"{'✓' if c['passed'] else '✗'} {e(c['name'])}: "
                    f"{e(c['detail'])}"
                    for c in row["runs"][0]["checks"])
            rows.append(
                f"<tr><td>{e(row['case'])}</td><td>{row['score']:.1f}</td>"
                f"<td>{'PASS' if row['passed'] else 'FAIL'}</td>"
                f"<td>{_bar(row['score'])}</td><td class='small'>{checks}</td>"
                f"<td class='small'><pre>{e(row['output'][:600])}</pre></td></tr>")
        case_sections.append(
            f"<h2>Cases — {e(name)}</h2><table><tr><th>Case</th><th>Score</th>"
            "<th>Result</th><th></th><th>Checks</th><th>Output</th></tr>"
            + "".join(rows) + "</table>")
    pairwise_rows = "".join(
        f"<tr><td>{e(p['a'])} vs {e(p['b'])}</td><td>{p['a_wins']}W-"
        f"{p['ties']}T-{p['b_wins']}L</td><td>{p['mean_delta']:+.1f}</td></tr>"
        for p in report.get("pairwise", []))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prompt Regression Lab — {e(report['suite'])}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;margin:2rem auto;max-width:1100px;padding:0 1rem;color:#1c2430;background:#f7f8fa}}
h1{{margin-bottom:.2rem}} .sub{{color:#5a6572}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:1rem}}
.card{{background:#fff;border:1px solid #dde2e8;border-radius:12px;padding:1rem}}
.big{{font-size:2.4rem;font-weight:700}}
.bar{{height:10px;background:#e6eaef;border-radius:5px;min-width:90px}}
.fill{{height:100%;border-radius:5px}}
table{{width:100%;border-collapse:collapse;background:#fff;margin:1rem 0}}
th,td{{border:1px solid #dde2e8;padding:.45rem .6rem;text-align:left;vertical-align:top}}
.small{{font-size:.82rem}} pre{{white-space:pre-wrap;margin:0;font:inherit}}
.warn{{color:#b3261e}}
</style></head><body>
<h1>Prompt Regression Lab</h1>
<p class="sub">{e(report['suite'])} · winner <b>{e(report['winner'] or '—')}</b></p>
<div class="cards">{''.join(cards)}</div>
<h2>Pairwise</h2>
<table><tr><th>Match</th><th>W-T-L</th><th>Mean Δ</th></tr>{pairwise_rows}</table>
{drift_html}
{''.join(case_sections)}
<p class="sub">Generated by prompt-regression-lab. Scores blend assertions,
rubric coverage, reference similarity, format and numeric checks.</p>
</body></html>
"""

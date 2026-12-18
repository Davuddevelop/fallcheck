# Builds report.md and a single self-contained report.html (numbers, table, chart, replay GIF).
from __future__ import annotations

import base64
import html
import os

from .config import CONDITIONS
from .stats import bin_counts, wilson_interval, zero_fall_message

LABELS = {"push_impulse": ("Push impulse (requested)", "N*s"), "push_yaw_deg": ("Push direction", "deg"),
          "push_time": ("Push time", "s"), "slope_deg": ("Ground slope", "deg"),
          "payload_kg": ("Extra payload", "kg"), "friction": ("Floor friction", ""),
          "motor_weakness_pct": ("Motor weakness", "% torque lost")}

HONESTY = ("This report measures how often the robot fell under the test box above, in simulation. "
           "It does not prove the robot is safe, it does not search for rare failures, and a simulator is not the real robot.")


def summarize(meta: dict, rows: list) -> dict:
    n, falls = len(rows), sum(r["fell"] for r in rows)
    lo, hi = wilson_interval(falls, n)
    box = meta["config"]["box"]
    breakdown = {}
    for name in CONDITIONS:
        vals = [r["conditions"][name] for r in rows]
        breakdown[name] = bin_counts(vals, [r["fell"] for r in rows], box[name][0], box[name][1])
    fell = [r for r in rows if r["fell"]]
    # Worst fall = the run that fell fastest. With no falls, show the closest call (largest tilt) and say so.
    worst = min(fell, key=lambda r: (r["fall_time"], r["run"])) if fell else max(rows, key=lambda r: (r["max_tilt_deg"], -r["run"]))
    ratios = [r["delivered_impulse"] / r["requested_impulse"] for r in rows if r["requested_impulse"] > 0.05]
    return {"n": n, "falls": falls, "rate": falls / n, "lo": lo, "hi": hi, "breakdown": breakdown,
            "worst": worst, "worst_is_fall": bool(fell), "box": box,
            "ratio_min": min(ratios) if ratios else 1.0, "ratio_max": max(ratios) if ratios else 1.0}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def headline(s: dict) -> str:
    text = f"**{s['falls']} falls in {s['n']} runs = {_pct(s['rate'])}** (95% Wilson interval: {_pct(s['lo'])} to {_pct(s['hi'])})."
    return text + (("\n\n" + zero_fall_message(s["n"])) if s["falls"] == 0 else "")


def write_reports(out_dir: str, result, render: bool = True) -> list:
    """Writes report.md, report.html and (if it can be drawn) worst_fall.gif. Returns the paths really written."""
    from .replay import replay_case
    meta, rows = result.meta, result.runs
    s = summarize(meta, rows)
    gif = os.path.join(out_dir, "worst_fall.gif")
    if os.path.exists(gif):
        os.remove(gif)                      # a GIF left over from an earlier run must never end up in this report
    if not render:
        gif = None
    else:
        try:
            _, same = replay_case(os.path.join(out_dir, "runs.jsonl"), s["worst"]["run"], gif=gif)
            if not same:
                print("warning: replaying the worst run did not reproduce the stored numbers exactly.")
        except Exception as e:   # rendering needs OpenGL; the numbers must not be lost if it is missing
            print(f"warning: could not render the replay ({e}). On headless Linux install libegl1 and libgl1-mesa-dri.")
            if os.path.exists(gif):
                os.remove(gif)              # do not keep a half-written file
            gif = None
    write_from_summary(out_dir, meta, s, gif)
    written = [os.path.join(out_dir, "report.md"), os.path.join(out_dir, "report.html")]
    return written + ([gif] if gif and os.path.exists(gif) else [])


def write_from_summary(out_dir: str, meta: dict, s: dict, gif: str | None):
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(markdown(meta, s, gif))
    with open(os.path.join(out_dir, "report.html"), "w") as f:
        f.write(html_page(meta, s, gif))


def regenerate(runs_path: str):
    """`fallcheck report runs.jsonl`: rebuild report.md/html from the file, no simulation needed."""
    from .runner import read_runs
    meta, rows = read_runs(runs_path)
    out = os.path.dirname(os.path.abspath(runs_path))
    gif = os.path.join(out, "worst_fall.gif")
    write_from_summary(out, meta, summarize(meta, rows), gif if os.path.exists(gif) else None)
    return out


def _worst_text(s: dict) -> str:
    w, c = s["worst"], s["worst"]["conditions"]
    head = (f"Fastest fall: run {w['run']}, fell {w['fall_time']:.2f} s into the episode." if s["worst_is_fall"] else
            f"No run fell. Closest call: run {w['run']}, tilted {w['max_tilt_deg']:.1f} degrees at most.")
    return (f"{head} Conditions: push {c['push_impulse']:.2f} N*s requested ({w['delivered_impulse']:.2f} delivered) "
            f"at {c['push_time']:.2f} s, direction {c['push_yaw_deg']:.0f} deg, slope {c['slope_deg']:.1f} deg, "
            f"payload {c['payload_kg']:.2f} kg, friction {c['friction']:.2f}, motors weakened {c['motor_weakness_pct']:.1f}%.")


def _table_rows(s: dict, name: str):
    for lo, hi, n, falls in s["breakdown"][name]:
        a, b = wilson_interval(falls, n) if n else (0.0, 0.0)
        yield lo, hi, n, falls, (falls / n if n else 0.0), a, b


def _version_line(meta: dict) -> str:
    return (f"fallcheck {meta['fallcheck']} | MuJoCo {meta['mujoco']} | Python {meta['python']} | "
            f"config hash {meta['config_hash']} | seeds (sampling/sim/policy) "
            f"{meta['base_seeds']['sampling']}/{meta['base_seeds']['sim']}/{meta['base_seeds']['policy']}")


def markdown(meta: dict, s: dict, gif) -> str:
    out = ["# fallcheck report", "", headline(s), "", f"> {HONESTY}", ""]
    out += [f"Requested and delivered push impulse differ because the push is applied in whole control steps: "
            f"across runs, delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.", ""]
    out += ["## Which condition hurts most", "", "Fall rate in 4 equal bins across each condition's range "
            "(each bin has few runs, so look at the interval, not just the rate).", ""]
    for name in CONDITIONS:
        label, unit = LABELS[name]
        out += [f"**{label}** ({unit})" if unit else f"**{label}**", "", "| range | runs | falls | rate | 95% interval |", "|---|---|---|---|---|"]
        for lo, hi, n, falls, rate, a, b in _table_rows(s, name):
            out.append(f"| {lo:.2f} to {hi:.2f} | {n} | {falls} | {_pct(rate)} | {_pct(a)} to {_pct(b)} |")
        out.append("")
    out += ["## The worst fall", "", _worst_text(s), ""]
    out += ["![worst fall replay](worst_fall.gif)" if gif else "(no replay rendered)", ""]
    out += ["## Reproduce", "", f"`fallcheck replay runs.jsonl --run {s['worst']['run']}`", "", "---", _version_line(meta), ""]
    return "\n".join(out)


def _chart(s: dict, name: str) -> str:
    """A tiny SVG bar chart: 4 bars (fall rate per bin), with whiskers for the 95% interval."""
    w, h, pad = 250, 130, 22
    rows = list(_table_rows(s, name))
    top = max(0.05, max(r[6] for r in rows))                      # y axis ends at the highest interval end
    y = lambda v: h - pad - (h - 2 * pad) * v / top
    bw = (w - 2 * pad) / 4
    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(LABELS[name][0])}: fall rate by range">',
             f'<line x1="{pad}" y1="{h - pad}" x2="{w - 6}" y2="{h - pad}" stroke="var(--muted)"/>',
             f'<text x="2" y="{y(top) + 4}" class="tick">{100 * top:.0f}%</text><text x="2" y="{h - pad}" class="tick">0</text>']
    for i, (lo, hi, n, falls, rate, a, b) in enumerate(rows):
        x = pad + i * bw + 6
        parts.append(f'<rect x="{x:.1f}" y="{y(rate):.1f}" width="{bw - 12:.1f}" height="{h - pad - y(rate):.1f}" fill="var(--bar)">'
                     f'<title>{lo:.2f}-{hi:.2f}: {falls}/{n} fell ({_pct(rate)}), 95% interval {_pct(a)}-{_pct(b)}</title></rect>')
        cx = x + (bw - 12) / 2
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(a):.1f}" y2="{y(b):.1f}" stroke="var(--ink)" stroke-width="1.5"/>')
        parts.append(f'<text x="{cx:.1f}" y="{h - 8}" text-anchor="middle" class="tick">{lo:.3g}</text>')
    return "".join(parts) + "</svg>"


def html_page(meta: dict, s: dict, gif) -> str:
    e = html.escape
    sections = []
    for name in CONDITIONS:
        label, unit = LABELS[name]
        rows = "".join(f"<tr><td>{lo:.2f} to {hi:.2f}</td><td>{n}</td><td>{falls}</td><td>{_pct(rate)}</td><td>{_pct(a)} to {_pct(b)}</td></tr>"
                       for lo, hi, n, falls, rate, a, b in _table_rows(s, name))
        sections.append(f'<section class="card"><h3>{e(label)} <small>{e(unit)}</small></h3>{_chart(s, name)}'
                        f'<table><tr><th>range</th><th>runs</th><th>falls</th><th>rate</th><th>95% interval</th></tr>{rows}</table></section>')
    img = ""
    if gif:
        with open(gif, "rb") as f:
            img = f'<img alt="replay of the worst fall" src="data:image/gif;base64,{base64.b64encode(f.read()).decode()}">'
    head = headline(s).replace("**", "")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fallcheck report</title><style>
:root{{--bg:#fff;--ink:#16202a;--muted:#6b7785;--card:#f3f5f8;--bar:#c2410c}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12181f;--ink:#e6ebf0;--muted:#8a96a3;--card:#1c242d;--bar:#fb923c}}}}
body{{margin:0 auto;max-width:960px;padding:16px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}}
.big{{font-size:1.5rem;font-weight:650}} .note{{color:var(--muted)}} img{{max-width:100%;border-radius:8px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(280px,1fr));gap:12px}}
.card{{background:var(--card);border-radius:10px;padding:12px}} h3{{margin:0 0 4px;font-size:1rem}} small{{color:var(--muted);font-weight:400}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}} td,th{{text-align:left;padding:2px 4px}} .tick{{font-size:9px;fill:var(--muted)}}
footer{{color:var(--muted);font-size:.8rem;margin-top:24px}}
</style></head><body>
<h1>fallcheck report</h1><p class="big">{e(head.split(' (')[0])}</p><p>95% Wilson interval: {_pct(s['lo'])} to {_pct(s['hi'])}.</p>
{'<p>' + e(zero_fall_message(s['n'])) + '</p>' if s['falls'] == 0 else ''}
<p class="note">{e(HONESTY)}</p>
<p>Delivered impulse differs from the requested one because the push is applied in whole control steps; across runs delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.</p>
<h2>Which condition hurts most</h2><div class="grid">{''.join(sections)}</div>
<h2>The worst fall</h2><p>{e(_worst_text(s))}</p>{img}
<p>Reproduce: <code>fallcheck replay runs.jsonl --run {s['worst']['run']}</code></p>
<footer>{e(_version_line(meta))}</footer></body></html>"""

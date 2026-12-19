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

HONESTY = ("This is a measured rate inside the test box listed in this report, in simulation. "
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
    text = f"**{s['falls']} {'fall' if s['falls'] == 1 else 'falls'} in {s['n']} {'run' if s['n'] == 1 else 'runs'} = {_pct(s['rate'])}** (95% Wilson interval: {_pct(s['lo'])} to {_pct(s['hi'])})."
    return text + (("\n\n" + zero_fall_message(s["n"])) if s["falls"] == 0 else "")



def findings(s: dict, min_falls: int = 3) -> list:
    """Bins of a condition where the robot fell CLEARLY more than in the rest of the runs.

    "Clearly" = the 95% interval of that bin lies entirely above the 95% interval of all the other runs.
    That is a simple, conservative rule: a bin with few falls is never reported. Still, 28 bins are looked at,
    so one lone finding can be luck; the report says so.
    """
    n, falls = s["n"], s["falls"]
    out = []
    for name in CONDITIONS:
        for lo, hi, bn, bf in s["breakdown"][name]:
            rn, rf = n - bn, falls - bf
            if bf < min_falls or bn == 0 or rn == 0:
                continue
            if wilson_interval(bf, bn)[0] > wilson_interval(rf, rn)[1]:
                out.append({"name": name, "lo": lo, "hi": hi, "n": bn, "falls": bf, "rate": bf / bn,
                            "rest_rate": rf / rn, "share": bf / falls})
    return sorted(out, key=lambda f: -f["share"])


def _range_text(name: str, lo: float, hi: float) -> str:
    label, unit = LABELS[name]
    label = ("requested " + label.replace(" (requested)", "").lower()) if "(requested)" in label else label.lower()
    return f"{label} {lo:.3g} to {hi:.3g}" + (f" {unit}" if unit else "")


def lead_sentences(s: dict) -> list:
    """The plain-language answer, before any table."""
    if s["falls"] == 0:
        return [f"No run fell. That does not mean it cannot: with {s['n']} runs the true rate could still be as high as about "
                f"{_pct(3 / s['n'])}. Run more cases, or widen the test box, to look harder."]
    found = findings(s)
    if not found:
        return ["No single condition stands out: the falls are spread across the ranges, and each range holds too few runs to point at one."]
    out = []
    for f in found[:3]:
        out.append(f"{f['falls']} of the {s['falls']} falls ({_pct(f['share'])}) happened at {_range_text(f['name'], f['lo'], f['hi'])}: "
                   f"{_pct(f['rate'])} of the {f['n']} runs there fell, against {_pct(f['rest_rate'])} of all the other runs.")
    if len(found) == 1:
        out.append("Only one range stands out. With 28 ranges compared, a lone finding can be luck, so re-run with another sampling seed to check.")
    return out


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
    write_from_summary(out_dir, meta, s, gif, rows)
    written = [os.path.join(out_dir, "report.md"), os.path.join(out_dir, "report.html")]
    return written + ([gif] if gif and os.path.exists(gif) else [])


def write_from_summary(out_dir: str, meta: dict, s: dict, gif: str | None, rows=None):
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(markdown(meta, s, gif))
    with open(os.path.join(out_dir, "report.html"), "w") as f:
        f.write(html_page(meta, s, gif, rows))


def regenerate(runs_path: str):
    """`fallcheck report runs.jsonl`: rebuild report.md/html from the file, no simulation needed."""
    from .runner import read_runs
    meta, rows = read_runs(runs_path)
    out = os.path.dirname(os.path.abspath(runs_path))
    gif = os.path.join(out, "worst_fall.gif")
    write_from_summary(out, meta, summarize(meta, rows), gif if os.path.exists(gif) else None, rows)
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


def _box_rows(meta: dict):
    c = meta["config"]
    for name in CONDITIONS:
        lo, hi = c["box"][name]
        label, unit = LABELS[name]
        yield label, f"{lo:g} to {hi:g}" + (f" {unit}" if unit else "")
    f = c["fall"]
    yield "Counts as a fall", f"tilt over {f['tilt_deg']:g} deg, or base below {f['min_height']:g} m, for {f['grace_s']:g} s"
    yield "Episode", f"{c['episode']['duration_s']:g} s at {c['control']['rate_hz']:g} Hz"


def markdown(meta: dict, s: dict, gif) -> str:
    out = ["# fallcheck report", "", headline(s), ""]
    out += ["## What stands out", ""] + [f"- {t}" for t in lead_sentences(s)] + [""]
    out += [f"> {HONESTY}", ""]
    out += ["## The worst fall", "", _worst_text(s), ""]
    out += ["![worst fall replay](worst_fall.gif)" if gif else "(no replay rendered)", ""]
    out += [f"Run it again: `fallcheck replay runs.jsonl --run {s['worst']['run']}`", ""]
    out += ["## The test box", "", "| condition | range |", "|---|---|"] + [f"| {a} | {b} |" for a, b in _box_rows(meta)] + [""]
    out += [f"Requested and delivered push impulse differ because the push is applied in whole control steps: "
            f"across runs, delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.", ""]
    out += ["## Every condition", "", "Fall rate in 4 equal bins across each condition's range "
            "(each bin has few runs, so look at the interval, not just the rate).", ""]
    for name in CONDITIONS:
        label, unit = LABELS[name]
        out += [f"**{label}** ({unit})" if unit else f"**{label}**", "", "| range | runs | falls | rate | 95% interval |", "|---|---|---|---|---|"]
        for lo, hi, n, falls, rate, a, b in _table_rows(s, name):
            out.append(f"| {lo:.2f} to {hi:.2f} | {n} | {falls} | {_pct(rate)} | {_pct(a)} to {_pct(b)} |")
        out.append("")
    out += ["---", _version_line(meta), ""]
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


def _dot_strip(meta_rows: list) -> str:
    """One small square per run, in run order: red = fell. Shows the count at a glance, with no numbers to read."""
    n = len(meta_rows)
    if n > 1000:
        return ""
    cols = 50
    rows = (n + cols - 1) // cols
    cell = 12
    parts = [f'<svg class="dots" viewBox="0 0 {cols * cell} {rows * cell}" role="img" '
             f'aria-label="{sum(r["fell"] for r in meta_rows)} of {n} runs fell">']
    for i, r in enumerate(meta_rows):
        cls = "fell" if r["fell"] else "ok"
        parts.append(f'<rect class="{cls}" x="{(i % cols) * cell + 1}" y="{(i // cols) * cell + 1}" width="{cell - 3}" height="{cell - 3}" rx="2">'
                     f'<title>run {r["run"]}: {"fell" if r["fell"] else "stayed up"}</title></rect>')
    return "".join(parts) + "</svg>"


def html_page(meta: dict, s: dict, gif, rows=None) -> str:
    e = html.escape
    sections = []
    for name in CONDITIONS:
        label, unit = LABELS[name]
        trs = "".join(f"<tr><td>{lo:.2f} to {hi:.2f}</td><td>{n}</td><td>{falls}</td><td>{_pct(rate)}</td><td>{_pct(a)} to {_pct(b)}</td></tr>"
                      for lo, hi, n, falls, rate, a, b in _table_rows(s, name))
        sections.append(f'<section class="card"><h3>{e(label)} <small>{e(unit)}</small></h3>{_chart(s, name)}'
                        f'<table><tr><th>range</th><th>runs</th><th>falls</th><th>rate</th><th>95% interval</th></tr>{trs}</table></section>')
    img = ""
    if gif:
        with open(gif, "rb") as f:
            img = f'<img alt="replay of the worst fall" src="data:image/gif;base64,{base64.b64encode(f.read()).decode()}">'
    box = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in _box_rows(meta))
    lead = "".join(f"<li>{e(t)}</li>" for t in lead_sentences(s))
    dots = _dot_strip(rows) if rows else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fallcheck report</title><style>
:root{{--bg:#fff;--ink:#16202a;--muted:#5f6b78;--card:#f3f5f8;--bar:#c2410c;--ok:#c9d1d9;--line:#dde2e8}}
@media (prefers-color-scheme:dark){{:root{{--bg:#12181f;--ink:#e6ebf0;--muted:#97a3b0;--card:#1c242d;--bar:#fb923c;--ok:#33404d;--line:#2b353f}}}}
*{{box-sizing:border-box}}
body{{margin:0 auto;max-width:820px;padding:28px 16px 48px;background:var(--bg);color:var(--ink);font:17px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
h1{{font-size:.95rem;font-weight:600;color:var(--muted);margin:0 0 14px;letter-spacing:.04em;text-transform:uppercase}}
.answer{{font-size:clamp(2rem,7vw,3.2rem);line-height:1.1;font-weight:750;letter-spacing:-.02em;margin:0}}
.answer span{{color:var(--bar)}}
.sub{{color:var(--muted);margin:6px 0 18px}}
.dots{{width:100%;height:auto;display:block;margin:4px 0 22px}} .dots .ok{{fill:var(--ok)}} .dots .fell{{fill:var(--bar)}}
h2{{font-size:1.2rem;margin:34px 0 8px}}
ul.lead{{padding-left:20px;margin:0}} ul.lead li{{margin:6px 0}}
.note{{color:var(--muted);font-size:.9rem;border-left:3px solid var(--line);padding:2px 0 2px 12px;margin:20px 0}}
img{{max-width:100%;border-radius:8px}} code{{background:var(--card);padding:1px 6px;border-radius:5px;font-size:.9em}}
details{{border-top:1px solid var(--line);margin-top:18px;padding-top:10px}} summary{{cursor:pointer;font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;margin-top:12px}}
.card{{background:var(--card);border-radius:10px;padding:12px}} h3{{margin:0 0 4px;font-size:1rem}} small{{color:var(--muted);font-weight:400}}
table{{width:100%;border-collapse:collapse;font-size:.85rem}} td,th{{text-align:left;padding:3px 4px;vertical-align:top}} .tick{{font-size:9px;fill:var(--muted)}}
footer{{color:var(--muted);font-size:.8rem;margin-top:30px;word-break:break-word}}
</style></head><body>
<h1>fallcheck report</h1>
<p class="answer"><span>{s['falls']} of {s['n']}</span> runs fell</p>
<p class="sub">{_pct(s['rate'])}. The true rate is probably between {_pct(s['lo'])} and {_pct(s['hi'])} (95% Wilson interval).</p>
{dots}
<h2>What stands out</h2><ul class="lead">{lead}</ul>
<p class="note">{e(HONESTY)}</p>
<h2>The worst fall</h2><p>{e(_worst_text(s))}</p>{img}
<p>Run it again: <code>fallcheck replay runs.jsonl --run {s['worst']['run']}</code></p>
<details><summary>The test box and the fall rule</summary><table>{box}</table>
<p class="sub">Delivered push impulse differs from the requested one because the push is applied in whole control steps; across runs delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.</p></details>
<details><summary>Every condition, in 4 ranges each</summary><p class="sub">Each range holds few runs, so look at the interval bar, not just the height.</p><div class="grid">{''.join(sections)}</div></details>
<footer>{e(_version_line(meta))}</footer></body></html>"""

# Builds report.md and a single self-contained report.html (numbers, table, chart, replay GIF).
from __future__ import annotations

import base64
import html
import os

from ._sky import SKY_PNG_B64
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
        low, high = box[name]                           # a condition held at one value has nothing to compare across
        tested = high > low and meta.get("condition_effects", {}).get(name, True)
        breakdown[name] = bin_counts(vals, [r["fell"] for r in rows], low, high) if tested else []
    fell = [r for r in rows if r["fell"]]
    # Worst fall = the run that fell fastest. With no falls, show the closest call (largest tilt) and say so.
    real = [r for r in fell if not r.get("blew_up")] or fell           # a blown-up run shows nothing worth replaying
    worst = min(real, key=lambda r: (r["fall_time"], r["run"])) if fell else max(rows, key=lambda r: (r["max_tilt_deg"], -r["run"]))
    ratios = [r["delivered_impulse"] / r["requested_impulse"] for r in rows if r["requested_impulse"] > 0.05]
    return {"n": n, "falls": falls, "rate": falls / n, "lo": lo, "hi": hi, "breakdown": breakdown,
            "worst": worst, "worst_is_fall": bool(fell), "box": box, "blew_up": sum(bool(r.get("blew_up")) for r in rows),
            "ratio_min": min(ratios) if ratios else 1.0, "ratio_max": max(ratios) if ratios else 1.0}


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def headline(s: dict) -> str:
    text = f"**{s['falls']} {'fall' if s['falls'] == 1 else 'falls'} in {s['n']} {'run' if s['n'] == 1 else 'runs'} = {_pct(s['rate'])}** (95% Wilson interval: {_pct(s['lo'])} to {_pct(s['hi'])})."
    return text + (("\n\n" + zero_fall_message(s["n"])) if s["falls"] == 0 else "")



def blown_text(n: int) -> str:
    return (f"{n} {'run' if n == 1 else 'runs'} blew up the simulator (NaN or huge values). They are counted as falls, not as "
            "standing, but they are a failure of the simulation: check the model, its motor gains and the physics step.") if n else ""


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


def _towards(lo: float, hi: float) -> str:
    """A quarter of the compass in words. 0 degrees pushes along +x, the way the example robots face at the start; 90 is their left."""
    return {0: "front-left", 90: "back-left", 180: "back-right", 270: "front-right"}.get(round(lo), "") if round(hi - lo) == 90 else ""


def _range_text(name: str, lo: float, hi: float) -> str:
    label, unit = LABELS[name]
    label = ("requested " + label.replace(" (requested)", "").lower()) if "(requested)" in label else label.lower()
    where = _towards(lo, hi) if name == "push_yaw_deg" else ""
    return f"{label} {lo:.3g} to {hi:.3g}" + (f" {unit}" if unit else "") + (f" (pushed towards its {where})" if where else "")


def lead_sentences(s: dict) -> list:
    """The plain-language answer, before any table."""
    if s["falls"] == 0:
        if s["n"] <= 3:
            return [f"No run fell, but {s['n']} {'run is' if s['n'] == 1 else 'runs are'} too few to say anything. Run more cases."]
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
            _, same = replay_case(os.path.join(out_dir, "runs.jsonl"), s["worst"]["run"], policy=meta["policy"], gif=gif)
            if not same:
                print("warning: replaying the worst run did not reproduce the stored numbers exactly.")
        except Exception as e:   # rendering needs OpenGL; the numbers must not be lost if it is missing
            hint = "" if "no frames" in str(e) else " On headless Linux install libegl1 and libgl1-mesa-dri."
            print(f"warning: could not render the replay ({e}).{hint}")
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


def checked_text(meta: dict) -> str:
    """What the check before the campaign found. Older runs files have none: then nothing is claimed."""
    effects = meta.get("condition_effects")
    if effects is None:
        return ""
    words = lambda names: ", ".join(LABELS[n][0].replace(" (requested)", "").lower() for n in names)
    dead = [n for n, changed in effects.items() if not changed]
    if dead:
        return f"NOT TESTED: {words(dead)} had no effect on the simulation, so these runs say nothing about it."
    return f"Checked before the runs: {words(effects)} each changed the simulation." if effects else ""


def _subject(meta: dict) -> str:
    """What was tested, by file name only: full paths can show a user name."""
    name = lambda p: str(p).replace("\\", "/").rsplit("/", 1)[-1]
    return f"{name(meta['policy'])} on {name(meta['model'])}"


def _box_rows(meta: dict):
    c = meta["config"]
    for name in CONDITIONS:
        lo, hi = c["box"][name]
        label, unit = LABELS[name]
        yield label, f"{lo:g} to {hi:g}" + (f" {unit}" if unit else "")
    f = c["fall"]
    yield "Counts as a fall", f"tilt over {f['tilt_deg']:g} deg, or base below {f['min_height']:g} m, for {f['grace_s']:g} s"
    yield "Episode", f"{c['episode']['duration_s']:g} s at {c['control']['rate_hz']:g} Hz"
    if c.get("delay"):
        late, ms = c["delay"], 1000 / c["control"]["rate_hz"]
        names = {"observation_steps": "sensor readings", "action_steps": "actions"}
        yield "Delay", ", ".join(f"{names[k]} {v * ms:g} ms late ({v} control step{'s' if v > 1 else ''})" for k, v in late.items())


def markdown(meta: dict, s: dict, gif) -> str:
    out = ["# fallcheck report", "", headline(s), ""]
    out += ["## What stands out", ""] + [f"- {t}" for t in lead_sentences(s)] + [""]
    if s.get("blew_up"):
        out += [f"**{blown_text(s['blew_up'])}**", ""]
    if checked_text(meta):
        out += [checked_text(meta), ""]
    out += [f"> {HONESTY}", ""]
    out += ["## The worst fall", "", _worst_text(s), ""]
    out += ["![worst fall replay](worst_fall.gif)" if gif else "(no replay rendered)", ""]
    out += [f"Run it again: `fallcheck replay runs.jsonl --run {s['worst']['run']}`", ""]
    out += ["## The test box", "", "| condition | range |", "|---|---|"] + [f"| {a} | {b} |" for a, b in _box_rows(meta)] + [""]
    out += [f"Requested and delivered push impulse differ because the push is applied in whole control steps: "
            f"across runs, delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.", ""]
    out += ["## Every condition", "", "Fall rate in 4 equal bins across each condition's range "
            "(each bin has few runs, so look at the interval, not just the rate).", ""]
    for name in (c for c in CONDITIONS if s["breakdown"][c]):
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
        tick = (_towards(lo, hi) if name == "push_yaw_deg" else "") or f"{lo:.3g}-{hi:.3g}"
        parts.append(f'<text x="{cx:.1f}" y="{h - 8}" text-anchor="middle" class="tick">{tick}</text>')
    return "".join(parts) + "</svg>"


def _dot_strip(meta_rows: list) -> str:
    """One dot per run, in run order: orange with a ring = fell. Shows the count at a glance, with no numbers to read."""
    n = len(meta_rows)
    if n > 1000:
        return ""
    cols = 50
    rows = (n + cols - 1) // cols
    cell = 14
    parts = [f'<svg class="dots" viewBox="0 0 {cols * cell} {rows * cell}" role="img" '
             f'aria-label="{sum(r["fell"] for r in meta_rows)} of {n} runs fell">']
    for i, r in enumerate(meta_rows):
        cls = "fell" if r["fell"] else "ok"
        cx, cy = (i % cols) * cell + cell / 2, (i // cols) * cell + cell / 2
        ring = f'<circle class="ring" cx="{cx}" cy="{cy}" r="{cell / 2 - 0.2}"/>' if r["fell"] else ""
        parts.append(f'{ring}<circle class="{cls}" cx="{cx}" cy="{cy}" r="{cell / 2 - 2.6}">'
                     f'<title>run {r["run"]}: {"fell" if r["fell"] else "stayed up"}</title></circle>')
    return "".join(parts) + "</svg>"


def _chips(s: dict) -> str:
    c, w = s["worst"]["conditions"], s["worst"]
    items = [("push", f"{c['push_impulse']:.1f} N*s requested"), ("delivered", f"{w['delivered_impulse']:.1f} N*s"),
             ("direction", f"{c['push_yaw_deg']:.0f} deg"), ("at", f"{c['push_time']:.2f} s"),
             ("slope", f"{c['slope_deg']:.1f} deg"), ("payload", f"{c['payload_kg']:.2f} kg"),
             ("friction", f"{c['friction']:.2f}"), ("motors", f"{c['motor_weakness_pct']:.0f}% weaker")]
    return "".join(f'<div class="chip"><span>{html.escape(k)}</span>{html.escape(v)}</div>' for k, v in items)


def _spread(s: dict, name: str) -> float:
    rates = [r[4] for r in _table_rows(s, name) if r[2]]
    return max(rates) - min(rates) if rates else 0.0


def _more(cards: list) -> str:
    if not cards:
        return ""
    title = "The other condition" if len(cards) == 1 else f"The other {len(cards)} conditions"
    return f'<details><summary>{title}</summary><div class="grid">{"".join(cards)}</div></details>'


def html_page(meta: dict, s: dict, gif, rows=None) -> str:
    e = html.escape
    order = sorted((c for c in CONDITIONS if s["breakdown"][c]), key=lambda nm: -_spread(s, nm))          # the conditions that matter most come first
    cards = []
    for name in order:
        label, unit = LABELS[name]
        trs = "".join(f"<tr><td>{lo:.2f} to {hi:.2f}</td><td>{n}</td><td>{falls}</td><td>{_pct(rate)}</td><td>{_pct(a)} to {_pct(b)}</td></tr>"
                      for lo, hi, n, falls, rate, a, b in _table_rows(s, name))
        cards.append(f'<section class="card"><h3>{e(label)} <small>{e(unit)}</small></h3>{_chart(s, name)}'
                     f'<details class="nums"><summary>Numbers</summary><table><tr><th>range</th><th>runs</th><th>falls</th><th>rate</th><th>95% interval</th></tr>{trs}</table></details></section>')
    img = ""
    if gif:
        with open(gif, "rb") as f:
            img = f'<img class="replay" alt="replay of the worst fall" src="data:image/gif;base64,{base64.b64encode(f.read()).decode()}">'
    box = "".join(f"<tr><td>{e(a)}</td><td>{e(b)}</td></tr>" for a, b in _box_rows(meta))
    warning = [t for t in [checked_text(meta)] if t.startswith("NOT TESTED")]     # first thing read, not a footnote
    warning += [blown_text(s["blew_up"])] if s.get("blew_up") else []
    lead = "".join(f"<li>{e(t)}</li>" for t in warning + lead_sentences(s))
    dots = _dot_strip(rows) if rows else ""
    head = (f"Fastest fall: run {s['worst']['run']}, {s['worst']['fall_time']:.2f} s into the episode." if s["worst_is_fall"] else
            f"No run fell. Closest call: run {s['worst']['run']}, tilted {s['worst']['max_tilt_deg']:.1f} degrees at most.")
    cmd = f"fallcheck replay runs.jsonl --run {s['worst']['run']}"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fallcheck report</title><style>
:root{{--bg:#0b0714;--panel:#120d20;--ink:#eceaf5;--muted:#9a94b4;--line:#2a2342;--ok:#4a4560;--fall:#ff7a14;--bar:#ff7a14;--card:#161027;color-scheme:dark}}
@media (prefers-color-scheme:light){{:root{{--bg:#f6f4fb;--panel:#ffffff;--ink:#17122a;--muted:#5d5878;--line:#dcd7ea;--ok:#c3bdd6;--fall:#d4570a;--bar:#d4570a;--card:#ffffff;color-scheme:light}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
.wrap{{max-width:880px;margin:0 auto;padding:0 16px}}
.hero{{background:#0b0714 url(data:image/png;base64,{SKY_PNG_B64}) center bottom/cover no-repeat;image-rendering:pixelated;position:relative;isolation:isolate;color:#eceaf5}}
.hero::before{{content:"";position:absolute;inset:0;z-index:-1;background:linear-gradient(180deg,#0b0714d9 0%,#0b071499 55%,#0b0714 100%)}}
.hero .wrap{{padding-top:30px;padding-bottom:26px}}
.eyebrow{{font:500 13px ui-monospace,Menlo,Consolas,monospace;letter-spacing:.08em;text-transform:uppercase;color:#cfc9e6;margin:0 0 18px;display:flex;align-items:center;gap:10px}}
.eyebrow i{{width:16px;height:16px;display:inline-block;background:repeating-linear-gradient(-35deg,#221f24 0 3px,#2b7ba6 3px 6px,#ff7a14 6px 9px)}}
.answer{{font-size:clamp(2.2rem,8vw,4rem);line-height:1.02;font-weight:800;letter-spacing:-.025em;margin:0}}
.answer span{{color:#ff7a14}}
.what{{font:13px ui-monospace,Menlo,Consolas,monospace;color:#cfc9e6;margin:0 0 6px;word-break:break-all}}
.sub{{color:#d8d3ec;margin:8px 0 18px;max-width:60ch}}
.dots{{width:100%;height:auto;display:block;margin:0}} .dots .ok{{fill:#6a6486}} .dots .fell{{fill:#ff7a14}} .dots .ring{{fill:none;stroke:#ff7a14;stroke-width:1}}
main{{padding-top:6px;padding-bottom:40px}}
h2{{font-size:1.15rem;margin:36px 0 12px;display:flex;align-items:center;gap:10px}}
h2::before{{content:"";width:14px;height:14px;background:repeating-linear-gradient(-35deg,#221f24 0 3px,var(--fall) 3px 6px);flex:none}}
ul.lead{{list-style:none;padding:0;margin:0;display:grid;gap:10px}}
ul.lead li{{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--fall);padding:12px 14px;border-radius:2px}}
.note{{color:var(--muted);font-size:.9rem;border-top:1px solid var(--line);padding-top:12px;margin:22px 0 0}}
.replay{{display:block;width:100%;height:auto;border:1px solid var(--line);margin:10px 0}}
.nums{{margin-top:6px;padding-top:6px}} .nums summary{{font-weight:500;font-size:.82rem;color:var(--muted)}}
.chips{{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}}
.chip{{background:var(--panel);border:1px solid var(--line);padding:6px 10px;font:13px ui-monospace,Menlo,Consolas,monospace;border-radius:2px}}
.chip span{{display:block;color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.08em}}
.cmd{{display:flex;gap:10px;align-items:center;background:var(--panel);border:1px solid var(--line);padding:10px 12px;margin:10px 0;min-width:0}}
.cmd code{{font:13px ui-monospace,Menlo,Consolas,monospace;overflow-x:auto;white-space:nowrap;min-width:0;flex:1}}
.cmd button{{font:12px ui-monospace,Menlo,Consolas,monospace;background:transparent;color:var(--ink);border:1px solid var(--line);padding:5px 10px;cursor:pointer}}
.cmd button:hover,.cmd button:focus-visible{{border-color:var(--fall);color:var(--fall);outline:none}}
details{{border-top:1px solid var(--line);margin-top:22px;padding-top:12px}} summary{{cursor:pointer;font-weight:600}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:12px;margin-top:12px}}
.card{{background:var(--card);border:1px solid var(--line);padding:12px;border-radius:2px;min-width:0}} h3{{margin:0 0 4px;font-size:1rem}} small{{color:var(--muted);font-weight:400}}
table{{width:100%;border-collapse:collapse;font-size:.85rem;font-variant-numeric:tabular-nums}} td,th{{text-align:left;padding:4px 6px 4px 0;vertical-align:top;border-bottom:1px solid var(--line)}} th{{color:var(--muted);font-weight:500}}
.tick{{font-size:9px;fill:var(--muted)}}
.scroll{{overflow-x:auto}}
footer{{color:var(--muted);font-size:.78rem;margin-top:34px;word-break:break-word;font-family:ui-monospace,Menlo,Consolas,monospace}}
</style></head><body>
<header class="hero"><div class="wrap">
<p class="eyebrow"><i></i>fallcheck report</p>
<p class="what">{e(_subject(meta))}</p>
<p class="answer"><span>{s['falls']} of {s['n']}</span> runs fell</p>
<p class="sub">{_pct(s['rate'])}. The true rate is probably between {_pct(s['lo'])} and {_pct(s['hi'])} (95% Wilson interval), inside the test box below, in simulation.</p>
{dots}
</div></header>
<main class="wrap">
<h2>What stands out</h2><ul class="lead">{lead}</ul>
<p class="note">{e(checked_text(meta))} {e(HONESTY)}</p>
<h2>The worst fall</h2><p>{e(head)}</p>{img}<div class="chips">{_chips(s)}</div>
<div class="cmd"><code>{e(cmd)}</code><button type="button" data-copy="{e(cmd)}">Copy</button></div>
<h2>Where it falls</h2><p class="sub" style="color:var(--muted);margin:0 0 6px">Each condition cut into 4 equal ranges, the ones that change the result most first. Each range holds few runs, so read the whisker (the 95% interval), not just the bar.</p>
<div class="grid">{''.join(cards[:3])}</div>
{_more(cards[3:])}
<details><summary>The test box and the fall rule</summary><div class="scroll"><table>{box}</table></div>
<p class="sub" style="color:var(--muted)">Delivered push impulse differs from the requested one because the push is applied in whole control steps; across runs delivered/requested ranged from {s['ratio_min']:.2f} to {s['ratio_max']:.2f}.</p></details>
<footer>{e(_version_line(meta))}</footer>
</main>
<script>document.querySelectorAll("[data-copy]").forEach(function(b){{b.addEventListener("click",function(){{var t=b.getAttribute("data-copy"),d=function(ok){{var o=b.textContent;b.textContent=ok?"Copied":"Select it";setTimeout(function(){{b.textContent=o}},1400)}};try{{navigator.clipboard.writeText(t).then(function(){{d(true)}},function(){{d(false)}})}}catch(x){{d(false)}}}})}});</script>
</body></html>"""

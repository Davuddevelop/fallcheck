# One page for "is the new policy worse?": both versions on the same conditions, by push direction,
# and the replay of a case only one of them survived. Everything is inside the one .html file.
from __future__ import annotations

import base64
import html
import io
import math
import os
import tempfile

from .compare import by_condition, compare, no_discordant
from .gate import decide, sign_test
from .report import HONESTY, LABELS, _subject, checked_text
from .runner import read_runs

SECTORS = 12


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "no runs"


def by_direction(runs_a: list, runs_b: list) -> list:
    """Falls of each policy among the pushes from each of 12 directions; sector 0 is centred on 0 degrees."""
    out = [{"yaw": i * 360 // SECTORS, "n": 0, "a": 0, "b": 0} for i in range(SECTORS)]
    for x, y in zip(runs_a, runs_b):
        s = out[int(((x["conditions"]["push_yaw_deg"] + 180 / SECTORS) % 360) // (360 / SECTORS))]
        s["n"] += 1; s["a"] += x["fell"]; s["b"] += y["fell"]
    return out


def _rose(sectors: list, a: str, b: str) -> str:
    """The robot from above, facing up. Distance from the middle is the share of runs that fell there."""
    c, r = 210, 150
    top = max([0.05] + [s[k] / s["n"] for s in sectors for k in "ab" if s["n"]])
    top = math.ceil(top * 20) / 20                                        # up to the next 5%

    def xy(yaw, v):
        t = math.radians(yaw)
        return f"{c - math.sin(t) * r * v / top:.1f},{c - math.cos(t) * r * v / top:.1f}"

    def line(k, css):
        pts = " ".join(xy(s["yaw"], s[k] / s["n"] if s["n"] else 0) for s in sectors)
        return f'<polygon class="{css}" points="{pts}"/>'

    rings = "".join(f'<circle cx="{c}" cy="{c}" r="{r * f:.0f}" class="ring"/><text x="{c + 4}" y="{c - r * f - 3:.0f}" class="tick">{100 * top * f:.0f}%</text>'
                    for f in (0.5, 1.0))
    names = (f'<text x="{c}" y="34" text-anchor="middle">pushed forwards</text><text x="{c}" y="398" text-anchor="middle">backwards</text>'
             f'<text x="24" y="{c}" text-anchor="middle" transform="rotate(-90 24 {c})">to its left</text>'
             f'<text x="396" y="{c}" text-anchor="middle" transform="rotate(90 396 {c})">to its right</text>')
    hits = "".join(f'<circle cx="{xy(s["yaw"], s["a"] / s["n"] if s["n"] else 0).split(",")[0]}" cy="{xy(s["yaw"], s["a"] / s["n"] if s["n"] else 0).split(",")[1]}" r="4" class="dot">'
                   f'<title>{s["yaw"]} deg: {a} fell {s["a"]} of {s["n"]}, {b} fell {s["b"]} of {s["n"]}</title></circle>' for s in sectors)
    return (f'<svg viewBox="0 0 420 420" class="rose" role="img" aria-label="Share of runs that fell, by push direction">'
            f'{rings}<rect x="{c - 7}" y="{c - 13}" width="14" height="26" class="bot"/><path d="M{c - 4} {c - 13}l4 -6 4 6" class="bot"/>'
            f'{line("b", "old")}{line("a", "new")}{hits}{names}</svg>')


def _small(gif: str) -> bytes:
    """Half the size and every third frame, so the page can be sent as an attachment. Same playback speed."""
    from PIL import Image
    frames, times = [], []
    with Image.open(gif) as im:
        for i in range(0, im.n_frames, 3):
            im.seek(i)
            frames.append(im.convert("RGB").resize((im.width // 2, im.height // 2), Image.LANCZOS))
            times.append(3 * 40)
    times[-1] = 1600                                  # hold the last frame so the result can be read
    out = io.BytesIO()
    frames = [f.quantize(64, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(out, "GIF", save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
    return out.getvalue()


def _replays(path_a, path_b, meta_a, meta_b, runs_a, runs_b, names: tuple, render: bool) -> str:
    """The quickest fall that only one of the two had, replayed for both."""
    only = lambda x, y: [(p["fall_time"], p["run"]) for p, q in zip(x, y) if p["fell"] and not q["fell"]]
    cases, loser = only(runs_a, runs_b), 0
    if not cases:
        cases, loser = only(runs_b, runs_a), 1
    if not cases:
        return "<p>No run made one of them fall and not the other.</p>"
    run = min(cases)[1]
    c = runs_a[run]["conditions"]
    say = (f"Run {run}: {names[loser]} fell, {names[1 - loser]} did not. A requested push of {c['push_impulse']:.1f} N*s at "
           f"{c['push_yaw_deg']:.0f} deg, {c['payload_kg']:.1f} kg extra, friction {c['friction']:.2f}, slope {c['slope_deg']:.1f} deg, "
           f"motors {c['motor_weakness_pct']:.0f}% weaker.")
    shots = []
    if render:
        from .replay import replay_case
        with tempfile.TemporaryDirectory() as tmp:
            for i, (tag, path, meta) in enumerate(((names[0], path_a, meta_a), (names[1], path_b, meta_b))):
                gif = os.path.join(tmp, f"{i}.gif")
                try:
                    _, same = replay_case(path, run, policy=meta["policy"], gif=gif)
                    if not same:                             # the picture could then show the opposite of its caption
                        shots.append(f"<p>No replay for {tag}: run again here, it did not reproduce the stored result exactly "
                                     "(another MuJoCo or onnxruntime version, another machine, or changed files).</p>")
                        continue
                    data = base64.b64encode(_small(gif)).decode()
                    shots.append(f'<figure><img alt="Replay of run {run} with policy {tag}" src="data:image/gif;base64,{data}">'
                                 f'<figcaption>{tag}{" fell" if i == loser else " stayed up"}</figcaption></figure>')
                except Exception as e:                       # no display or no model file: the page is still useful
                    shots.append(f"<p>No replay for {tag}: {html.escape(str(e))}</p>")
    cmd = f"fallcheck replay runs.jsonl --run {run} --gif fall.gif"
    return f'<p>{html.escape(say)}</p><div class="pair">{"".join(shots)}</div><p class="muted">Again, in either folder: <code>{cmd}</code></p>'


def write_compare_page(path_a: str, path_b: str, out: str, render: bool = True, names: tuple = ("A", "B")) -> str:
    c = compare(path_a, path_b)                                      # raises if the two cannot be paired
    meta_a, runs_a = read_runs(path_a)
    meta_b, runs_b = read_runs(path_b)
    runs_a, runs_b = sorted(runs_a, key=lambda r: r["run"]), sorted(runs_b, key=lambda r: r["run"])
    e, n = html.escape, c["n"]
    a, b = (e(x) for x in names)
    cap = lambda x: x[:1].upper() + x[1:]
    verdict = {"worse": f"{names[0]} falls more than {names[1]}", "better": f"{names[0]} falls less than {names[1]}",
               "no difference found": f"No difference found between {names[0]} and {names[1]}"}[decide(c)]
    verdict = verdict[:1].upper() + verdict[1:]
    split = c["only_a"] + c["only_b"]
    luck = ""
    if split:
        p = sign_test(c["only_a"], c["only_b"])
        luck = (f" If they were equally good, luck would give a split this uneven "
                f"{'less than 1 time in 10,000' if p < 1e-4 else f'about 1 time in {round(1 / p):,}' if p < 0.5 else 'most of the time'}.")
    told = (f"In {split} of them only one fell: {a} {c['only_a']} times, {b} {c['only_b']}.{e(luck)}" if split
            else e(no_discordant(n)))
    notes = "".join(f'<p class="warn">{tag}: {e(t)}</p>' for tag, m in ((a, meta_a), (b, meta_b))
                    for t in [checked_text(m)] if t.startswith("NOT TESTED"))
    notes += "".join(f'<p class="warn">Warning: {e(w)}</p>' for w in c["warnings"])
    rows = "".join(f"<tr><td>{e(LABELS[x['condition']][0])}</td><td>{x['lo']:g} to {x['hi']:g} {e(LABELS[x['condition']][1])}</td>"
                   f"<td>{x['n']}</td><td>{x['falls_a']}</td><td>{x['falls_b']}</td></tr>"
                   for x in by_condition(path_a, path_b) if x["falls_a"] + x["falls_b"])
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fallcheck: {a} against {b}</title><style>
:root{{--bg:#0b0714;--panel:#120d20;--ink:#eceaf5;--muted:#9a94b4;--line:#2a2342;--fall:#ff7a14;color-scheme:dark}}
@media (prefers-color-scheme:light){{:root{{--bg:#f6f4fb;--panel:#fff;--ink:#17122a;--muted:#5d5878;--line:#dcd7ea;--fall:#d4570a;color-scheme:light}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}}
main{{max-width:880px;margin:0 auto;padding:28px 16px 48px}}h1{{font-size:clamp(1.9rem,6vw,3rem);line-height:1.08;margin:0 0 .4em;letter-spacing:-.02em}}
h2{{font-size:1.15rem;margin:36px 0 10px}}.muted{{color:var(--muted);font-size:.9rem}}code{{font:13px ui-monospace,Menlo,Consolas,monospace;overflow-wrap:anywhere}}
.who{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}}.who div{{background:var(--panel);border:1px solid var(--line);padding:12px 14px}}
.who b{{display:block;font-size:2rem;line-height:1.2}}.who .a b{{color:var(--fall)}}.warn{{border-left:4px solid var(--fall);padding:8px 12px;background:var(--panel)}}
.rose{{display:block;width:100%;max-width:460px;margin:0 auto}}.ring{{fill:none;stroke:var(--line)}}.bot{{fill:none;stroke:var(--muted);stroke-width:1.5}}
.new{{fill:color-mix(in srgb,var(--fall) 14%,transparent);stroke:var(--fall);stroke-width:2.5}}.old{{fill:none;stroke:var(--ink);stroke-width:1.5;stroke-dasharray:5 4}}
.dot{{fill:var(--fall)}}svg text{{fill:var(--muted);font:11px ui-monospace,Menlo,Consolas,monospace}}
.pair{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}}figure{{margin:0}}figure img{{display:block;width:100%;height:auto;border:1px solid var(--line)}}
.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:.88rem;font-variant-numeric:tabular-nums}}td,th{{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--line)}}th{{color:var(--muted);font-weight:500}}
</style></head><body><main>
<h1>{e(verdict)}</h1>
<p>Both met the same {n} conditions, in simulation. {told}</p>
<div class="who"><div class="a">{cap(a)}<b>{c['falls_a']} of {n}</b>{_pct(c['falls_a'], n)} fell<br><code>{e(_subject(meta_a))}</code></div>
<div>{cap(b)}<b>{c['falls_b']} of {n}</b>{_pct(c['falls_b'], n)} fell<br><code>{e(_subject(meta_b))}</code></div></div>
{notes}
<h2>By push direction</h2>{_rose(by_direction(runs_a, runs_b), a, b)}
<p class="muted">Solid: {a}. Dashed: {b}. Further from the middle means more falls. About {n // SECTORS} runs per direction, so small differences are noise.</p>
<h2>A push only one of them survived</h2>{_replays(path_a, path_b, meta_a, meta_b, runs_a, runs_b, names, render)}
<h2>By condition</h2><div class="scroll"><table><tr><th>condition</th><th>range</th><th>runs</th><th>{a} fell</th><th>{b} fell</th></tr>{rows}</table></div>
<p class="muted">Ranges with no falls in either are left out. With this many ranges, some differ by luck: leads to check, not findings.</p>
<p class="muted">{e(HONESTY)}</p>
</main></body></html>"""
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(page)
    return out

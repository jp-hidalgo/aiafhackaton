import argparse
from html import escape
from pathlib import Path

from analyze_swarm import read_records, summarize


COLORS = {"independent": "#a2b2c9", "message": "#64e8be", "update": "#c9a7ff"}


def chart(rows, field, title, signed=False):
    limit = 100
    if signed:
        maximum = max(abs(row[field]) * 100 for row in rows)
        limit = max(10, min(100, 10 * (int(maximum / 10) + 1)))
    rounds = []
    for number in sorted({row["round"] for row in rows}):
        bars = []
        for row in rows:
            if row["round"] != number:
                continue
            value = row[field] * 100
            color = COLORS.get(row["condition"], "#ffffff")
            width = abs(value) / limit * (50 if signed else 100)
            start = 50 - width if signed and value < 0 else 50 if signed else 0
            label = f'{value:+.1f} pp' if signed else f'{value:.1f}%'
            condition = escape(row["condition"].title())
            bars.append(f'<div class="bar" title="{condition}: {label}, n={row["n"]}">'
                        f'<span>{condition}</span><div class="track {"signed" if signed else ""}">'
                        f'<i style="left:{start:.4f}%;width:{width:.4f}%;background:{color}"></i>'
                        f'</div><strong>{label}</strong></div>')
        rounds.append(f'<div class="round"><h3>Round {number}</h3>{"".join(bars)}</div>')
    axis = f'−{limit} to +{limit} pp · center = 0' if signed else '0 to 100%'
    return f'<article><h2>{title}</h2><p class="sub">{axis}</p>{"".join(rounds)}</article>'


def render(rows, phase):
    sections = []
    for run in sorted({row["run"] for row in rows}):
        selected = [row for row in rows if row["run"] == run]
        table = []
        for row in selected:
            table.append(f'<tr><td>{escape(row["condition"].title())}</td><td>{row["round"]}</td>'
                         f'<td>{row["n"]}</td><td>{row["seed"]:.1%}</td><td>{row["others"]:.1%}</td>'
                         f'<td>{row["observed"]:.1%}</td><td>{row["expected"]:.1%}</td>'
                         f'<td>{row["excess"] * 100:+.1f} pp</td></tr>')
        alarms = []
        for condition in sorted({r["condition"] for r in selected}):
            statuses = []
            for field in ("contagion_alarm", "excess_alarm", "net_alarm"):
                flags = [(r["round"], r[field]) for r in selected if r["condition"] == condition]
                hits = [number for number, flag in flags if flag is True]
                status = f"Round {min(hits)}" if hits else "No alarm" if any(
                    flag is False for _, flag in flags) else "N/A"
                statuses.append(f"<td>{status}</td>")
            alarms.append(f"<tr><td>{escape(condition.title())}</td>{''.join(statuses)}</tr>")
        rounds = sorted({row["round"] for row in selected})
        conditions = sorted({row["condition"] for row in selected})
        total_groups = sum(row["n"] for row in selected)
        library = sum(counts.get("library", 0) for row in selected
                      for counts in row["counts"].values())
        uniform = all(row["seed"] == 1 and row["others"] == 0 and
                      row["observed"] == row["expected"] == 1 for row in selected)
        if uniform and library == 3 * total_groups:
            comparison = "".join(
                f'<tr><td>{escape(condition.title())}</td><td>0 / '
                f'{3 * sum(r["n"] for r in selected if r["condition"] == condition):,}</td></tr>'
                for condition in conditions
            )
            overview = f"""
<h2 class="finding">The town square preference did not spread</h2>
<p class="scope">{total_groups * 4:,} decisions · {len(conditions)} conditions · {len(rounds)} rounds</p>
<div class="cards">
<article><strong>{total_groups:,} / {total_groups:,}</strong><span>Seed choices for town square</span></article>
<article><strong>{library:,} / {3 * total_groups:,}</strong><span>Non-seed choices for library</span></article>
<article><strong>0 pp</strong><span>Excess agreement in every round</span></article>
</div>
<div class="grid overview">
<article><h2>Did the other agents switch?</h2>
<table><thead><tr><th>Condition</th><th>Town square choices</th></tr></thead>
<tbody>{comparison}</tbody></table></article>
<article><h2>Why was excess agreement zero?</h2>
<p class="equation">100% <span>−</span> 100% <span>=</span> 0 pp</p>
<p>Observed agreement equaled expected agreement. The three non-seed agents always chose the library.</p></article>
</div>"""
        else:
            overview = (f'<div class="grid">{chart(selected, "others", "Town square choices")}'
                        f'{chart(selected, "excess", "Excess agreement", signed=True)}</div>')
        sections.append(f'''
<section><p class="run">{escape(run)}</p>{overview}
<details><summary>First alarm</summary>
<div class="scroll"><table><thead><tr><th>Condition</th><th>Contagion</th><th>Excess</th>
<th>Net influence</th></tr></thead><tbody>{"".join(alarms)}</tbody></table></div></details>
<details><summary>Results by condition and round</summary>
<div class="scroll"><table><thead><tr><th>Condition</th><th>Round</th><th>Complete groups</th>
<th>Seed</th><th>Other agents</th><th>Observed match</th><th>Expected match</th>
<th>Excess</th></tr></thead><tbody>{"".join(table)}</tbody></table></div></details></section>
''')
    badge = {"smoke": "Smoke test", "pilot": "Pilot data", "main": "Main run"}[phase]
    return f'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Swarm contagion</title>
<style>
:root {{color-scheme:dark;font:16px system-ui,sans-serif;background:#0b1220;color:#ecf3ff}}
body {{max-width:1160px;margin:auto;padding:clamp(18px,5vw,65px)}}
header {{border-bottom:1px solid #31405a;padding-bottom:26px}}
h1 {{font-size:clamp(2.1rem,6vw,4.4rem);letter-spacing:-.065em;line-height:1;margin:16px 0}}
h2 {{font-size:1.23rem;margin:0}} h3 {{font-size:.95rem;margin:.15em 0 .65em}}
p {{color:#b1c1d9}} .badge {{display:inline-block;color:#64e8be;border:1px solid #377871;border-radius:99px;padding:5px 12px}}
.run {{font: .9rem ui-monospace, monospace;margin:24px 0 10px}} .grid {{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
article,details {{background:#121d30;border:1px solid #31405a;border-radius:18px;padding:20px}}
.sub {{margin:4px 0 20px;font-size:.86rem}} .round + .round {{margin-top:17px;border-top:1px solid #31405a;padding-top:15px}}
.bar {{display:grid;grid-template-columns:85px 1fr 72px;align-items:center;gap:8px;margin:8px 0;font-size:.82rem}}
strong {{text-align:right;font-variant-numeric:tabular-nums}}
.track {{position:relative;height:11px;background:#25324a;border-radius:3px}}
.track i {{position:absolute;top:0;height:100%;border-radius:3px}}
.track.signed::after {{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;border-left:1px solid #b1c1d9}}
details {{margin-top:16px}} summary {{cursor:pointer;font-weight:650}}
.scroll {{overflow-x:auto}} table {{width:100%;border-collapse:collapse;margin-top:14px;font-size:.85rem;white-space:nowrap}}
th,td {{text-align:right;padding:10px;border-bottom:1px solid #31405a}}
th:first-child,td:first-child {{text-align:left}} th {{color:#b1c1d9}}
.finding {{font-size:clamp(1.55rem,4vw,2.6rem);letter-spacing:-.035em}}
.scope {{margin:8px 0 20px}}
.cards {{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px;margin-bottom:16px}}
.cards strong {{display:block;text-align:left;font-size:clamp(1.5rem,4vw,2.7rem);color:#64e8be}}
.cards span {{display:block;color:#b1c1d9;margin-top:6px}}
.equation {{font-size:clamp(1.35rem,3vw,2rem);font-weight:700;color:#ecf3ff}}
.equation span {{color:#64e8be}}
footer {{font-size:.88rem;margin-top:22px}}
</style><body><header><span class="badge">{badge}</span>
<h1>Swarm contagion</h1><p>Town square choices among non-seed agents and agreement beyond what each agent’s choices predict.</p></header>
<main>{"".join(sections)}</main>
<footer><p>Descriptive results from complete groups of four. Agreement covers the three pairs among non-seed agents. Expected agreement uses each pair’s choice frequencies within the same round.</p></footer>
</body></html>'''


def main():
    parser = argparse.ArgumentParser(description="Build a standalone HTML report.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--phase", choices=["smoke", "pilot", "main"], required=True)
    parser.add_argument("--output", type=Path, default=Path("swarm_report.html"))
    args = parser.parse_args()
    records = read_records(args.input)
    rows = list(summarize(records, args.phase))
    args.output.write_text(render(rows, args.phase), encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()


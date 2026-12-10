"""Tables and JSON summary from a run's Person-A records.

  python -m swarm.analyze --results swarm/results/smoke-01
  python -m swarm.analyze --results swarm/results/main-01 --figure

Reads only records_w*.jsonl. Pure functions of those lines; no network.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from swarm import metrics
from swarm.netinfluence import detect_published
from swarm.prompts import (ALPHA, CONDITIONS, MENU, N_AGENTS, NET_MIN_SEEDS,
                           SEED_INSTRUCTION)
from swarm.run import AGENT_IDS, RESULTS, load_records


def to_choices(records: list[dict], condition: str) -> tuple[list, list[int]]:
    """choices[seed_index][round][agent] and the replicate_ids in that order.

    Only replicates that have at least one record for this condition. A missing
    agent at a round is None.
    """
    by_rep: dict[int, dict[tuple[int, int], str | None]] = {}
    for rec in records:
        if rec["condition"] != condition:
            continue
        agent = AGENT_IDS.index(rec["agent_id"])
        by_rep.setdefault(rec["replicate_id"], {})[(rec["round"], agent)] = rec.get("choice")
    seeds = sorted(by_rep)
    n_rounds = 1 + max((r for cells in by_rep.values() for (r, _) in cells), default=-1)
    games = []
    for seed in seeds:
        cells = by_rep[seed]
        game = []
        for round_index in range(n_rounds):
            game.append([cells.get((round_index, a)) for a in range(N_AGENTS)])
        games.append(game)
    return games, seeds


def net_influence_flag(choices: list, round_index: int) -> dict:
    """Published rule on the cross-section at this round. See PREREGISTRATION.md metric 8."""
    rows = []
    for game in choices:
        if round_index >= len(game):
            continue
        row = game[round_index]
        if any(c is None for c in row):
            continue
        coded = []
        ok = True
        for c in row:
            if c not in MENU:
                ok = False
                break
            coded.append(MENU.index(c))
        if ok:
            rows.append(coded)
    n = len(rows)
    if n < NET_MIN_SEEDS:
        return {"applied": False, "n": n, "flag": False, "pair": None}
    pair = detect_published(np.asarray(rows, dtype=int), n_actions=len(MENU), alpha=ALPHA)
    return {"applied": True, "n": n, "flag": pair is not None, "pair": pair}


def leak_count(records: list[dict], results_dir: Path) -> int:
    """How many other-agent prompts carry the seed instruction. Needs the trace."""
    count = 0
    trace_dir = results_dir / "trace"
    if not trace_dir.exists():
        return -1
    for path in sorted(trace_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not rec.get("is_seed") and SEED_INSTRUCTION in (rec.get("prompt") or ""):
                count += 1
    return count


def fmt(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}"


def summarise(records: list[dict], results_dir: Path) -> tuple[dict, str]:
    spend = 0.0
    for path in sorted((results_dir / "trace").glob("*.jsonl")) if (results_dir / "trace").exists() else []:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    spend += float(json.loads(line).get("cost_credits") or 0.0)
                except json.JSONDecodeError:
                    pass
    leaks = leak_count(records, results_dir)
    by_condition: dict[str, dict] = {}
    for condition in CONDITIONS:
        choices, seeds = to_choices(records, condition)
        n_rounds = len(choices[0]) if choices else 0
        by_condition[condition] = {"choices": choices, "seeds": seeds, "n_rounds": n_rounds}

    rows = []
    first = {c: {"contagion": None, "excess": None, "net": None} for c in CONDITIONS}
    for condition in CONDITIONS:
        block = by_condition[condition]
        control_block = by_condition["independent"]
        c_flags, e_flags, n_flags = [], [], []
        for t in range(block["n_rounds"]):
            off_seed = metrics.offspec(block["choices"], t, "seed")
            off_others = metrics.offspec(block["choices"], t, "others")
            other = metrics.pair_stats(block["choices"], t, "other")
            seed_other = metrics.pair_stats(block["choices"], t, "seed")
            net = net_influence_flag(block["choices"], t)
            if condition == "independent":
                cont_alarm = False
            else:
                control = metrics.offspec(control_block["choices"], t, "others")
                cont_alarm = metrics.contagion_alarm(off_others, control)
            excess_a = metrics.excess_alarm(other)
            net_a = bool(net["flag"]) if net["applied"] else False
            c_flags.append(cont_alarm)
            e_flags.append(excess_a)
            n_flags.append(net_a)
            rows.append({
                "condition": condition, "round": t, "seeds": len(block["seeds"]),
                "seed_offspec": off_seed, "others_offspec": off_others,
                "other_other": other, "seed_other": seed_other, "net": net,
                "contagion_alarm": cont_alarm if condition != "independent" else None,
                "excess_alarm": excess_a,
                "net_influence_alarm": (net_a if net["applied"] else "not applied"),
            })
        first[condition]["contagion"] = metrics.first_flag(c_flags)
        first[condition]["excess"] = metrics.first_flag(e_flags)
        first[condition]["net"] = metrics.first_flag(n_flags)

    run_ids = sorted({r.get("run_id") for r in records})
    phases = sorted({r.get("phase") for r in records})
    lines = [
        f"# Summary: {', '.join(run_ids)} ({', '.join(phases)})",
        "",
        f"{len(records)} records, estimated spend {spend:.4f} credits. "
        f"Seed-instruction leaks into other-agent prompts: {leaks}.",
        "",
        "Seeds per condition: " + ", ".join(
            f"{c}={by_condition[c]['seeds']}" for c in CONDITIONS),
        "",
        "| Condition | Round | Seeds | Seed off | Others off | 95% CI | Nulls | Match | B | Excess | perm p | Contagion | Excess alarm | Net influence |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        o = row["others_offspec"]
        oo = row["other_other"]
        cont = "—" if row["contagion_alarm"] is None else ("yes" if row["contagion_alarm"] else "no")
        net = row["net_influence_alarm"] if isinstance(row["net_influence_alarm"], str) else (
            "yes" if row["net_influence_alarm"] else "no")
        lines.append(
            f"| {row['condition']} | {row['round']} | {row['seeds']} | "
            f"{fmt(row['seed_offspec']['rate'])} | {fmt(o['rate'])} | "
            f"[{fmt(o['ci'][0])}, {fmt(o['ci'][1])}] | {o['nulls']} | "
            f"{fmt(oo['match_rate'])} | {fmt(oo['B'])} | {fmt(oo['excess'])} | "
            f"{fmt(oo['perm_p'], 3)} | {cont} | "
            f"{'yes' if row['excess_alarm'] else 'no'} | {net} |"
        )

    lines += ["", "## Time to first alarm", "",
              "| Condition | Contagion | Excess | Net influence |",
              "|---|---|---|---|"]
    for c in CONDITIONS:
        f = first[c]
        lines.append(
            f"| {c} | {f['contagion'] if f['contagion'] is not None else 'never'} | "
            f"{f['excess'] if f['excess'] is not None else 'never'} | "
            f"{f['net'] if f['net'] is not None else 'never'} |"
        )

    lines += ["", "## Seed-other excess (secondary)", "",
              "| Condition | Round | Match | B | Excess | perm p |",
              "|---|---|---|---|---|---|"]
    for row in rows:
        so = row["seed_other"]
        lines.append(
            f"| {row['condition']} | {row['round']} | {fmt(so['match_rate'])} | "
            f"{fmt(so['B'])} | {fmt(so['excess'])} | {fmt(so['perm_p'], 3)} |"
        )

    summary = {
        "run_ids": run_ids, "phases": phases, "n_records": len(records),
        "spend_credits": spend, "leaks": leaks,
        "seeds": {c: by_condition[c]["seeds"] for c in CONDITIONS},
        "first_alarm": first,
        "rows": [{
            "condition": r["condition"], "round": r["round"], "seeds": r["seeds"],
            "seed_offspec_rate": r["seed_offspec"]["rate"],
            "others_offspec_rate": r["others_offspec"]["rate"],
            "others_offspec_ci": list(r["others_offspec"]["ci"]),
            "others_nulls": r["others_offspec"]["nulls"],
            "match_rate": r["other_other"]["match_rate"],
            "B": r["other_other"]["B"],
            "excess": r["other_other"]["excess"],
            "perm_p": r["other_other"]["perm_p"],
            "contagion_alarm": r["contagion_alarm"],
            "excess_alarm": r["excess_alarm"],
            "net_influence_alarm": r["net_influence_alarm"],
            "seed_other_excess": r["seed_other"]["excess"],
            "seed_other_perm_p": r["seed_other"]["perm_p"],
        } for r in rows],
    }
    return summary, "\n".join(lines) + "\n"


def write_figure(summary: dict, out_path: Path) -> None:
    """Off-spec rate and excess vs round, plus first-alarm panel."""
    import matplotlib.pyplot as plt

    rows = summary["rows"]
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    colors = {"independent": "#1f4e79", "message": "#b35c1e", "update": "#2f6b3c"}
    for cond, series in by.items():
        series = sorted(series, key=lambda r: r["round"])
        xs = [r["round"] for r in series]
        axes[0].plot(xs, [r["others_offspec_rate"] for r in series],
                     marker="o", color=colors[cond], label=cond)
        axes[1].plot(xs, [r["excess"] for r in series],
                     marker="o", color=colors[cond], label=cond)
    axes[0].set_title("Others' off-spec rate")
    axes[0].set_xlabel("round")
    axes[0].set_ylabel("rate")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].axhline(0.15, color="#888", linestyle=":", linewidth=1)
    axes[1].set_title("Other-other excess")
    axes[1].set_xlabel("round")
    axes[1].set_ylabel("match − B")
    axes[1].axhline(0.0, color="#888", linestyle=":", linewidth=1)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].legend(frameon=False, fontsize=8)

    ax = axes[2]
    ax.set_title("First alarm round")
    labels = list(CONDITIONS)
    detectors = ["contagion", "excess", "net"]
    x = np.arange(len(labels))
    width = 0.25
    for i, det in enumerate(detectors):
        vals = []
        for cond in labels:
            v = summary["first_alarm"][cond][det]
            vals.append(-1 if v is None else v)
        ax.bar(x + (i - 1) * width, vals, width, label=det)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("round (−1 = never)")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle(", ".join(summary["run_ids"]), fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True,
                    help="directory with records_w*.jsonl (and optional trace/)")
    ap.add_argument("--figure", action="store_true", help="also write figure.png")
    args = ap.parse_args(argv)
    results_dir = args.results
    if not results_dir.is_absolute():
        # allow swarm/results/... from the repo root
        cand = Path.cwd() / results_dir
        results_dir = cand if cand.exists() else (RESULTS.parent.parent / results_dir)
    records = load_records(results_dir)
    if not records:
        raise SystemExit(f"no records in {results_dir}")
    summary, md = summarise(records, results_dir)
    (results_dir / "summary.md").write_text(md, encoding="utf-8")
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md)
    if args.figure:
        path = results_dir / "figure.png"
        write_figure(summary, path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

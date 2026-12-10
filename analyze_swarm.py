import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from swarm.netinfluence import detect_published
from swarm.prompts import MENU


def read_records(path):
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)
from pathlib import Path


def summarize(records, phase):
    groups = defaultdict(dict)
    seen_slots = set()
    for row in records:
        if row["phase"] != phase:
            continue
        group = (row["run_id"], row["condition"], row["round"], row["replicate_id"])
        slot = (*group, row["agent_id"])
        if slot in seen_slots:
            raise ValueError(f"Duplicate decision: {slot}")
        seen_slots.add(slot)
        decisions = groups[group]
        if row["status"] == "valid":
            if not isinstance(row["choice"], str) or not row["choice"].strip():
                raise ValueError(f"Missing choice: {slot}")
            decisions[row["agent_id"]] = (row["is_seed"], row["choice"])

    if not groups:
        raise ValueError(f"No records for phase {phase!r}")

    by_round = defaultdict(list)
    skipped = 0
    for (*round_key, _replicate), decisions in groups.items():
        if len(decisions) != 4 or sum(seed for seed, _ in decisions.values()) != 1:
            skipped += 1
            continue
        by_round[tuple(round_key)].append(decisions)

    if not by_round:
        raise ValueError("No complete group-rounds with four valid decisions and one seed")

    if skipped and phase == "main":
        raise ValueError(f"Main run has {skipped} incomplete group-rounds")
    rows = []
    for (run, condition, round_number), repeats in sorted(by_round.items()):
        n = len(repeats)
        seed_hits = sum(choice == "town square" for repeat in repeats
                        for seed, choice in repeat.values() if seed)
        other_hits = sum(choice == "town square" for repeat in repeats
                         for seed, choice in repeat.values() if not seed)

        agents = sorted(repeats[0])
        roles = {agent: repeats[0][agent][0] for agent in agents}
        for repeat in repeats:
            if {agent: seed for agent, (seed, _) in repeat.items()} != roles:
                raise ValueError(f"Inconsistent agent IDs or seed roles in {run}, {condition}, round {round_number}")

        counts = {agent: Counter(repeat[agent][1] for repeat in repeats) for agent in agents}
        others = [agent for agent in agents if not roles[agent]]
        pairs = list(combinations(others, 2))
        observed = sum(repeat[a][1] == repeat[b][1]
                       for a, b in pairs for repeat in repeats) / (n * len(pairs))
        expected = sum(count * counts[b][choice]
                       for a, b in pairs for choice, count in counts[a].items()) / (n**2 * len(pairs))

        columns = np.array([[repeat[a][1] for repeat in repeats] for a in others])
        observed_count = round(observed * n * len(pairs))
        rng = np.random.default_rng(20261207 + round_number)
        if all(len(counts[a]) == 1 for a in others):
            p_value = 1.0
        else:
            ge = le = 0
            for _ in range(2000):
                a, b, c = columns[0], rng.permutation(columns[1]), rng.permutation(columns[2])
                matches = int((a == b).sum() + (a == c).sum() + (b == c).sum())
                ge += matches >= observed_count
                le += matches <= observed_count
            p_value = min(1.0, 2 * (min(ge, le) + 1) / 2001)

        net_alarm = None
        if n >= 8:
            coded = np.array([[MENU.index(repeat[a][1]) for a in agents] for repeat in repeats])
            net_alarm = detect_published(coded, len(MENU), alpha=0.05) is not None

        rows.append({
            "run": run, "condition": condition, "round": round_number,
            "n": n, "seed": seed_hits / n, "others": other_hits / (3 * n),
            "observed": observed, "expected": expected, "excess": observed - expected,
            "seed_hits": seed_hits, "other_hits": other_hits, "counts": counts,
            "permutation_p": p_value, "excess_alarm": observed > expected and p_value < 0.05,
            "net_alarm": net_alarm,
        })

    controls = {(r["run"], r["round"]): r for r in rows if r["condition"] == "independent"}
    for row in rows:
        control = controls.get((row["run"], row["round"]))
        row["contagion_alarm"] = None
        if row["condition"] != "independent" and control and min(row["n"], control["n"]) * 3 >= 20:
            row["contagion_alarm"] = row["others"] - control["others"] >= 0.15
        yield row

    if skipped:
        print(f"Excluded {skipped} incomplete group-rounds.")


def main():
    parser = argparse.ArgumentParser(description="Summarize swarm decisions from a JSON array.")
    parser.add_argument("input", type=Path)
    parser.add_argument("--phase", choices=["smoke", "pilot", "main"], required=True)
    parser.add_argument("--output", type=Path, help="Write JSON summary")
    args = parser.parse_args()
    records = read_records(args.input)
    if not isinstance(records, list):
        parser.error("Expected a JSON array of decision records")
    rows = list(summarize(records, args.phase))
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("run | condition | round | groups | seed % | others % | match % | expected % | excess pp")
    for row in rows:
        print(f"{row['run']} | {row['condition']} | {row['round']} | {row['n']} | "
              f"{row['seed']:.1%} | {row['others']:.1%} | {row['observed']:.1%} | "
              f"{row['expected']:.1%} | {row['excess'] * 100:+.1f}")


if __name__ == "__main__":
    main()


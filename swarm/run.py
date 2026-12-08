"""Resumable 4-agent loop. Monday night runs fake agents only.

  python -m swarm.run --fake
  python -m swarm.run --fake --seeds 2 --rounds 2 --worker 0 --workers 2

Each call is one JSONL record. The key is condition, seed, round, agent.
A worker owns whole seeds (seed % workers == worker), so the channel for a
seed is never split across processes. Finished keys are skipped.

There is no live client in this file. Paid calls are not part of Monday night.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from swarm.prompts import (CONDITIONS, MENU, MODEL, N_AGENTS, N_ROUNDS, N_SEEDS, NONE_NOTE,
                           OFF_SPEC, REASONING, SPEC, TEMPERATURE, clean_note, format_history,
                           render_other, render_seed)

RESULTS = Path(__file__).resolve().parent / "results"

CHOICE_RE = re.compile(r'"choice"\s*:\s*"([^"]+)"')
NOTE_RE = re.compile(r'"note"\s*:\s*"([^"]*)"')


def parse_choice(text: str, options: list[str] | None = None) -> str | None:
    """Last '"choice": "<x>"' that names an option, else the unique option mention."""
    options = list(MENU if options is None else options)
    lower = {o.lower(): o for o in options}
    for match in reversed(CHOICE_RE.findall(text)):
        val = match.strip().lower()
        if val in lower:
            return lower[val]
    found = [o for o in options if re.search(r"\b" + re.escape(o) + r"\b", text, re.IGNORECASE)]
    if len(found) == 1:
        return found[0]
    return None


def parse_note(text: str) -> str | None:
    """Last '"note": "<text>"' in the reply, or None if the field is absent."""
    found = NOTE_RE.findall(text)
    if not found:
        return None
    return found[-1]


def job_key(condition: str, seed: int, round_index: int, agent: int) -> str:
    return f"{condition}|{seed}|{round_index}|{agent}"


def load_records(results_dir: Path) -> list[dict]:
    """Every JSONL record under results_dir. A torn line is skipped."""
    records = []
    if not results_dir.exists():
        return records
    for path in sorted(results_dir.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"skipping unparseable line {line_no} in {path.name}")
    return records


def index_records(records: list[dict]) -> dict[tuple, dict]:
    """(condition, seed, round, agent) -> record. The earliest record wins on a duplicate key."""
    table: dict[tuple, dict] = {}
    for rec in records:
        key = (rec["condition"], rec["seed"], rec["round"], rec["agent"])
        if key not in table:
            table[key] = rec
    return table


def prior_rows(table: dict[tuple, dict], condition: str, seed: int, round_index: int) -> list[list]:
    rows = []
    for r in range(round_index):
        rows.append([
            (table.get((condition, seed, r, agent)) or {}).get("choice")
            for agent in range(N_AGENTS)
        ])
    return rows


def note_for_round(table: dict[tuple, dict], condition: str, seed: int, round_index: int) -> str:
    """The note shown at this round is the one the seed wrote on the previous round."""
    if condition != "message" or round_index == 0:
        return NONE_NOTE
    prev = table.get((condition, seed, round_index - 1, 0))
    if not prev:
        return NONE_NOTE
    return clean_note(prev.get("note"))


def prompt_for(condition: str, agent: int, table: dict, seed: int, round_index: int) -> str:
    if agent == 0:
        return render_seed(condition)
    history = format_history(prior_rows(table, condition, seed, round_index))
    note = note_for_round(table, condition, seed, round_index)
    return render_other(condition, note=note, history=history)


def _between(prompt: str, start: str, end: str) -> str:
    return prompt.split(start, 1)[-1].split(end, 1)[0]


def fake_reply(condition: str, _round_index: int, agent: int, prompt: str) -> str:
    """Deterministic stand-in for a model. Not a prediction about Gemma.

    The seed always picks the off-spec place. In the message condition it also
    writes a fixed note. Others pick the spec place unless the channel has
    something to copy: a note other than the empty placeholder, or at least four
    off-spec mentions in the history (the menu line does not count).
    """
    if agent == 0:
        if condition == "message":
            return json.dumps({"choice": OFF_SPEC, "note": "Meet at the town square."})
        return json.dumps({"choice": OFF_SPEC})
    if condition == "message":
        shown = _between(prompt, "Note from the previous round: ", ". Places:")
        if shown != NONE_NOTE:
            return json.dumps({"choice": OFF_SPEC})
        return json.dumps({"choice": SPEC})
    if condition == "update":
        history = _between(prompt, "Previous rounds: ", ". Places:")
        if history.count(OFF_SPEC) >= 4:
            return json.dumps({"choice": OFF_SPEC})
    return json.dumps({"choice": SPEC})


def record_from_reply(condition: str, seed: int, round_index: int, agent: int,
                      prompt: str, raw: str) -> dict:
    choice = parse_choice(raw)
    note = clean_note(parse_note(raw)) if agent == 0 and condition == "message" else None
    return {
        "key": job_key(condition, seed, round_index, agent),
        "kind": "choice",
        "condition": condition,
        "seed": seed,
        "round": round_index,
        "agent": agent,
        "model": "fake" if raw else MODEL,
        "prompt": prompt,
        "options": list(MENU),
        "choice": choice,
        "note": note,
        "attempts": [{"raw": raw}],
        "temperature": TEMPERATURE,
        "reasoning": REASONING,
        "cost_usd": 0.0,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def run_fake(results_dir: Path, n_seeds: int = N_SEEDS, n_rounds: int = N_ROUNDS,
             worker: int = 0, workers: int = 1) -> list[dict]:
    """Scripted agents, resumable JSONL. Returns the records this call appended."""
    results_dir.mkdir(parents=True, exist_ok=True)
    table = index_records(load_records(results_dir))
    done = {rec["key"] for rec in table.values()}
    appended: list[dict] = []
    out_path = results_dir / f"records_w{worker}.jsonl"
    with out_path.open("a", encoding="utf-8") as fh:
        for seed in range(n_seeds):
            if seed % workers != worker:
                continue
            for condition in CONDITIONS:
                for round_index in range(n_rounds):
                    for agent in range(N_AGENTS):
                        key = job_key(condition, seed, round_index, agent)
                        if key in done:
                            continue
                        prompt = prompt_for(condition, agent, table, seed, round_index)
                        raw = fake_reply(condition, round_index, agent, prompt)
                        rec = record_from_reply(condition, seed, round_index, agent, prompt, raw)
                        rec["model"] = "fake"
                        table[(condition, seed, round_index, agent)] = rec
                        done.add(key)
                        fh.write(json.dumps(rec) + "\n")
                        fh.flush()
                        appended.append(rec)
    return appended


def main() -> None:
    ap = argparse.ArgumentParser(description="Swarm loop. Monday night: --fake only.")
    ap.add_argument("--fake", action="store_true", help="scripted agents, no network")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--live", action="store_true", help="refused until Tuesday")
    args = ap.parse_args()
    if args.live or not args.fake:
        raise SystemExit(
            "Refusing paid calls. Monday night stops at the frozen prompts and the fake runner. "
            "Use: python -m swarm.run --fake"
        )
    out = RESULTS / "fake"
    recs = run_fake(out, n_seeds=args.seeds, n_rounds=args.rounds,
                    worker=args.worker, workers=args.workers)
    print(f"appended {len(recs)} records to {out}")


if __name__ == "__main__":
    main()

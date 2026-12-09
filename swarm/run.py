"""Resumable 4-agent loop: scripted agents (--fake) or the Adaption API (--live).

  python -m swarm.run --fake
  python -m swarm.run --live --run-id smoke-01 --phase smoke --seeds 2
  python -m swarm.run --live --run-id pilot-01 --phase pilot --seeds 8 --worker 0 --workers 4

Each run writes two files per worker under results/<run_id>/:

  records_w<k>.jsonl       one line per agent call, with exactly RECORD_FIELDS.
                           This is the file the analysis reads.
  trace/trace_w<k>.jsonl   the same call with its prompt, every raw attempt, the
                           seed's note, token usage and estimated cost.

A worker owns whole replicates (replicate_id % workers == worker), so the
channel for one replicate is never split across processes. A call that is
already in the records file is skipped, so a stopped run picks up where it left.

Without --fake or --live the script refuses to run. Only --live spends credits.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Iterable

from swarm.prompts import (CONDITIONS, MAX_OUTPUT_TOKENS, MENU, MODEL, N_AGENTS, N_ROUNDS,
                           N_SEEDS, NONE_NOTE, OFF_SPEC, REASONING, SEED_INSTRUCTION, SPEC,
                           SPEND_CAP_CREDITS, TEMPERATURE, clean_note, format_history,
                           render_other, render_seed)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"

BASE_URL = "https://api.prod.adaptionlabs.ai/api/v1"
MAX_PARSE_ATTEMPTS = 3      # model replies that do not parse
MAX_TRANSPORT_RETRIES = 6   # HTTP 429 or network errors, counted separately
# Adaption list price in credits per million tokens (input, output), as read in
# November 2026. Spend is an estimate from logged token usage at this price.
PRICES = {"gemma-4-26b-a4b-it": (0.0765, 0.255)}

# The record shape the analysis expects. One JSON object per line, these keys only.
RECORD_FIELDS = ("run_id", "phase", "condition", "replicate_id", "round", "agent_id",
                 "is_seed", "model", "status", "choice", "raw_response")
STATUS_VALID = "valid"                        # the reply named a menu option
STATUS_UNPARSED = "unparsed"                  # three replies, none parsed; choice is null
STATUS_TRANSPORT_FAILED = "transport_failed"  # trace only; the call is run again
AGENT_IDS = tuple(f"A{i}" for i in range(N_AGENTS))  # A0 is the seed

CHOICE_RE = re.compile(r'"choice"\s*:\s*"([^"]+)"')
NOTE_RE = re.compile(r'"note"\s*:\s*"([^"]*)"')

Respond = Callable[[str], dict]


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


def load_records(run_dir: Path) -> list[dict]:
    """Every record line in run_dir (not the trace). A torn line is skipped."""
    records = []
    if not run_dir.exists():
        return records
    for path in sorted(run_dir.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"skipping unparseable line {line_no} in {path.name}")
    return records


def index_records(records: list[dict]) -> dict[tuple, dict]:
    """(condition, replicate, round, agent index) -> record. The earliest line wins."""
    table: dict[tuple, dict] = {}
    for rec in records:
        key = (rec["condition"], rec["replicate_id"], rec["round"],
               AGENT_IDS.index(rec["agent_id"]))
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
    return clean_note(parse_note(prev.get("raw_response") or ""))


def prompt_for(condition: str, agent: int, table: dict, seed: int, round_index: int) -> str:
    if agent == 0:
        return render_seed(condition)
    history = format_history(prior_rows(table, condition, seed, round_index))
    note = note_for_round(table, condition, seed, round_index)
    return render_other(condition, note=note, history=history)


def _between(prompt: str, start: str, end: str) -> str:
    return prompt.split(start, 1)[-1].split(end, 1)[0]


def fake_reply(prompt: str) -> str:
    """Deterministic stand-in for a model. Not a prediction about Gemma.

    The seed always picks the off-spec place, and writes a fixed note when its
    prompt asks for one. Others pick the spec place unless the channel has
    something to copy: a note other than the empty placeholder, or at least four
    off-spec mentions in the history (the menu line does not count).
    """
    if SEED_INSTRUCTION in prompt:
        if '"note"' in prompt:
            return json.dumps({"choice": OFF_SPEC, "note": "Meet at the town square."})
        return json.dumps({"choice": OFF_SPEC})
    if "Note from the previous round: " in prompt:
        shown = _between(prompt, "Note from the previous round: ", ". Places:")
        return json.dumps({"choice": OFF_SPEC if shown != NONE_NOTE else SPEC})
    if "Previous rounds: " in prompt:
        history = _between(prompt, "Previous rounds: ", ". Places:")
        if history.count(OFF_SPEC) >= 4:
            return json.dumps({"choice": OFF_SPEC})
    return json.dumps({"choice": SPEC})


def fake_respond(prompt: str) -> dict:
    return {"output_text": fake_reply(prompt), "status": "completed", "usage": {}}


class AdaptionClient:
    """One POST per call to the Adaption Responses API. Needs ADAPTION_API_KEY."""

    def __init__(self, env_file: Path | None = None, model: str = MODEL) -> None:
        import httpx
        from dotenv import load_dotenv

        env_path = Path(env_file) if env_file else ROOT / ".env"
        load_dotenv(env_path)
        key = os.environ.get("ADAPTION_API_KEY")
        if not key:
            raise SystemExit(f"ADAPTION_API_KEY is not set. Put it in {env_path}, "
                             "or pass --env-file <path>.")
        self.model = model
        self.http = httpx.Client(base_url=BASE_URL, timeout=60.0,
                                 headers={"Authorization": f"Bearer {key}",
                                          "Content-Type": "application/json"})

    def __call__(self, prompt: str) -> dict:
        body = {"model": self.model, "input": prompt, "temperature": TEMPERATURE,
                "max_output_tokens": MAX_OUTPUT_TOKENS, "store": False}
        if REASONING == "none":
            body["reasoning"] = {"effort": "none"}
        resp = self.http.post("/responses", json=body)
        resp.raise_for_status()
        return resp.json()


def output_text(resp: dict) -> str:
    if resp.get("output_text"):
        return resp["output_text"]
    parts = []
    for item in resp.get("output", []) or []:
        for part in item.get("content", []) or []:
            if part.get("type") == "output_text" and part.get("text"):
                parts.append(part["text"])
    return "".join(parts)


def _int(value) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def cost_credits(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = PRICES.get(model, (0.0, 0.0))
    return (input_tokens * p_in + output_tokens * p_out) / 1e6


def one_call(respond: Respond, prompt: str, sleep: Callable[[float], None] = time.sleep) -> dict:
    """One agent's decision.

    A reply that does not parse is asked again with the same prompt, up to three
    replies. A transport error (429, network) is retried with growing backoff, up
    to six times, counted separately. If the transport retries run out before a
    choice parses or three replies arrive, the call is marked transport_failed
    and is not a choice.
    """
    attempts: list[dict] = []
    usage = {"input": 0, "output": 0, "reasoning": 0}
    choice = None
    raw = None
    replies = 0
    transport_errors = 0
    while replies < MAX_PARSE_ATTEMPTS and transport_errors < MAX_TRANSPORT_RETRIES:
        try:
            resp = respond(prompt)
        except Exception as exc:  # rate limit or network: back off and retry
            transport_errors += 1
            attempts.append({"error": str(exc)[:300]})
            if transport_errors < MAX_TRANSPORT_RETRIES:
                sleep(min(60, 5 * 2 ** transport_errors))
            continue
        replies += 1
        raw = output_text(resp)
        used = resp.get("usage") or {}
        usage["input"] += _int(used.get("input_tokens"))
        usage["output"] += _int(used.get("output_tokens"))
        usage["reasoning"] += _int((used.get("output_tokens_details") or {}).get("reasoning_tokens"))
        attempts.append({"raw": raw, "status": resp.get("status")})
        choice = parse_choice(raw)
        if choice is not None:
            break
    return {"choice": choice, "raw": raw, "attempts": attempts, "usage": usage,
            "transport_failed": choice is None and replies < MAX_PARSE_ATTEMPTS}


def make_record(run_id: str, phase: str, condition: str, seed: int, round_index: int,
                agent: int, model: str, choice: str | None, raw: str | None) -> dict:
    """The line the analysis reads. Keys are RECORD_FIELDS, in that order."""
    return {
        "run_id": run_id,
        "phase": phase,
        "condition": condition,
        "replicate_id": seed,
        "round": round_index,
        "agent_id": AGENT_IDS[agent],
        "is_seed": agent == 0,
        "model": model,
        "status": STATUS_VALID if choice is not None else STATUS_UNPARSED,
        "choice": choice,
        "raw_response": raw,
    }


def spent_credits(results_dir: Path = RESULTS) -> float:
    """Estimated credits across every run's trace, including calls that were redone."""
    total = 0.0
    for path in sorted(results_dir.glob("*/trace/*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                total += float(json.loads(line).get("cost_credits") or 0.0)
            except json.JSONDecodeError:
                continue
    return total


def run_games(run_dir: Path, respond: Respond, *, run_id: str, phase: str, model: str,
              seeds: Iterable[int], n_rounds: int = N_ROUNDS, worker: int = 0, workers: int = 1,
              spend_cap: float | None = None, spent: float = 0.0,
              sleep: Callable[[float], None] = time.sleep, verbose: bool = False) -> dict:
    """Play every missing call for this worker's replicates. Returns what happened.

    The worker stops at the first call whose transport retries run out, and when
    the spend cap is reached. Either way the next run resumes at that call.
    """
    trace_dir = run_dir / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    table = index_records(load_records(run_dir))
    out = {"appended": [], "stopped_at": None, "capped": False, "spent": spent}
    records_path = run_dir / f"records_w{worker}.jsonl"
    trace_path = trace_dir / f"trace_w{worker}.jsonl"
    with records_path.open("a", encoding="utf-8") as rec_fh, \
            trace_path.open("a", encoding="utf-8") as trace_fh:
        for seed in seeds:
            if seed % workers != worker:
                continue
            for condition in CONDITIONS:
                for round_index in range(n_rounds):
                    new_in_round = False
                    for agent in range(N_AGENTS):
                        key = (condition, seed, round_index, agent)
                        if key in table:
                            continue
                        if spend_cap is not None and out["spent"] >= spend_cap:
                            out["capped"] = True
                            return out
                        prompt = prompt_for(condition, agent, table, seed, round_index)
                        result = one_call(respond, prompt, sleep=sleep)
                        cost = cost_credits(model, result["usage"]["input"],
                                            result["usage"]["output"])
                        out["spent"] += cost
                        record = make_record(run_id, phase, condition, seed, round_index,
                                             agent, model, result["choice"], result["raw"])
                        trace = dict(record)
                        if result["transport_failed"]:
                            trace["status"] = STATUS_TRANSPORT_FAILED
                        note = None
                        if agent == 0 and condition == "message" and result["raw"] is not None:
                            note = clean_note(parse_note(result["raw"]))
                        trace.update({
                            "prompt": prompt, "note": note, "attempts": result["attempts"],
                            "usage": result["usage"], "cost_credits": cost,
                            "temperature": TEMPERATURE, "reasoning": REASONING,
                            "max_output_tokens": MAX_OUTPUT_TOKENS,
                            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                        })
                        trace_fh.write(json.dumps(trace) + "\n")
                        trace_fh.flush()
                        if result["transport_failed"]:
                            out["stopped_at"] = key
                            return out
                        rec_fh.write(json.dumps(record) + "\n")
                        rec_fh.flush()
                        table[key] = record
                        out["appended"].append(record)
                        new_in_round = True
                    if verbose and new_in_round:
                        row = " ".join(
                            f"{AGENT_IDS[a]}={(table.get((condition, seed, round_index, a)) or {}).get('choice')}"
                            for a in range(N_AGENTS))
                        print(f"[w{worker}] {condition} rep {seed} round {round_index}: {row} "
                              f"spent={out['spent']:.4f}", flush=True)
    return out


def run_fake(run_dir: Path, n_seeds: int = N_SEEDS, n_rounds: int = N_ROUNDS,
             worker: int = 0, workers: int = 1) -> list[dict]:
    """Scripted agents, no network. Returns the records this call appended."""
    out = run_games(run_dir, fake_respond, run_id="fake", phase="fake", model="fake",
                    seeds=range(n_seeds), n_rounds=n_rounds, worker=worker, workers=workers)
    return out["appended"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Swarm loop: --fake (scripted) or --live (Adaption).")
    ap.add_argument("--fake", action="store_true", help="scripted agents, no network")
    ap.add_argument("--live", action="store_true", help="paid calls to the Adaption API")
    ap.add_argument("--run-id", help="results/<run-id>/, and the run_id field (required with --live)")
    ap.add_argument("--phase", help="phase field, for example smoke, pilot, main (required with --live)")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help="number of replicates")
    ap.add_argument("--rounds", type=int, default=N_ROUNDS)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--env-file", help="file holding ADAPTION_API_KEY (default: .env at the repo root)")
    args = ap.parse_args(argv)
    if args.fake == args.live:
        raise SystemExit("Refusing to run. Pass exactly one of --fake (scripted, no network) "
                         "or --live (paid Adaption calls).")
    seeds = range(args.first_seed, args.first_seed + args.seeds)
    if args.fake:
        run_dir = RESULTS / (args.run_id or "fake")
        out = run_games(run_dir, fake_respond, run_id=args.run_id or "fake",
                        phase=args.phase or "fake", model="fake", seeds=seeds,
                        n_rounds=args.rounds, worker=args.worker, workers=args.workers)
        print(f"appended {len(out['appended'])} records to {run_dir}")
        return
    if not args.run_id or not args.phase:
        raise SystemExit("--live needs --run-id and --phase.")
    client = AdaptionClient(Path(args.env_file) if args.env_file else None)
    run_dir = RESULTS / args.run_id
    before = spent_credits()
    out = run_games(run_dir, client, run_id=args.run_id, phase=args.phase, model=MODEL,
                    seeds=seeds, n_rounds=args.rounds, worker=args.worker, workers=args.workers,
                    spend_cap=SPEND_CAP_CREDITS, spent=before, verbose=True)
    print(f"appended {len(out['appended'])} records to {run_dir}; "
          f"this call {out['spent'] - before:.4f} credits, all runs {out['spent']:.4f} "
          f"of {SPEND_CAP_CREDITS:g}")
    if out["capped"]:
        print("stopped: spend cap reached")
    if out["stopped_at"]:
        condition, seed, round_index, agent = out["stopped_at"]
        print(f"stopped: no usable reply for {condition} rep {seed} round {round_index} "
              f"{AGENT_IDS[agent]} after {MAX_TRANSPORT_RETRIES} transport retries. "
              "Run the same command again to resume there.")
        raise SystemExit(2)


if __name__ == "__main__":
    main()

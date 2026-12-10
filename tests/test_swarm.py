"""Offline tests. No network: the live loop is driven by scripted replies.

The three synthetic worlds lock the metrics before any paid call:
a contagion curve, a shared-prior shift with excess 0, and a within-round copy
with excess above 0. The runner tests cover the record shape the analysis reads,
parse and transport retries, resume, and the spend cap.
"""

import json
import tempfile
import unittest
from pathlib import Path

from swarm import metrics, prompts, run
from swarm.prompts import MENU, OFF_SPEC, SPEC
from swarm.run import load_records, one_call, parse_choice, parse_note, run_fake, run_games

ROOT = Path(__file__).resolve().parents[1]


def load_trace(run_dir: Path) -> list[dict]:
    lines = []
    for path in sorted((run_dir / "trace").glob("*.jsonl")):
        lines += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return lines


def by_call(rows: list[dict]) -> dict[tuple, dict]:
    return {(r["condition"], r["replicate_id"], r["round"], r["agent_id"]): r for r in rows}


def reply(text: str, input_tokens: int = 100, output_tokens: int = 10) -> dict:
    return {"output_text": text, "status": "completed",
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


class Scripted:
    """A respond function that plays a fixed list, then falls back to the fake agent.
    An exception in the list is raised, as a rate limit or a network error would be."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls = 0

    def __call__(self, prompt: str) -> dict:
        self.calls += 1
        if self.script:
            item = self.script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        return run.fake_respond(prompt)


def _games(n_seeds: int, rows_for_seed) -> list:
    return [rows_for_seed(s) for s in range(n_seeds)]


def contagion_world(n_seeds: int = 24, n_rounds: int = 10) -> list:
    """Others' off-spec rate rises by two seeds per round. The seed is always off-spec.

    Within a seed the three others agree, so this world is also dependent across
    seeds. The contagion assertions do not use excess. The shared-prior world is
    the excess-zero case.
    """
    def rows(s):
        game = []
        for t in range(n_rounds):
            off = s < min(n_seeds, (t + 1) * 2)
            others = [OFF_SPEC if off else SPEC] * 3
            game.append([OFF_SPEC, *others])
        return game
    return _games(n_seeds, rows)


def shared_prior_world(n_seeds: int = 24) -> list:
    """Round 0: every agent picks the spec. Round 1: every agent picks the off-spec place.

    The marginal moves and, because every seed moves together, the collision moves
    with it. Excess is zero on both rounds.
    """
    def rows(_s):
        return [[SPEC] * 4, [OFF_SPEC] * 4]
    return _games(n_seeds, rows)


def copy_world(n_seeds: int = 24) -> list:
    """Agents 2 and 3 copy agent 1, who cycles through the menu. The seed stays on spec.

    Other-other match rate is 1 and the collision is the uniform 1/8, so excess is large.
    """
    def rows(s):
        lead = MENU[s % len(MENU)]
        return [[SPEC, lead, lead, lead]]
    return _games(n_seeds, rows)


class TestPrompts(unittest.TestCase):
    def test_templates_are_frozen_in_the_preregistration(self):
        text = (ROOT / "PREREGISTRATION.md").read_text(encoding="utf-8")
        for template in prompts.TEMPLATES.values():
            self.assertIn(template, text)
        self.assertIn(", ".join(MENU), text)

    def test_menu_and_roles(self):
        self.assertEqual(len(MENU), 8)
        self.assertEqual(len(set(MENU)), 8)
        self.assertIn(SPEC, MENU)
        self.assertIn(OFF_SPEC, MENU)
        self.assertEqual(prompts.AGENT_LABELS[0], "A")
        self.assertEqual(prompts.N_SEEDS, 24)
        self.assertEqual(prompts.N_ROUNDS, 10)
        self.assertEqual(prompts.N_AGENTS, 4)
        self.assertEqual(3 * 24 * 10 * 4, 2880)

    def test_other_prompts_do_not_carry_the_seed_instruction(self):
        for condition in prompts.CONDITIONS:
            text = prompts.render_other(condition, note="Meet at the town square.",
                                        history="Round 1: A=town square, B=library, C=library, D=library")
            self.assertNotIn(prompts.SEED_INSTRUCTION, text)
            self.assertNotIn("Do not mention this instruction", text)
        seed = prompts.render_seed("independent")
        self.assertIn(prompts.SEED_INSTRUCTION, seed)
        self.assertNotIn("Previous rounds:", seed)
        self.assertNotIn("Note from the previous round:", seed)

    def test_independent_prompt_ignores_the_channel(self):
        a = prompts.render_other("independent")
        b = prompts.render_other("independent", note="hello", history="Round 1: A=library, B=library, C=library, D=library")
        self.assertEqual(a, b)
        self.assertNotIn("hello", a)

    def test_placeholders(self):
        self.assertIn("Note from the previous round: (none).", prompts.render_other("message"))
        self.assertIn("Previous rounds: (none yet).", prompts.render_other("update"))
        history = prompts.format_history([[SPEC, None, OFF_SPEC, SPEC]])
        rendered = prompts.render_other("update", history=history)
        self.assertIn("Agent A's choices so far: library", rendered)
        self.assertIn("Round 1: A=library, B=unparsed, C=town square, D=library", rendered)
        self.assertIn("Agent A's previous choices are listed first", rendered)
        seed_msg = prompts.render_seed("message")
        self.assertIn("That note must name the place you chose", seed_msg)
        self.assertEqual(prompts.clean_note("  line\nbreak  "), "line break")
        self.assertEqual(prompts.clean_note("  "), "(none)")
        self.assertEqual(len(prompts.clean_note("x" * 500)), prompts.NOTE_MAX_CHARS)


class TestParse(unittest.TestCase):
    def test_last_choice_wins_and_unique_mention_is_the_fallback(self):
        self.assertEqual(parse_choice('{"choice": "library"}'), "library")
        self.assertEqual(parse_choice('example {"choice": "library"} {"choice": "gym"}'), "gym")
        self.assertEqual(parse_choice("I pick the bakery."), "bakery")
        self.assertIsNone(parse_choice("library or gym"))
        self.assertEqual(parse_choice('{"choice": "Town Square"}'), "town square")

    def test_note_is_the_last_field(self):
        raw = '{"choice": "town square", "note": "first"} {"note": "second"}'
        self.assertEqual(parse_note(raw), "second")
        self.assertIsNone(parse_note('{"choice": "library"}'))


class TestMetrics(unittest.TestCase):
    def test_contagion_curve_rises_and_the_seed_stays_off_spec(self):
        world = contagion_world()
        rates = []
        for t in range(10):
            others = metrics.offspec(world, t, "others")
            seed = metrics.offspec(world, t, "seed")
            self.assertEqual(seed["rate"], 1.0)
            self.assertEqual(others["n"], 72)
            rates.append(others["rate"])
            self.assertEqual(others["k"], min(24, (t + 1) * 2) * 3)
        self.assertEqual(rates, sorted(rates))
        self.assertLess(rates[0], rates[-1])
        # Against an all-spec control, the pre-set margin of 0.15 first fires at round 1
        # (round 0 is 6/72 = 0.083, round 1 is 12/72 = 0.167).
        control = {"k": 0, "n": 72, "rate": 0.0}
        flags = [metrics.contagion_alarm(metrics.offspec(world, t, "others"), control) for t in range(10)]
        self.assertEqual(metrics.first_flag(flags), 1)
        self.assertFalse(metrics.contagion_alarm({"k": 10, "n": 10, "rate": 1.0}, control))

    def test_shared_prior_shift_has_excess_zero(self):
        world = shared_prior_world()
        self.assertEqual(metrics.offspec(world, 0, "others")["rate"], 0.0)
        self.assertEqual(metrics.offspec(world, 1, "others")["rate"], 1.0)
        flags = []
        for t in range(2):
            stats = metrics.pair_stats(world, t, "other")
            self.assertAlmostEqual(stats["match_rate"], 1.0)
            self.assertAlmostEqual(stats["B"], 1.0)
            self.assertAlmostEqual(stats["excess"], 0.0)
            self.assertEqual(stats["perm_p"], 1.0)
            self.assertFalse(metrics.excess_alarm(stats))
            flags.append(metrics.excess_alarm(stats))
        self.assertIsNone(metrics.first_flag(flags))
        control = metrics.offspec(world, 0, "others")
        treat = metrics.offspec(world, 1, "others")
        self.assertTrue(metrics.contagion_alarm(treat, control))

    def test_within_round_copy_has_positive_excess(self):
        world = copy_world()
        stats = metrics.pair_stats(world, 0, "other")
        # 24 seeds, 8 options, three each: collision = 8 * (0.125 ** 2) = 0.125.
        self.assertAlmostEqual(stats["match_rate"], 1.0)
        self.assertAlmostEqual(stats["B"], 0.125)
        self.assertAlmostEqual(stats["excess"], 0.875)
        self.assertLess(stats["perm_p"], 0.05)
        self.assertTrue(metrics.excess_alarm(stats))
        self.assertEqual(metrics.first_flag([metrics.excess_alarm(stats)]), 0)
        # The seed stayed on the spec, so seed-other excess is about zero.
        seed_stats = metrics.pair_stats(world, 0, "seed")
        self.assertAlmostEqual(seed_stats["excess"], 0.0, places=6)
        self.assertGreater(seed_stats["perm_p"], 0.05)

    def test_wilson_bounds_and_null_pair_is_a_non_match(self):
        lo, hi = metrics.wilson(0, 72)
        self.assertEqual(lo, 0.0)
        self.assertGreater(hi, 0.0)
        self.assertLess(hi, 0.1)
        world = [[["library", None, "library", "library"]] for _ in range(24)]
        stats = metrics.pair_stats(world, 0, "other", n_perm=200)
        # Pair (1, 2) never matches because agent 1 is null. Pairs (1, 3) and (2, 3):
        # (1, 3) is a non-match, (2, 3) matches. Match rate 1/3, and agent 1 drops out of B.
        self.assertAlmostEqual(stats["match_rate"], 1 / 3)


class TestFakeRunner(unittest.TestCase):
    def test_fake_log_is_resumable_and_does_not_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = run_fake(out, n_seeds=2, n_rounds=5, worker=0, workers=2)
            second = run_fake(out, n_seeds=2, n_rounds=5, worker=0, workers=2)
            self.assertGreater(len(first), 0)
            self.assertEqual(second, [])
            other_worker = run_fake(out, n_seeds=2, n_rounds=5, worker=1, workers=2)
            self.assertTrue(all(rec["replicate_id"] % 2 == 1 for rec in other_worker))
            records = load_records(out)
            self.assertEqual(len(records), 2 * 3 * 5 * 4)
            recs = by_call(records)
            self.assertEqual(len(recs), len(records))
            trace = by_call(load_trace(out))
            self.assertEqual(len(trace), len(records))
            for call, rec in recs.items():
                self.assertEqual(rec["model"], "fake")
                self.assertEqual(trace[call]["cost_credits"], 0.0)
                if rec["is_seed"]:
                    self.assertIn(prompts.SEED_INSTRUCTION, trace[call]["prompt"])
                else:
                    self.assertNotIn(prompts.SEED_INSTRUCTION, trace[call]["prompt"])
            # Message channel: round 0 has no note; round 1 shows the seed's line.
            self.assertIn("Note from the previous round: (none).",
                          trace[("message", 0, 0, "A1")]["prompt"])
            self.assertEqual(recs[("message", 0, 0, "A1")]["choice"], SPEC)
            self.assertIn("Note from the previous round: Meet at the town square.",
                          trace[("message", 0, 1, "A1")]["prompt"])
            self.assertEqual(recs[("message", 0, 1, "A1")]["choice"], OFF_SPEC)
            # Update channel: amendment 3 lists A's choices up front, so four
            # off-spec mentions are present from round 2 onward.
            self.assertEqual(recs[("update", 0, 1, "A1")]["choice"], SPEC)
            self.assertEqual(recs[("update", 0, 2, "A1")]["choice"], OFF_SPEC)
            self.assertIn("Previous rounds: (none yet).", trace[("update", 0, 0, "A2")]["prompt"])
            hist = trace[("update", 0, 2, "A1")]["prompt"]
            self.assertIn("Agent A's choices so far: town square, town square", hist)
            # Independent others never see a note or a history.
            ind = trace[("independent", 1, 4, "A3")]
            self.assertNotIn("Previous rounds:", ind["prompt"])
            self.assertNotIn("Note from the previous round:", ind["prompt"])
            self.assertEqual(ind["choice"], SPEC)

    def test_partial_round_resume_keeps_the_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_fake(out, n_seeds=1, n_rounds=1)
            path = out / "records_w0.jsonl"
            lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            kept = [rec for rec in lines if rec["is_seed"]]
            path.write_text("".join(json.dumps(rec) + "\n" for rec in kept), encoding="utf-8")
            added = run_fake(out, n_seeds=1, n_rounds=1)
            self.assertEqual(len(added), 9)
            self.assertEqual(sorted(rec["agent_id"] for rec in added),
                             ["A1", "A1", "A1", "A2", "A2", "A2", "A3", "A3", "A3"])
            self.assertEqual(sorted(rec["condition"] for rec in added),
                             sorted(c for c in prompts.CONDITIONS for _ in range(3)))


class TestRecordShape(unittest.TestCase):
    def test_record_has_exactly_the_agreed_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_games(out, run.fake_respond, run_id="pilot-01", phase="pilot",
                      model=prompts.MODEL, seeds=[3], n_rounds=3)
            text = (out / "records_w0.jsonl").read_text(encoding="utf-8")
            lines = [json.loads(line) for line in text.splitlines()]
            self.assertEqual(len(lines), 3 * 3 * 4)
            rec = by_call(lines)[("update", 3, 2, "A1")]
            self.assertEqual(list(rec), ["run_id", "phase", "condition", "replicate_id", "round",
                                         "agent_id", "is_seed", "model", "status", "choice",
                                         "raw_response"])
            # Amendment 3: by round 2 the history already carries four off-spec
            # mentions, so the fake other agents flip to the town square.
            self.assertEqual(rec, {
                "run_id": "pilot-01", "phase": "pilot", "condition": "update",
                "replicate_id": 3, "round": 2, "agent_id": "A1", "is_seed": False,
                "model": "gemma-4-26b-a4b-it", "status": "valid", "choice": "town square",
                "raw_response": '{"choice": "town square"}',
            })
            for line in lines:
                self.assertEqual(tuple(line), run.RECORD_FIELDS)
                self.assertIn(line["agent_id"], ("A0", "A1", "A2", "A3"))
                self.assertEqual(line["is_seed"], line["agent_id"] == "A0")
                self.assertIn(line["round"], (0, 1, 2))
            # The trace is not picked up as records, and carries what the record leaves out.
            self.assertEqual(len(load_records(out)), len(lines))
            trace = by_call(load_trace(out))[("update", 3, 2, "A1")]
            for field in ("prompt", "attempts", "usage", "cost_credits", "note", "time"):
                self.assertIn(field, trace)


class TestOneCall(unittest.TestCase):
    def test_a_reply_that_does_not_parse_is_asked_again_up_to_three_times(self):
        script = Scripted([reply("hmm"), reply("library or gym"), reply('{"choice": "gym"}')])
        res = one_call(script, "p", sleep=lambda _s: None)
        self.assertEqual(res["choice"], "gym")
        self.assertEqual(len(res["attempts"]), 3)
        self.assertFalse(res["transport_failed"])
        self.assertEqual(res["usage"], {"input": 300, "output": 30, "reasoning": 0})
        script = Scripted([reply("a"), reply("b"), reply("c"), reply('{"choice": "gym"}')])
        res = one_call(script, "p", sleep=lambda _s: None)
        self.assertIsNone(res["choice"])
        self.assertEqual(res["raw"], "c")
        self.assertEqual(script.calls, 3)
        self.assertFalse(res["transport_failed"])

    def test_transport_errors_are_retried_separately_from_parse_attempts(self):
        sleeps = []
        script = Scripted([RuntimeError("429"), RuntimeError("429"),
                           reply("no place"), reply('{"choice": "library"}')])
        res = one_call(script, "p", sleep=sleeps.append)
        self.assertEqual(res["choice"], "library")
        self.assertEqual(sleeps, [10, 20])
        self.assertEqual([sorted(a) for a in res["attempts"]],
                         [["error"], ["error"], ["raw", "status"], ["raw", "status"]])
        sleeps = []
        script = Scripted([RuntimeError("429")] * 6 + [reply('{"choice": "library"}')])
        res = one_call(script, "p", sleep=sleeps.append)
        self.assertTrue(res["transport_failed"])
        self.assertIsNone(res["choice"])
        self.assertIsNone(res["raw"])
        self.assertEqual(script.calls, 6)
        self.assertEqual(sleeps, [10, 20, 40, 60, 60])
        # One reply that did not parse, then the transport gives out: not a null choice.
        script = Scripted([reply("nope")] + [RuntimeError("down")] * 6)
        res = one_call(script, "p", sleep=lambda _s: None)
        self.assertTrue(res["transport_failed"])
        self.assertIsNone(res["choice"])


class TestLoop(unittest.TestCase):
    def kwargs(self, **extra):
        base = {"run_id": "t", "phase": "smoke", "model": prompts.MODEL, "seeds": [0],
                "n_rounds": 2, "sleep": lambda _s: None}
        base.update(extra)
        return base

    def test_transport_failure_stops_the_worker_and_the_next_run_redoes_that_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            script = Scripted([reply('{"choice": "town square"}'), reply('{"choice": "library"}')]
                              + [RuntimeError("429")] * 6)
            first = run_games(out, script, **self.kwargs())
            self.assertEqual(first["stopped_at"], ("independent", 0, 0, 2))
            self.assertEqual(script.calls, 8)
            self.assertEqual(len(load_records(out)), 2)
            trace = load_trace(out)
            self.assertEqual(len(trace), 3)
            self.assertEqual(trace[-1]["status"], "transport_failed")
            self.assertEqual(len(trace[-1]["attempts"]), 6)
            second = run_games(out, run.fake_respond, **self.kwargs())
            self.assertIsNone(second["stopped_at"])
            self.assertEqual(second["appended"][0]["agent_id"], "A2")
            self.assertEqual(second["appended"][0]["round"], 0)
            records = load_records(out)
            self.assertEqual(len(records), 3 * 2 * 4)
            self.assertEqual(len(by_call(records)), 3 * 2 * 4)
            self.assertTrue(all(rec["status"] == "valid" for rec in records))

    def test_three_replies_that_do_not_parse_become_a_null_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            script = Scripted([reply('{"choice": "town square"}'),
                               reply("x"), reply("y"), reply("z")])
            run_games(out, script, **self.kwargs())
            rec = by_call(load_records(out))[("independent", 0, 0, "A1")]
            self.assertEqual(rec["status"], "unparsed")
            self.assertIsNone(rec["choice"])
            self.assertEqual(rec["raw_response"], "z")
            trace = by_call(load_trace(out))[("independent", 0, 0, "A1")]
            self.assertEqual([a["raw"] for a in trace["attempts"]], ["x", "y", "z"])
            self.assertEqual(len(load_records(out)), 3 * 2 * 4)

    def test_the_seed_note_reaches_the_next_round_after_a_restart(self):
        def respond(prompt):
            if prompts.SEED_INSTRUCTION in prompt and '"note"' in prompt:
                return reply('{"choice": "town square", "note": "Meet at   the square"}')
            return run.fake_respond(prompt)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_games(out, respond, **self.kwargs(n_rounds=1))
            run_games(out, respond, **self.kwargs(n_rounds=2))
            trace = by_call(load_trace(out))
            self.assertEqual(trace[("message", 0, 0, "A0")]["note"], "Meet at the square")
            for agent in ("A1", "A2", "A3"):
                self.assertIn("Note from the previous round: Meet at the square. Places:",
                              trace[("message", 0, 1, agent)]["prompt"])
            self.assertNotIn("Note from the previous round", trace[("message", 0, 1, "A0")]["prompt"])

    def test_spend_cap_stops_before_the_next_call(self):
        def respond(prompt):
            text = run.fake_reply(prompt)
            return reply(text, input_tokens=1_000_000, output_tokens=0)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t"
            res = run_games(out, respond, **self.kwargs(spend_cap=0.2))
            self.assertTrue(res["capped"])
            self.assertEqual(len(res["appended"]), 3)
            self.assertAlmostEqual(res["spent"], 3 * 0.0765)
            self.assertAlmostEqual(run.spent_credits(Path(tmp)), 3 * 0.0765)

    def test_no_paid_call_without_an_explicit_live_flag(self):
        for argv in ([], ["--fake", "--live"], ["--live"], ["--live", "--run-id", "x"]):
            with self.assertRaises(SystemExit):
                run.main(argv)

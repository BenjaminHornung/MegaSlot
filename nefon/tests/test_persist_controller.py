"""Unit tests for studio/persist_controller.py (PERSIST v3 pure logic, 0% GPU)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from studio.persist_controller import (  # noqa: E402
    CheckSpec,
    PersistController,
    TASK_COMPARABLE,
    TASK_EXECUTABLE,
    TASK_FREE_TEXT,
    classify_task_type,
    compute_dynamic_reserve,
    compute_round_max_tokens,
    should_compact_context,
    should_deepen_after_turn0,
)


class TestPersistController(unittest.TestCase):
    def test_executable_ratchet_strict_superset_and_self_written_proof(self):
        c1 = CheckSpec("c1", "Prompt requirement 1", derived_from_prompt=True)
        c2 = CheckSpec(
            "c2",
            "Self-written edge test (no red variant)",
            derived_from_prompt=True,
            self_written=True,
            broken_variant_failed=False,
            independent_second_derivation=False,
        )
        c3 = CheckSpec(
            "c3",
            "Self-written edge test (red on broken, no 2nd derivation)",
            derived_from_prompt=True,
            self_written=True,
            broken_variant_failed=True,
            independent_second_derivation=False,
        )
        c4 = CheckSpec(
            "c4",
            "Self-written edge test (red on broken + 2nd independent derivation)",
            derived_from_prompt=True,
            self_written=True,
            broken_variant_failed=True,
            independent_second_derivation=True,
        )
        ctrl = PersistController(task_type=TASK_EXECUTABLE, checks=[c1, c2, c3, c4])
        inc, goal = ctrl.record_turn0_answer("sol_v0", passed_checks=["c1"])
        self.assertIsNone(goal)
        self.assertEqual(inc.passed_checks, frozenset({"c1"}))
        self.assertEqual(len(ctrl.open_items), 3)

        # c2 failed to turn red on a broken variant -> MUST NOT swap!
        swapped, goal = ctrl.evaluate_candidate("sol_v1", passed_checks=["c1", "c2"], round_idx=1)
        self.assertFalse(swapped)
        self.assertIsNone(goal)
        self.assertEqual(ctrl.incumbent.content, "sol_v0")

        # c3 turned red on broken variant, but lacks 2nd independent derivation -> MUST NOT swap!
        swapped, goal = ctrl.evaluate_candidate("sol_v2", passed_checks=["c1", "c3"], round_idx=2)
        self.assertFalse(swapped)
        self.assertEqual(ctrl.incumbent.content, "sol_v0")

        # Regression on c1 -> MUST NOT swap even if c4 passes!
        swapped, goal = ctrl.evaluate_candidate("sol_reg", passed_checks=["c4"], round_idx=3)
        self.assertFalse(swapped)
        self.assertEqual(ctrl.incumbent.content, "sol_v0")

        # Strict superset (c1 + c4 with full proof) -> SWAPS!
        swapped, goal = ctrl.evaluate_candidate("sol_v3", passed_checks=["c1", "c4"], round_idx=4)
        self.assertTrue(swapped)
        self.assertIsNone(goal)  # c2, c3 still open
        self.assertEqual(ctrl.incumbent.content, "sol_v3")
        self.assertEqual(ctrl.swap_count, 1)

    def test_executable_goal_met_when_all_checks_green(self):
        checks = [
            CheckSpec("a", "Check A"),
            CheckSpec("b", "Check B"),
        ]
        ctrl = PersistController(task_type=TASK_EXECUTABLE, checks=checks)
        ctrl.record_turn0_answer("v0", passed_checks=["a"])
        swapped, goal = ctrl.evaluate_candidate("v1", passed_checks=["a", "b"], round_idx=1)
        self.assertTrue(swapped)
        self.assertEqual(goal, "goal_met:verified")
        res = ctrl.finalize(goal)
        self.assertEqual(res.status, "completed")
        self.assertEqual(res.open_items, ())

    def test_comparable_three_vote_lead_ratchet(self):
        ctrl = PersistController(task_type=TASK_COMPARABLE, lead_threshold=3)
        ctrl.record_turn0_answer("42", comparable_key="42")  # max gets first vote: 42=1

        # Challenger "43" gets 3 votes -> 43=3 vs 42=1 -> lead is 2 (not 3 yet!).
        for r in range(1, 4):
            swapped, goal = ctrl.evaluate_candidate("43", comparable_key="43", round_idx=r)
            self.assertFalse(swapped)
            self.assertIsNone(goal)
        self.assertEqual(ctrl.incumbent.content, "42")

        # 4th vote for "43" -> 43=4 vs 42=1 -> lead is 3 -> SWAPS & GOAL MET!
        swapped, goal = ctrl.evaluate_candidate("43", comparable_key="43", round_idx=4)
        self.assertTrue(swapped)
        self.assertEqual(goal, "goal_met:majority")
        self.assertEqual(ctrl.incumbent.content, "43")
        self.assertEqual(ctrl.swap_count, 1)

    def test_free_text_single_comparison_and_two_clean_critiques(self):
        ctrl = PersistController(task_type=TASK_FREE_TEXT)
        ctrl.record_turn0_answer("Draft A")

        # First (and only) pairwise comparison: challenger wins -> swap!
        swapped, goal = ctrl.evaluate_candidate("Draft B", comparison_winner="challenger", round_idx=1)
        self.assertTrue(swapped)
        self.assertIsNone(goal)
        self.assertEqual(ctrl.incumbent.content, "Draft B")

        # Second pairwise comparison MUST be blocked (at most 1 comparison swap in free text!).
        swapped, goal = ctrl.evaluate_candidate("Draft C", comparison_winner="challenger", round_idx=2)
        self.assertFalse(swapped)
        self.assertEqual(ctrl.incumbent.content, "Draft B")
        self.assertEqual(ctrl.swap_count, 1)

        # Clean critique #1 -> streak 1/2
        _, goal = ctrl.evaluate_candidate("Draft B", critique_clean=True, round_idx=3)
        self.assertIsNone(goal)
        # Finding resets streak -> 0/2
        _, goal = ctrl.evaluate_candidate("Draft B", critique_clean=False, open_findings=["Missing edge case"], round_idx=4)
        self.assertIsNone(goal)
        self.assertEqual(ctrl.open_items, ["Missing edge case"])
        # Two consecutive clean critiques -> goal_met:stable!
        _, goal = ctrl.evaluate_candidate("Draft B", critique_clean=True, round_idx=5)
        self.assertIsNone(goal)
        _, goal = ctrl.evaluate_candidate("Draft B", critique_clean=True, round_idx=6)
        self.assertEqual(goal, "goal_met:stable")

    def test_loop_escalation_never_ends_turn(self):
        ctrl = PersistController(task_type=TASK_FREE_TEXT, base_seed=100)
        a1 = ctrl.record_loop_event("periodic_content", round_idx=1)
        self.assertEqual(a1.level, 1)
        self.assertEqual(a1.strategy, "new_seed")
        self.assertEqual(a1.rewind_rounds, 0)
        self.assertFalse(a1.needs_compaction)

        a2 = ctrl.record_loop_event("periodic_content", round_idx=2)
        self.assertEqual(a2.level, 2)
        self.assertEqual(a2.strategy, "rewind_one_round")
        self.assertEqual(a2.rewind_rounds, 1)
        self.assertFalse(a2.needs_compaction)
        self.assertNotEqual(a1.seed, a2.seed)

        a3 = ctrl.record_loop_event("periodic_content", round_idx=3)
        self.assertEqual(a3.level, 3)
        self.assertEqual(a3.strategy, "compact_with_protocol")
        self.assertTrue(a3.needs_compaction)

        # Stays capped at level 3 (still restarts, never ends turn).
        a4 = ctrl.record_loop_event("tool_flood", round_idx=4)
        self.assertEqual(a4.level, 3)
        self.assertTrue(a4.needs_compaction)

    def test_dynamic_reserve_and_context_max_tokens(self):
        # Exact formula check across grid (matching persist_nachweise.py N6).
        r = compute_dynamic_reserve(3000, 35.0, 300, 785.0)
        expected = round(1.25 * (3000 / 35.0 + 300 / 785.0), 3)
        self.assertAlmostEqual(r, expected, places=3)
        self.assertGreater(r, 3000 / 35.0 + 300 / 785.0)

        # Free context max_tokens exceeds rigid 32K when ctx_max is 262K.
        mt = compute_round_max_tokens(262144, 20000)
        self.assertGreater(mt, 200000)
        self.assertEqual(mt, 262144 - 20000 - 512)

        # Compaction threshold at 75% of ctx_max.
        self.assertFalse(should_compact_context(190000, 262144))
        self.assertTrue(should_compact_context(196608, 262144))

        # Deadline budget before Turn-0 answer wraps up when remaining <= reserve.
        ctrl = PersistController(deadline_mono=1000.0, decode_tok_s=35.0, prefill_tok_s=785.0)
        b_early = ctrl.compute_deadline_budget(800.0, ctx_max=262144, prompt_tokens=10000, expected_ans_tok=1200)
        self.assertFalse(b_early.should_wrap_up)
        self.assertAlmostEqual(b_early.round_timeout_s, round(b_early.remaining_s - b_early.reserve_s, 3), places=2)

        b_late = ctrl.compute_deadline_budget(970.0, ctx_max=262144, prompt_tokens=10000, expected_ans_tok=1200)
        self.assertTrue(b_late.should_wrap_up)

        # After Turn-0 answer exists, finalize("deadline") returns status="incomplete" + best answer!
        ctrl.record_turn0_answer("Best baseline answer")
        ctrl.open_items = ["Verify edge case X"]
        res = ctrl.finalize("deadline")
        self.assertEqual(res.status, "incomplete")
        self.assertEqual(res.reason, "deadline")
        self.assertEqual(res.best_answer.content, "Best baseline answer")
        self.assertEqual(res.open_items, ("Verify edge case X",))

    def test_deepen_decision_and_review_message_has_no_markers(self):
        deep, reasons = should_deepen_after_turn0(
            "Was ist 2 + 2?", "4", think_tokens=80, tool_calls_used=0, think_exit_triggered=True
        )
        self.assertFalse(deep)
        self.assertIn("calibrated_early_exit", reasons)

        deep2, reasons2 = should_deepen_after_turn0(
            "Vergleiche Rust, Rattle und Blood gründlich und prüfe alle Benchmarks",
            "Antwort...",
            think_tokens=1600,
            tool_calls_used=2,
        )
        self.assertTrue(deep2)
        self.assertIn("tool_usage", reasons2)
        self.assertIn("long_thinking", reasons2)

        self.assertEqual(classify_task_type("Fix this Python function bug"), TASK_EXECUTABLE)
        self.assertEqual(classify_task_type("Wie hoch ist der Großglockner?"), TASK_COMPARABLE)
        self.assertEqual(classify_task_type("Entwirf eine modulare Systemarchitektur"), TASK_FREE_TEXT)

        ctrl = PersistController(task_type=TASK_FREE_TEXT)
        msg = ctrl.build_review_message(["Punkt 1 fehlt noch", "Quelle zu 2025 prüfen"])
        self.assertEqual(msg["role"], "user")
        self.assertEqual(msg["origin"], "persist_controller")
        self.assertNotIn("[VERIFIED]", msg["content"])
        self.assertIn("Punkt 1 fehlt noch", msg["content"])

    def test_evalue_stopper_parity_rule_critique_framing_and_loop_veto(self):
        from studio.persist_controller import (
            beta_mixture_should_stop,
            build_critique_prompt,
            evaluate_early_exit_gate,
            normalize_vote_budget,
        )

        # Beta-Mixture E-Value: 5 vs 0 stops at eps=0.05 (E >= 20), 2 vs 1 does not!
        stop_weak, ev_weak = beta_mixture_should_stop(2, 1, eps=0.05)
        self.assertFalse(stop_weak)
        self.assertLess(ev_weak, 20.0)
        stop_strong, ev_strong = beta_mixture_should_stop(7, 0, eps=0.05)
        self.assertTrue(stop_strong)
        self.assertGreaterEqual(ev_strong, 20.0)

        # Controller with use_evalue=True stops cleanly on overwhelming evidence.
        ctrl = PersistController(task_type=TASK_COMPARABLE, use_evalue=True, evalue_eps=0.05)
        ctrl.record_turn0_answer("42", comparable_key="42")
        goal = None
        for r in range(1, 8):
            _, goal = ctrl.evaluate_candidate("42", comparable_key="42", round_idx=r)
            if goal:
                break
        self.assertEqual(goal, "goal_met:majority")

        # Parity anomaly: vgl clamps even N>=4 down to odd N-1; exec keeps even N.
        self.assertEqual(normalize_vote_budget(4, TASK_COMPARABLE), 3)
        self.assertEqual(normalize_vote_budget(8, TASK_COMPARABLE), 7)
        self.assertEqual(normalize_vote_budget(7, TASK_COMPARABLE), 7)
        self.assertEqual(normalize_vote_budget(8, TASK_EXECUTABLE), 8)

        # Early-exit gate: hard loop veto + p_close >= 0.04 floor!
        ok_loop, r_loop = evaluate_early_exit_gate(p_close=0.9, exit_score=0.99, threshold=0.5, loop_detected=True)
        self.assertFalse(ok_loop)
        self.assertEqual(r_loop, "loop_guard_veto")
        ok_low, r_low = evaluate_early_exit_gate(p_close=0.02, exit_score=0.99, threshold=0.5, loop_detected=False)
        self.assertFalse(ok_low)
        self.assertEqual(r_low, "below_p_close_floor")
        ok_brake, r_brake = evaluate_early_exit_gate(p_close=0.12, think_brake_margin=0.4)
        self.assertTrue(ok_brake)
        self.assertEqual(r_brake, "think_brake_positive")

        # Neutral third-party critique prompt (no self-authorship framing).
        cp = build_critique_prompt("Entwurf X", requirements=["Prüfe Randfall 0"])
        self.assertEqual(cp["role"], "user")
        self.assertIn("Entwurf eines Dritten", cp["content"])
        self.assertIn("Prüfe Randfall 0", cp["content"])


if __name__ == "__main__":
    unittest.main()

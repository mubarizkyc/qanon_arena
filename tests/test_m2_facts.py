import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from agent.memory import get_memory
from agent.memory.m0_window import WindowMemory
from agent.memory.m2_facts import FactMemory, _fact_embedding
from agent.backend_compat import prepare_chat_template_ids


class FactMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = FactMemory()

    def _record(
        self,
        fact_id,
        value,
        *,
        category="dates",
        key="incident_date",
        importance=8,
        age_hours=0,
        session_id="session",
        status="active",
    ):
        now = self.memory._now()
        created = (now - timedelta(hours=age_hours)).isoformat()
        return {
            "fact_id": fact_id,
            "session_id": session_id,
            "category": category,
            "key": key,
            "value": value,
            "importance": importance,
            "created_at": created,
            "last_accessed_at": created,
            "source_turn": 1,
            "valid": status == "active",
            "status": status,
            "embedding": _fact_embedding(category, key, value),
        }

    def test_extracts_and_stores_required_user_fact_categories(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "The accused is my neighbour. The incident happened at my shop on "
            "3 March 2025. Someone took my phone. The alleged offence was theft. "
            "Section 379 of PPC was mentioned.",
            answer=None,
            state={"hits": ["must not be treated as user facts"]},
        )

        facts = self.memory.facts["session"]
        categories = {fact["category"] for fact in facts}
        self.assertTrue({"parties", "dates", "offence", "sections", "location"} <= categories)
        self.assertTrue(all(fact["session_id"] == "session" for fact in facts))
        self.assertTrue(all("embedding" in fact for fact in facts))
        self.assertTrue(any(fact["key"] == "incident_date" for fact in facts))
        self.assertTrue(any(fact["key"] == "section:ppc" for fact in facts))

    def test_extracts_dates_sections_roles_relationships_locations_and_case_ids(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "The hearing is on 3 Mar. 2025. I am the complainant. "
            "My brother was there. The incident took place at my shop in Karachi. "
            "I live in Hyderabad. Someone took my phone. The matter is about theft. "
            "s. 379 PPC and section 380 PPC apply. Case No. 235/2000.",
            answer=None,
            state={},
        )

        facts = self.memory.facts["session"]
        keys = {(fact["category"], fact["key"]) for fact in facts}
        values = {fact["value"] for fact in facts}

        self.assertIn(("dates", "hearing_date"), keys)
        self.assertIn(("parties", "role:complainant"), keys)
        self.assertIn(("parties", "relationship:brother"), keys)
        self.assertIn(("location", "incident_location"), keys)
        self.assertIn(("location", "user_location"), keys)
        self.assertIn(("offence", "incident_details"), keys)
        self.assertIn(("sections", "section:ppc"), keys)
        self.assertIn(("other", "case_identifier"), keys)
        self.assertIn("3 Mar. 2025", values)
        self.assertIn("Hyderabad", values)
        self.assertIn("235/2000", values)
        self.assertTrue(any(value.startswith("theft") for value in values))

    def test_generic_case_note_is_not_a_case_identifier(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "I am preparing a case note on section 338H. "
            "The case number is still unknown.",
            answer=None,
            state={},
        )

        self.assertFalse(
            any(fact["category"] == "other" for fact in self.memory.facts["session"])
        )

    def test_retrieves_relevant_fact_on_a_later_turn(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )

        result = self.memory.read(
            "session", "When was the incident date?", 100, lambda text: len(text.split())
        )

        self.assertIn("3 March 2025", result.text)
        self.assertEqual(result.doc_ids, [])
        self.assertTrue(result.items)
        self.assertIn("3 March 2025", result.retrieval_hint)

    def test_category_mismatch_is_a_soft_preference(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "I need help with a matter about waiver or compounding of offences.",
            answer=None, state={},
        )

        result = self.memory.read(
            "session",
            "Which section applies to my matter?",
            100,
            lambda text: len(text.split()),
        )

        self.assertIn("waiver or compounding", result.text)
        self.assertEqual(len(result.items), 1)
        self.assertEqual(
            self.memory.last_read_diagnostics["category_mismatches"], 1
        )
        item = result.items[0]
        self.assertAlmostEqual(
            item["score"],
            item["recency"] + item["importance"] + item["relevance"],
        )

    def test_retrieves_a_paraphrased_follow_up(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )

        result = self.memory.read(
            "session",
            "When did this event take place?",
            100,
            lambda text: len(text.split()),
        )

        self.assertIn("3 March 2025", result.text)
        self.assertTrue(result.items)

    def test_unrelated_fact_does_not_pass_the_relevance_threshold(self):
        self.memory.reset("session")
        self.memory.facts["session"] = [
            self._record(
                "unrelated",
                "blue bicycle",
                category="other",
                key="case_detail",
                importance=10,
            )
        ]

        result = self.memory.read(
            "session", "quantum mechanics", 100, lambda text: len(text.split())
        )

        self.assertEqual(result.items, [])
        self.assertEqual(result.text, "")
        self.assertEqual(
            self.memory.last_read_diagnostics["rejected_threshold"], 1
        )

    def test_read_diagnostics_explain_candidate_rejection(self):
        self.memory.reset("session")
        inactive = self._record(
            "inactive",
            "blue bicycle",
            category="other",
            key="case_detail",
        )
        inactive["status"] = "conflicting"
        self.memory.facts["session"] = [inactive]

        result = self.memory.read(
            "session", "quantum mechanics", 100, lambda text: len(text.split())
        )

        self.assertEqual(result.items, [])
        self.assertEqual(self.memory.last_read_diagnostics["rejected_status"], 1)
        self.assertEqual(
            self.memory.last_read_diagnostics["candidate_details"][0][
                "rejection_reason"
            ],
            "inactive_status",
        )

    def test_recency_changes_ranking(self):
        recent = self._record("recent", "incident date 3 March 2025", age_hours=0)
        older = self._record("older", "incident date 3 March 2025", age_hours=48)
        now = self.memory._now()

        recent_score = self.memory._score(
            recent, _fact_embedding("dates", "incident_date", "incident date 3 March 2025"), now
        )
        older_score = self.memory._score(
            older, _fact_embedding("dates", "incident_date", "incident date 3 March 2025"), now
        )

        self.assertGreater(recent_score["recency"], older_score["recency"])
        self.assertGreater(recent_score["score"], older_score["score"])

    def test_importance_changes_ranking(self):
        ordinary = self._record("ordinary", "incident date 3 March 2025", importance=5)
        important = self._record("important", "incident date 3 March 2025", importance=9)
        now = self.memory._now()
        query = _fact_embedding("dates", "incident_date", "incident date 3 March 2025")

        ordinary_score = self.memory._score(ordinary, query, now)
        important_score = self.memory._score(important, query, now)

        self.assertGreater(important_score["importance"], ordinary_score["importance"])
        self.assertGreater(important_score["score"], ordinary_score["score"])

    def test_relevance_changes_ranking(self):
        matching = self._record("matching", "incident date 3 March 2025")
        unrelated = self._record("unrelated", "hearing date 10 October 2024")
        now = self.memory._now()
        query = _fact_embedding("dates", "incident_date", "incident date 3 March 2025")

        matching_score = self.memory._score(matching, query, now)
        unrelated_score = self.memory._score(unrelated, query, now)

        self.assertGreater(matching_score["relevance"], unrelated_score["relevance"])
        self.assertGreater(matching_score["score"], unrelated_score["score"])

    def test_final_score_is_sum_without_denominator(self):
        fact = self._record(
            "exact", "incident date 3 March 2025", importance=10, age_hours=0
        )
        now = self.memory._now()
        query = _fact_embedding("dates", "incident_date", "incident date 3 March 2025")

        components = self.memory._score(fact, query, now)

        self.assertAlmostEqual(components["recency"], 1.0)
        self.assertAlmostEqual(components["importance"], 1.0)
        self.assertAlmostEqual(components["relevance"], 1.0)
        self.assertAlmostEqual(components["score"], 3.0)

    def test_explicit_correction_supersedes_old_date(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )
        updates = self.memory.write(
            "session", 2, "Correction: it happened on 5 March 2025.",
            answer=None, state={},
        )

        result = self.memory.read(
            "session", "When was the incident date?", 100, lambda text: len(text.split())
        )
        old = next(f for f in self.memory.facts["session"] if f["value"] == "3 March 2025")
        new = next(f for f in self.memory.facts["session"] if f["value"] == "5 March 2025")

        self.assertEqual(old["status"], "superseded")
        self.assertFalse(old["valid"])
        self.assertEqual(new["status"], "active")
        self.assertIn("5 March 2025", result.text)
        self.assertNotIn("3 March 2025", result.text)
        self.assertEqual(updates[-1]["action"], "corrected")

    def test_correct_date_followed_by_negated_alternative_is_kept(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )

        updates = self.memory.write(
            "session", 2, "It was 5 March 2025, not 3 March 2025.",
            answer=None, state={},
        )
        result = self.memory.read(
            "session", "What was the incident date?", 100, lambda text: len(text.split())
        )
        old = next(f for f in self.memory.facts["session"] if f["value"] == "3 March 2025")
        current = next(f for f in self.memory.facts["session"] if f["value"] == "5 March 2025")

        self.assertEqual(old["status"], "superseded")
        self.assertEqual(current["status"], "active")
        self.assertEqual(current["key"], "incident_date")
        self.assertIn("5 March 2025", result.text)
        self.assertNotIn("3 March 2025", result.text)
        self.assertEqual(updates[-1]["action"], "corrected")

    def test_no_prefix_is_recognized_as_a_correction(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )

        self.memory.write(
            "session", 2, "No, it happened on 5 March 2025.",
            answer=None, state={},
        )

        current_dates = [
            f["value"] for f in self.memory.facts["session"]
            if f["category"] == "dates" and f["status"] == "active"
        ]
        self.assertEqual(current_dates, ["5 March 2025"])

    def test_date_correction_does_not_correct_an_unrelated_party_fact(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The accused is my neighbour.",
            answer=None, state={},
        )

        self.memory.write(
            "session", 2,
            "No, it happened on 5 March 2025, and the witness is my neighbour.",
            answer=None, state={},
        )

        accused = next(
            f for f in self.memory.facts["session"]
            if f["category"] == "parties" and f["key"] == "role:accused"
        )
        self.assertEqual(accused["status"], "active")
        self.assertTrue(accused["valid"])

    def test_incident_and_hearing_dates_get_distinct_keys(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "The incident happened on 3 March 2025. The hearing is on 10 April 2025.",
            answer=None,
            state={},
        )

        keyed_dates = {
            fact["value"]: fact["key"]
            for fact in self.memory.facts["session"]
            if fact["category"] == "dates"
        }

        self.assertEqual(keyed_dates["3 March 2025"], "incident_date")
        self.assertEqual(keyed_dates["10 April 2025"], "hearing_date")

    def test_negated_party_relationship_is_not_stored_as_affirmative(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The accused is not my neighbour.",
            answer=None, state={},
        )

        self.assertEqual(self.memory.facts["session"], [])

    def test_ambiguous_new_value_does_not_silently_replace_existing_fact(self):
        self.memory.reset("session")
        self.memory.write(
            "session", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )
        self.memory.write(
            "session", 2, "The incident happened on 5 March 2025.",
            answer=None, state={},
        )

        statuses = {fact["status"] for fact in self.memory.facts["session"]}
        result = self.memory.read(
            "session", "When was the incident date?", 100, lambda text: len(text.split())
        )

        self.assertEqual(statuses, {"conflicting"})
        self.assertEqual(result.text, "")

    def test_assistant_answer_and_retrieved_output_are_never_extracted(self):
        self.memory.reset("session")
        self.memory.write(
            "session",
            1,
            "Hello, I have a question.",
            answer=SimpleNamespace(
                answer="The accused is Alex and section 999 applies.",
                citations=["DOC-1"],
            ),
            state={"hits": [{"text": "The incident happened on 3 March 2025."}]},
        )

        self.assertEqual(self.memory.facts["session"], [])

    def test_facts_are_isolated_between_sessions(self):
        self.memory.write(
            "one", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )
        self.memory.write(
            "two", 1, "The incident happened on 5 March 2025.",
            answer=None, state={},
        )

        first = self.memory.read(
            "one", "When was the incident date?", 100, lambda text: len(text.split())
        )
        second = self.memory.read(
            "two", "When was the incident date?", 100, lambda text: len(text.split())
        )

        self.assertIn("3 March 2025", first.text)
        self.assertNotIn("5 March 2025", first.text)
        self.assertIn("5 March 2025", second.text)
        self.assertNotIn("3 March 2025", second.text)

    def test_reset_clears_only_the_requested_session(self):
        self.memory.write(
            "one", 1, "The incident happened on 3 March 2025.",
            answer=None, state={},
        )
        self.memory.write(
            "two", 1, "The incident happened on 5 March 2025.",
            answer=None, state={},
        )

        self.memory.reset("one")

        self.assertEqual(self.memory.facts["one"], [])
        self.assertTrue(self.memory.facts["two"])

    def test_token_budget_is_enforced_and_lower_ranked_facts_can_fit(self):
        self.memory.facts["session"] = [
            self._record(
                "long", "3 March 2025 " + ("x" * 800),
                importance=10,
            ),
            self._record("short", "3 March 2025", importance=8),
        ]
        result = self.memory.read(
            "session",
            "When was the incident date 3 March 2025?",
            2,
            lambda text: max(1, len(text) // 100),
        )

        self.assertLessEqual(max(1, len(result.text) // 100), 2)
        self.assertIn("3 March 2025", result.text)
        self.assertNotIn("x" * 100, result.text)

    def test_only_accessed_facts_get_a_new_access_timestamp(self):
        created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.memory._now = lambda: created_at
        high = self._record(
            "high", "phone theft claim", category="other", key="case_detail",
            importance=10,
        )
        low = self._record(
            "low", "unrelated quantum subject", category="other", key="other_detail",
            importance=5,
        )
        old_high_access = high["last_accessed_at"]
        old_low_access = low["last_accessed_at"]
        self.memory.facts["session"] = [high, low]
        self.memory._now = lambda: created_at + timedelta(seconds=1)

        result = self.memory.read(
            "session", "phone theft claim", 100, lambda text: len(text.split())
        )

        self.assertEqual([item["fact_id"] for item in result.items], ["high"])
        self.assertNotEqual(high["last_accessed_at"], old_high_access)
        self.assertEqual(low["last_accessed_at"], old_low_access)

    def test_equal_score_retrieval_order_uses_insertion_order(self):
        fixed_now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.memory._now = lambda: fixed_now
        first = self._record("z-id", "incident date 3 March 2025")
        second = self._record("a-id", "incident date 3 March 2025")
        self.memory.facts["session"] = [first, second]

        query = "when was the incident date 3 March 2025?"
        read_once = self.memory.read(
            "session", query, 100, lambda text: len(text.split())
        )
        read_twice = self.memory.read(
            "session", query, 100, lambda text: len(text.split())
        )

        self.assertEqual(
            [item["fact_id"] for item in read_once.items], ["z-id", "a-id"]
        )
        self.assertEqual(
            [item["fact_id"] for item in read_twice.items], ["z-id", "a-id"]
        )

    def test_category_preference_breaks_only_equal_score_ties(self):
        fixed_now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.memory._now = lambda: fixed_now
        preferred = self._record(
            "preferred", "incident date 3 March 2025", age_hours=0
        )
        mismatch = self._record(
            "mismatch",
            "incident date 3 March 2025",
            category="other",
            key="case_detail",
            age_hours=0,
        )
        mismatch["embedding"] = dict(preferred["embedding"])
        self.memory.facts["session"] = [mismatch, preferred]

        result = self.memory.read(
            "session",
            "When was the incident date?",
            100,
            lambda text: len(text.split()),
        )

        self.assertEqual(
            [item["fact_id"] for item in result.items],
            ["preferred", "mismatch"],
        )
        self.assertEqual(result.items[0]["score"], result.items[1]["score"])

    def test_higher_scoring_category_mismatch_ranks_above_compatible_fact(self):
        fixed_now = datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.memory._now = lambda: fixed_now
        compatible = self._record(
            "lower-compatible",
            "incident date 3 March 2025",
            category="dates",
            importance=5,
        )
        mismatch = self._record(
            "higher-mismatch",
            "incident date 3 March 2025",
            category="other",
            key="case_detail",
            importance=10,
        )
        mismatch["embedding"] = dict(compatible["embedding"])
        self.memory.facts["session"] = [compatible, mismatch]

        result = self.memory.read(
            "session",
            "When was the incident date?",
            100,
            lambda text: len(text.split()),
        )

        self.assertEqual(
            [item["fact_id"] for item in result.items],
            ["higher-mismatch", "lower-compatible"],
        )
        self.assertGreater(result.items[0]["score"], result.items[1]["score"])

    def test_low_score_threshold_injects_no_facts(self):
        memory = FactMemory(min_score_threshold=2.1)
        memory.facts["session"] = [
            self._record(
                "unrelated", "blue bicycle",
                category="other", key="case_detail", importance=10,
            )
        ]

        result = memory.read(
            "session", "quantum mechanics", 100, lambda text: len(text.split())
        )

        self.assertEqual(result.text, "")
        self.assertEqual(result.items, [])

    def test_threshold_is_configurable_and_validated_on_zero_to_three_scale(self):
        self.assertEqual(FactMemory(min_score_threshold=1.7).min_score_threshold, 1.7)
        with self.assertRaises(ValueError):
            FactMemory(min_score_threshold=3.1)

    def test_m0_remains_independent(self):
        memory = get_memory("M0")

        self.assertIsInstance(memory, WindowMemory)
        self.assertNotIsInstance(memory, FactMemory)
        memory.reset("session")
        memory.write(
            "session",
            1,
            "A user turn",
            SimpleNamespace(answer="A reply", citations=[]),
            {},
        )
        result = memory.read(
            "session", "next question", 100, lambda text: len(text.split())
        )
        self.assertIn("A user turn", result.text)
        self.assertFalse(hasattr(memory, "facts"))

    def test_chat_template_mapping_is_normalized_to_input_ids_tensor(self):
        class FakeTensor:
            def __init__(self):
                self.device_moves = []

            def to(self, device):
                self.device_moves.append(device)
                return self

        ids = FakeTensor()
        normalized = prepare_chat_template_ids({"input_ids": ids}, "cuda")

        self.assertIs(normalized, ids)
        self.assertEqual(ids.device_moves, ["cuda"])


if __name__ == "__main__":
    unittest.main()

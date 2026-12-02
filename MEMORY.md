# MEMORY.md — Group G03, memory type M2 (Fact Memory)

## 1. What our memory stores

Memory is in-process and scoped by `session_id`. Each fact record has a unique ID,
session ID, category, stable key, user-supplied value, importance rating, creation
and last-accessed UTC timestamps, source turn, validity/status, and a sparse text
embedding.

Supported categories:

| Category | Examples of stored user statements | Initial importance |
| --- | --- | ---: |
| `parties` | Explicit complainant, accused, victim or witness roles; stated relationships | 8 for a role; 6 for a relationship |
| `dates` | Incident, hearing, report and other explicitly stated dates | 8 |
| `offence` | User-labelled alleged offence and verbatim incident details | 9 |
| `sections` | Section references explicitly typed by the user | 7 |
| `location` | A place explicitly associated with the incident | 6 |
| `other` | Explicit case/file/reference identifiers | 5 |

These are deterministic initial ratings on a 1–10 scale, not legal assessments.
Their normalized importance component is `importance / 10`. We do not infer an
offence or section from retrieved documents.

## 2. Write policy

| Question | Our rule |
| --- | --- |
| What is written? | Structured facts extracted from the current `user_msg`; values retain the user's wording. |
| When is it written? | Once after each answer in the graph's `memory_write` node. |
| What is never written as a user fact? | Retrieved documents, search/tool results, assistant answers, assistant legal conclusions, or citation-check output. `write()` extracts only from `user_msg`; it does not inspect `answer` or `state`. |
| How are facts scored? | Importance is assigned by the fixed category/role table above. Retrieval score uses the formula in §3. |
| How are corrections handled? | An explicit correction to the same stable key supersedes the earlier fact and records the old fact ID in `superseded_by`. Values explicitly rejected by wording such as “not 3 March” are not stored. Negated party claims such as “not my neighbour” are not stored as affirmative facts. Conflicting values without a clear correction are marked `conflicting` and withheld from reads until clarified. Unrelated keys are not replaced. |

Facts are held in memory for the lifetime of the agent process. `reset(session_id)`
clears only that session. There is no persistent database.

## 3. Read policy and scoring

For each eligible fact `m` and current query `q`:

```text
score(m | q) = α × recency(m) + β × importance(m) + γ × relevance(m,q)
             = recency(m) + importance(m) + relevance(m,q)
```

`α = β = γ = 1`. **There is no denominator**: scores remain on a 0–3 scale.

- **Recency:** `0.99 ** Δt`, where `Δt` is hours since the fact was last accessed
  (or created if never accessed). Timestamps are UTC; negative elapsed time is
  clamped to zero.
- **Importance:** deterministic rating from the table in §1, divided by 10 to
  normalize it to 0–1.
- **Relevance:** cosine similarity, clamped to 0–1, between normalized sparse
  bag-of-words vectors made from fact text/category context and query text.
  Deterministic token aliases normalize common legal and conversational variants
  (for example, `when`/`date`, `where`/`location`, and `law`/`section`). This uses
  the Python standard library only; it is not a learned semantic model and cannot
  reliably match arbitrary paraphrases.
- **Hard filters:** exact session ID; `valid=True`; and `status="active"`.
  Category compatibility is a stable ranking tie-breaker after the score, not a
  rejection rule or score component. Date keys use the nearest recognized event
  cue in the date's sentence, so incident and hearing dates in one message remain
  separate.
- **Minimum score:** `2.07` on the 0–3 scale was selected by a fine threshold
  sweep on the development set; it is not an instructor-prescribed number. At
  2.07, the replay had strict source-turn-provenance precision of 1.00, fact
  recall of 0.667, F1 of 0.800, and a dependency-turn hit rate of 1.00. At 2.08,
  precision remained 1.00 but fact recall fell to 0.650 and one of 40
  dependency turns had no retrieved fact. At 2.02, recall was also 0.667 but
  precision fell to 0.816. These labels use `depends_on_turns` as a provenance
  proxy, not a human judgment that each individual fact is semantically
  relevant. The constructor accepts a threshold from 0 to 3.
  A reproducible sweep of the threshold against retrieval of the gold document and memory
  token cost is in `scripts/memory_threshold_sweep.py` (output `report/memory_sweep.csv`);
  it matches the logged M2 runs exactly at 2.07.
- **Selection:** rank by final score, with category compatibility used only to
  break equal-score ties. Exclude every candidate below the threshold, then add
  candidates in rank order only when the complete rendered text fits
  `memory_budget_tokens`, using the supplied `count_tokens` callback. Lower-ranked
  facts can still be selected if a higher-ranked fact does not fit. UUID values
  are identifiers only and never decide ranking.
- **Access timestamps:** update `last_accessed_at` only for facts actually
  returned. User-origin memory returns `doc_ids=[]`; it does not authorize citations.
- **Diagnostics:** `FactMemory.last_read_diagnostics` reports filter counts,
  candidate score components, category compatibility, threshold outcomes, and
  budget outcomes for up to 100 candidates per read.

`retrieval_hint` contains the selected user-provided fact values to help the fixed
retriever find matching material. It does not contain retrieved content.

## 4. State versus memory

The graph's per-turn state and traces can contain retrieved `hits`, prompts, and
the assistant's answer; those are not user-provided facts. M2 stores only extracted
facts from the explicit `user_msg`, while retrieval results remain in graph state.

## 5. Three example conversations

The following are illustrative memory operations, not claims about legal outcomes.

### Example 1 — memory working normally

| Turn | User / assistant | Memory operation |
| --- | --- | --- |
| 1 | User: “The accused is my neighbour. The incident happened at my shop on 3 March 2025.” Assistant: “I’ve noted the details you provided.” | Writes `role:accused = my neighbour`, the stated relationship, `incident_location = my shop`, and `incident_date = 3 March 2025`. |
| 2 | User: “I am the witness.” Assistant: “Understood.” | Adds `role:witness = the user`; turn 1 facts remain active. |
| 3 | User: “When did the incident happen?” Assistant: “You said 3 March 2025.” | Before answering, read selects the compatible, relevant incident date within budget. The assistant answer is not written back as a fact. |

### Example 2 — explicit date correction

| Turn | User / assistant | Memory operation |
| --- | --- | --- |
| 1 | User: “The incident happened on 3 March 2025.” Assistant: “I’ve noted the date you gave.” | Adds active `incident_date = 3 March 2025`. |
| 2 | User: “Correction: it happened on 5 March 2025.” Assistant: “Understood; I’ll use the corrected date.” | Marks the 3 March fact `superseded`, links its `superseded_by` to the new fact, and adds active `incident_date = 5 March 2025`. |
| 3 | User: “What date did I give?” Assistant: “You corrected it to 5 March 2025.” | The read filter excludes the superseded value and returns only the active corrected date. |

### Example 3 — retrieved/assistant content is not user memory

| Turn | User / assistant | Memory operation |
| --- | --- | --- |
| 1 | User: “The accused is my neighbour.” Assistant: “I’ve noted that relationship.” | Stores only the explicitly stated party role/relationship. |
| 2 | User: “I have another question.” Assistant: “A retrieved result mentions an incident date of 8 April 2025.” | The result may be in graph state, but this user message contains no date. No date fact is extracted or stored from the result or assistant reply. |
| 3 | User: “What incident date did I tell you?” Assistant: “I don’t have an incident date from your messages.” | The date-category read has no eligible user-origin date; memory does not repeat the retrieved or assistant-generated date. |

"""M2: session-scoped, structured fact memory extracted only from user messages."""
from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable

from .base import Memory, MemoryRead

MONTHS = (
    "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    "Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    "Nov(?:ember)?|Dec(?:ember)?"
)
DATE_PATTERN = (
    rf"\d{{4}}-\d{{1,2}}-\d{{1,2}}"
    rf"|\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\.?\s+\d{{4}}"
    rf"|(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?[,]?\s+\d{{4}}"
    rf"|\d{{1,2}}[/-]\d{{1,2}}[/-]\d{{2,4}}"
)
DATE_RE = re.compile(rf"\b(?:{DATE_PATTERN})\b", re.IGNORECASE)
SECTION_NUMBER = r"\d+[a-z]?(?:\([^)]+\))*"
SECTION_RE = re.compile(
    rf"\b(?:sections?|ss?\.?)\s*{SECTION_NUMBER}"
    rf"(?:\s*(?:,|and|&)\s*{SECTION_NUMBER})*",
    re.IGNORECASE,
)
ROLE_RE = re.compile(
    r"\b(?P<role>complainant|accused|victim|witness)\b"
    r"\s*(?:is|was|named|called|:)\s*(?P<value>[^,.;!?]+)",
    re.IGNORECASE,
)
SELF_ROLE_RE = re.compile(
    r"\bI\s+am\s+(?:the\s+)?(?P<role>complainant|accused|victim|witness)\b",
    re.IGNORECASE,
)
RELATION_RE = re.compile(
    r"\bmy\s+(?P<relation>neighbou?r|brother|sister|spouse|wife|husband|"
    r"mother|father|son|daughter|cousin|friend|colleague|landlord|tenant|"
    r"partner|parent|child|uncle|aunt|nephew|niece)\b",
    re.IGNORECASE,
)
ALLEGED_OFFENCE_RE = re.compile(
    r"\b(?:alleged\s+(?:offen[cs]e|crime)|"
    r"(?:offen[cs]e|crime)\s+(?:is|was|:)|charged\s+with)\s+"
    r"(?P<value>[^,.;!?]+)",
    re.IGNORECASE,
)
SOMEONE_EVENT_RE = re.compile(
    r"\b(?:someone|somebody|a person|an unknown person)\s+[^.;!?]{2,160}",
    re.IGNORECASE,
)
MATTER_DETAILS_RE = re.compile(
    r"\b(?:matter|case|legal\s+issue|problem|dispute)\s+"
    r"(?:(?:is|was)\s+)?"
    r"(?:about|involving|concerning|regarding)\s+"
    r"(?P<value>[^.;!?]{2,240})",
    re.IGNORECASE,
)
PASSIVE_EVENT_RE = re.compile(
    r"\b(?:my|the)\s+[\w'-]+(?:\s+[\w'-]+){0,3}\s+"
    r"(?:was|were)\s+(?:taken|stolen|damaged|lost|threatened|injured|broken)"
    r"\b[^.;!?]*",
    re.IGNORECASE,
)
INCIDENT_LOCATION_RE = re.compile(
    r"\b(?:incident|event|it|this)\s+"
    r"(?:happened|occurred|took\s+place|was)\s+(?:at|in|near)\s+"
    r"(?P<value>[^,.;!?]+)",
    re.IGNORECASE,
)
PERSONAL_LOCATION_RE = re.compile(
    r"\b(?:I|we|my\s+family|my\s+shop|my\s+home)\s+"
    r"(?:live|lives|stay|stays|reside|resides|am|are|is|located)\s+"
    r"(?:in|at|near)\s+(?P<value>[^,.;!?]+)",
    re.IGNORECASE,
)
PLACE_RE = re.compile(
    r"\b(?:at|in|near|from)\s+(?P<value>(?:my|the)\s+"
    r"(?:shop|workshop|home|house|office|street|market|school|"
    r"parking\s+lot|apartment|building|farm|store))\b",
    re.IGNORECASE,
)
CASE_ID_RE = re.compile(
    r"\b(?:case|file|reference)\s+(?:number\b|no\b\.?|#)\s*[:#]?\s*"
    r"(?P<value>(?=[A-Za-z0-9/-]*\d)[A-Za-z0-9/-]+)",
    re.IGNORECASE,
)
CORRECTION_CUE_RE = re.compile(
    r"\b(?:correction|correct(?:ion)?|actually|sorry|I\s+meant|instead)\b|^\s*no\b",
    re.IGNORECASE,
)
NEGATED_VALUE_RE = re.compile(
    r"\b(?:not|never|neither|no\s+longer|instead\s+of|rather\s+than|"
    r"isn't|wasn't|aren't|weren't)"
    r"(?:\s+(?:the|my|a|an|on|at|under))?\s*$",
    re.IGNORECASE,
)
ROLE_WORD_RE = re.compile(r"\b(?:complainant|accused|victim|witness)\b", re.IGNORECASE)
DATE_KEY_CUES = (
    ("hearing_date", re.compile(r"\b(?:hearing|trial|court\s+date)\b", re.IGNORECASE)),
    ("report_date", re.compile(r"\b(?:filing|filed|complaint|reported|report)\b", re.IGNORECASE)),
    (
        "incident_date",
        re.compile(
            r"\b(?:incident|accident|happened|occurred|took\s+place|"
            r"was\s+taken|was\s+stolen)\b",
            re.IGNORECASE,
        ),
    ),
)
WORD_RE = re.compile(r"\w+", re.UNICODE)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "for",
    "from", "had", "has", "have", "he", "her", "hers", "him", "his", "i",
    "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "ours",
    "she", "that", "the", "their", "theirs", "them", "they", "this", "to",
    "was", "we", "were", "with",
    "you", "your", "yours",
}
TOKEN_ALIASES = {
    "dates": "date",
    "when": "date",
    "day": "date",
    "month": "date",
    "year": "date",
    "dated": "date",
    "locations": "location",
    "where": "location",
    "place": "location",
    "address": "location",
    "city": "location",
    "who": "party",
    "person": "party",
    "parties": "party",
    "complainants": "party",
    "complainant": "party",
    "accuseds": "party",
    "accused": "party",
    "victims": "party",
    "victim": "party",
    "witnesses": "party",
    "witness": "party",
    "defendant": "party",
    "respondent": "party",
    "sections": "statute",
    "section": "statute",
    "statute": "statute",
    "provisions": "statute",
    "provision": "statute",
    "acts": "statute",
    "act": "statute",
    "codes": "statute",
    "code": "statute",
    "laws": "statute",
    "law": "statute",
    "offence": "offense",
    "offences": "offense",
    "crime": "offense",
    "crimes": "offense",
    "allegation": "offense",
    "allegations": "offense",
    "happened": "happen",
    "happens": "happen",
    "occurred": "happen",
    "occurs": "happen",
    "occur": "happen",
    "took": "happen",
    "incidents": "event",
    "incident": "event",
    "events": "event",
    "event": "event",
    "matters": "event",
    "matter": "event",
    "issues": "event",
    "issue": "event",
    "disputes": "event",
    "dispute": "event",
    "case": "event",
    "theft": "theft",
    "stole": "theft",
    "stolen": "theft",
    "steal": "theft",
    "thefts": "theft",
    "robbery": "theft",
    "robberies": "theft",
    "robbed": "theft",
}

IMPORTANCE_BY_CATEGORY = {
    "parties": 8,
    "dates": 8,
    "offence": 9,
    "sections": 7,
    "location": 6,
    "other": 5,
}

QUERY_CATEGORY_PATTERNS = {
    "parties": re.compile(
        r"\b(?:who|party|parties|complainant|accused|victim|witness|"
        r"neighbou?r|brother|sister|relationship)\b",
        re.IGNORECASE,
    ),
    "dates": re.compile(r"\b(?:when|date|day|month|year)\b", re.IGNORECASE),
    "offence": re.compile(
        r"\b(?:offen[cs]e|crime|incident|what happened|what occurred|"
        r"allegation|charged)\b",
        re.IGNORECASE,
    ),
    "sections": re.compile(
        r"\b(?:section|sections|act|law|laws|provision|statute|code)\b",
        re.IGNORECASE,
    ),
    "location": re.compile(
        r"\b(?:where|location|place|address|which city)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class _Candidate:
    category: str
    key: str
    value: str
    importance: int
    correction: bool
    rejected_values: tuple[str, ...] = ()


def _tokens(text: str) -> list[str]:
    return [
        TOKEN_ALIASES.get(token, token)
        for token in WORD_RE.findall(text.casefold())
        if token not in STOP_WORDS
    ]


def _embedding(text: str) -> dict[str, float]:
    """Build a deterministic sparse bag-of-words vector without model dependencies."""
    counts = Counter(_tokens(text))
    norm = math.sqrt(sum(count * count for count in counts.values()))
    if not norm:
        return {}
    return {token: count / norm for token, count in counts.items()}


def _fact_embedding(category: str, key: str, value: str) -> dict[str, float]:
    context = {
        "parties": "party person who complainant accused victim witness relationship",
        "dates": "date day month year when happened happen occurred incident",
        "offence": (
            "offence crime incident allegation event matter issue problem "
            "happened took place"
        ),
        "sections": "section legal provision act code",
        "location": "location place where incident happened",
        "other": "case detail identifier",
    }.get(category, category)
    return _embedding(f"{context} {key.replace('_', ' ')} {value}")


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    similarity = sum(value * right.get(token, 0.0) for token, value in left.items())
    return min(1.0, max(0.0, similarity))


def _timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _value(value: str) -> str:
    return value.strip().strip("\"'“”‘’ ")


def _sentence_bounds(text: str, position: int) -> tuple[int, int]:
    start = 0
    end = len(text)
    for boundary in re.finditer(r"[.!?;]", text):
        if boundary.end() <= position:
            start = boundary.end()
        elif boundary.start() >= position:
            end = boundary.start()
            break
    return start, end


def _is_negated_value(text: str, start: int, value: str) -> bool:
    if re.match(r"\s*(?:not|never|neither|no\s+longer)\b", value, re.IGNORECASE):
        return True
    sentence_start, _ = _sentence_bounds(text, start)
    return NEGATED_VALUE_RE.search(text[sentence_start:start]) is not None


def _rejected_dates_after(text: str, end: int) -> tuple[str, ...]:
    _, sentence_end = _sentence_bounds(text, end)
    suffix = text[end:sentence_end]
    dates = list(DATE_RE.finditer(suffix))
    for date in dates:
        connector = suffix[:date.start()]
        if re.search(
            r"\b(?:not|rather\s+than|instead\s+of)\s+(?:on\s+)?$",
            connector,
            re.IGNORECASE,
        ):
            return (date.group(0),)
    return ()


def _has_other_fact_signal(text: str, category: str) -> bool:
    if not text.strip():
        return False
    if category != "dates" and DATE_RE.search(text):
        return True
    if category != "parties" and (
        ROLE_WORD_RE.search(text) or RELATION_RE.search(text)
    ):
        return True
    if category != "sections" and SECTION_RE.search(text):
        return True
    if category != "offence" and (
        ALLEGED_OFFENCE_RE.search(text)
        or SOMEONE_EVENT_RE.search(text)
        or PASSIVE_EVENT_RE.search(text)
    ):
        return True
    if category != "location" and (
        INCIDENT_LOCATION_RE.search(text) or PLACE_RE.search(text)
    ):
        return True
    if category != "other" and CASE_ID_RE.search(text):
        return True
    if category == "parties" and ROLE_WORD_RE.search(text):
        return True
    return False


def _correction_near(text: str, start: int, end: int, category: str) -> bool:
    sentence_start, sentence_end = _sentence_bounds(text, start)
    prefix = text[sentence_start:start]
    cues = list(CORRECTION_CUE_RE.finditer(prefix))
    if not cues:
        return category == "dates" and bool(_rejected_dates_after(text, end))

    cue = cues[-1]
    intervening = prefix[cue.end():]
    if category == "dates" and DATE_RE.search(intervening):
        return False
    if category != "dates" and DATE_RE.search(text[cue.end():sentence_end]):
        return False
    return not _has_other_fact_signal(intervening, category)


def _date_key(text: str, start: int, end: int) -> str:
    sentence_start, sentence_end = _sentence_bounds(text, start)
    sentence = text[sentence_start:sentence_end]
    date_start = start - sentence_start
    date_end = end - sentence_start
    cues = []
    for key, pattern in DATE_KEY_CUES:
        for cue in pattern.finditer(sentence):
            if cue.end() <= date_start:
                distance = date_start - cue.end()
                direction = 0
            elif cue.start() >= date_end:
                distance = cue.start() - date_end
                direction = 1
            else:
                distance = 0
                direction = 0
            cues.append((distance, direction, key))
    if cues:
        return min(cues)[2]
    return "date_unspecified"


def _section_key(text: str, start: int, end: int) -> str:
    context = text[max(0, start - 40):min(len(text), end + 70)]
    tail = text[end:min(len(text), end + 70)]
    act_match = re.search(
        r"\b(?:of|under)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9-]*)\b",
        tail,
        re.IGNORECASE,
    )
    if act_match:
        return f"section:{act_match.group(1).casefold()}"
    acronyms = re.findall(r"\b[A-Z][A-Z0-9]{1,7}\b", context)
    if acronyms:
        return f"section:{acronyms[-1].casefold()}"
    return "section_unspecified"


def _query_categories(query: str) -> set[str]:
    return {
        category
        for category, pattern in QUERY_CATEGORY_PATTERNS.items()
        if pattern.search(query)
    }


class FactMemory(Memory):
    code = "M2"
    backend = None
    seed = 13

    ALPHA = 1.0
    BETA = 1.0
    GAMMA = 1.0
    RECENCY_DECAY_PER_HOUR = 0.99
    DEFAULT_MIN_SCORE_THRESHOLD = 2.07
    DIAGNOSTIC_CANDIDATE_LIMIT = 100

    def __init__(self, min_score_threshold: float | None = None):
        threshold = (
            self.DEFAULT_MIN_SCORE_THRESHOLD
            if min_score_threshold is None
            else float(min_score_threshold)
        )
        if not 0.0 <= threshold <= 3.0:
            raise ValueError("min_score_threshold must be between 0 and 3.")
        self.min_score_threshold = threshold
        self.facts: dict[str, list[dict]] = {}
        self.last_read_diagnostics: dict[str, object] = {}

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    def reset(self, session_id: str) -> None:
        self.facts[session_id] = []
        self.last_read_diagnostics = {}

    def _extract(self, user_msg: str) -> list[_Candidate]:
        candidates: list[_Candidate] = []

        for match in ROLE_RE.finditer(user_msg):
            value = _value(match.group("value"))
            if _is_negated_value(
                user_msg, match.start("value"), value
            ):
                continue
            role = match.group("role").casefold()
            candidates.append(_Candidate(
                "parties", f"role:{role}", value,
                IMPORTANCE_BY_CATEGORY["parties"],
                _correction_near(user_msg, match.start(), match.end(), "parties"),
            ))
        for match in SELF_ROLE_RE.finditer(user_msg):
            if _is_negated_value(
                user_msg, match.start(), match.group(0)
            ):
                continue
            role = match.group("role").casefold()
            candidates.append(_Candidate(
                "parties", f"role:{role}", "the user",
                IMPORTANCE_BY_CATEGORY["parties"],
                _correction_near(user_msg, match.start(), match.end(), "parties"),
            ))
        for match in RELATION_RE.finditer(user_msg):
            if _is_negated_value(
                user_msg, match.start(), match.group(0)
            ):
                continue
            relation = match.group("relation").casefold()
            candidates.append(_Candidate(
                "parties", f"relationship:{relation}", _value(match.group(0)),
                6, _correction_near(user_msg, match.start(), match.end(), "parties"),
            ))

        for match in DATE_RE.finditer(user_msg):
            if _is_negated_value(
                user_msg, match.start(), match.group(0)
            ):
                continue
            candidates.append(_Candidate(
                "dates",
                _date_key(user_msg, match.start(), match.end()),
                _value(match.group(0)),
                IMPORTANCE_BY_CATEGORY["dates"],
                _correction_near(user_msg, match.start(), match.end(), "dates"),
                _rejected_dates_after(user_msg, match.end()),
            ))

        for match in SECTION_RE.finditer(user_msg):
            if _is_negated_value(
                user_msg, match.start(), match.group(0)
            ):
                continue
            candidates.append(_Candidate(
                "sections",
                _section_key(user_msg, match.start(), match.end()),
                _value(match.group(0)),
                IMPORTANCE_BY_CATEGORY["sections"],
                _correction_near(user_msg, match.start(), match.end(), "sections"),
            ))

        for match in ALLEGED_OFFENCE_RE.finditer(user_msg):
            value = _value(match.group("value"))
            if _is_negated_value(
                user_msg, match.start("value"), value
            ):
                continue
            candidates.append(_Candidate(
                "offence", "alleged_offence", value,
                IMPORTANCE_BY_CATEGORY["offence"],
                _correction_near(user_msg, match.start(), match.end(), "offence"),
            ))

        event_matches = list(SOMEONE_EVENT_RE.finditer(user_msg))
        event_matches.extend(PASSIVE_EVENT_RE.finditer(user_msg))
        event_matches.extend(MATTER_DETAILS_RE.finditer(user_msg))
        for match in event_matches:
            candidates.append(_Candidate(
                "offence", "incident_details",
                _value(match.groupdict().get("value") or match.group(0)),
                IMPORTANCE_BY_CATEGORY["offence"],
                _correction_near(user_msg, match.start(), match.end(), "offence"),
            ))

        location_matches = [
            (match, "incident_location")
            for match in INCIDENT_LOCATION_RE.finditer(user_msg)
        ]
        location_matches.extend(
            (match, "user_location")
            for match in PERSONAL_LOCATION_RE.finditer(user_msg)
        )
        if event_matches:
            location_matches.extend(
                (match, "incident_location")
                for match in PLACE_RE.finditer(user_msg)
            )
        for match, location_key in location_matches:
            place = _value(match.group("value"))
            if _is_negated_value(
                user_msg, match.start("value"), place
            ):
                continue
            place = DATE_RE.sub("", place).strip()
            place = re.sub(r"\b(?:on|at|in|near|from)\s*$", "", place, flags=re.IGNORECASE)
            if place:
                candidates.append(_Candidate(
                    "location", location_key, place,
                    IMPORTANCE_BY_CATEGORY["location"],
                    _correction_near(user_msg, match.start(), match.end(), "location"),
                ))

        for match in CASE_ID_RE.finditer(user_msg):
            if _is_negated_value(
                user_msg, match.start("value"), match.group("value")
            ):
                continue
            candidates.append(_Candidate(
                "other", "case_identifier", _value(match.group("value")),
                IMPORTANCE_BY_CATEGORY["other"],
                _correction_near(user_msg, match.start(), match.end(), "other"),
            ))

        unique: dict[tuple[str, str, str], _Candidate] = {}
        for candidate in candidates:
            if candidate.value:
                identity = (
                    candidate.category,
                    candidate.key,
                    candidate.value.casefold(),
                )
                unique[identity] = candidate
        return list(unique.values())

    @staticmethod
    def _new_fact(
        session_id: str,
        turn: int,
        candidate: _Candidate,
        now: str,
        status: str = "active",
    ) -> dict:
        return {
            "fact_id": uuid.uuid4().hex,
            "session_id": session_id,
            "category": candidate.category,
            "key": candidate.key,
            "value": candidate.value,
            "importance": candidate.importance,
            "created_at": now,
            "last_accessed_at": now,
            "source_turn": turn,
            "valid": status == "active",
            "status": status,
            "embedding": _fact_embedding(
                candidate.category, candidate.key, candidate.value
            ),
        }

    def _resolve_date_correction_key(
        self, session_id: str, candidate: _Candidate
    ) -> _Candidate:
        if (
            candidate.category != "dates"
            or candidate.key != "date_unspecified"
            or not candidate.correction
            or not candidate.rejected_values
        ):
            return candidate

        rejected_values = {value.casefold() for value in candidate.rejected_values}
        matching_keys = {
            fact["key"]
            for fact in self.facts.get(session_id, [])
            if fact.get("session_id") == session_id
            and fact.get("category") == "dates"
            and fact.get("status") in {"active", "conflicting"}
            and fact.get("value", "").casefold() in rejected_values
        }
        if len(matching_keys) == 1:
            return replace(candidate, key=next(iter(matching_keys)))
        return candidate

    def write(self, session_id: str, turn: int, user_msg: str, answer, state: dict) -> list[dict]:
        # Deliberately inspect only user_msg; answer and state contain model/tool output.
        candidates = self._extract(user_msg or "")
        if not candidates:
            return []

        records = self.facts.setdefault(session_id, [])
        now = self._now().isoformat()
        updates: list[dict] = []

        for candidate in candidates:
            candidate = self._resolve_date_correction_key(session_id, candidate)
            matching = [
                fact for fact in records
                if fact.get("session_id") == session_id
                and fact.get("category") == candidate.category
                and fact.get("key") == candidate.key
                and fact.get("status") in {"active", "conflicting"}
            ]
            same_value = next(
                (fact for fact in matching
                 if fact.get("value", "").casefold() == candidate.value.casefold()),
                None,
            )
            if same_value is not None:
                if candidate.correction:
                    same_value["status"] = "active"
                    same_value["valid"] = True
                    for previous in matching:
                        if previous is same_value:
                            continue
                        previous["status"] = "superseded"
                        previous["valid"] = False
                        previous["superseded_by"] = same_value["fact_id"]
                updates.append({
                    "turn": turn,
                    "action": "corrected" if candidate.correction else "unchanged",
                    "category": candidate.category, "key": candidate.key,
                    "fact_id": same_value["fact_id"],
                    "superseded_fact_ids": [
                        fact["fact_id"] for fact in matching
                        if fact is not same_value and candidate.correction
                    ],
                })
                continue

            if candidate.correction:
                new_fact = self._new_fact(session_id, turn, candidate, now)
                for previous in matching:
                    previous["status"] = "superseded"
                    previous["valid"] = False
                    previous["superseded_by"] = new_fact["fact_id"]
                records.append(new_fact)
                updates.append({
                    "turn": turn, "action": "corrected" if matching else "added",
                    "category": candidate.category, "key": candidate.key,
                    "fact_id": new_fact["fact_id"],
                    "superseded_fact_ids": [fact["fact_id"] for fact in matching],
                })
                continue

            active_or_conflicting = [
                fact for fact in matching
                if fact.get("status") in {"active", "conflicting"}
            ]
            if active_or_conflicting:
                for previous in active_or_conflicting:
                    previous["status"] = "conflicting"
                    previous["valid"] = False
                new_fact = self._new_fact(session_id, turn, candidate, now, "conflicting")
                records.append(new_fact)
                updates.append({
                    "turn": turn, "action": "conflict",
                    "category": candidate.category, "key": candidate.key,
                    "fact_id": new_fact["fact_id"],
                    "conflicting_fact_ids": [
                        fact["fact_id"] for fact in active_or_conflicting
                    ],
                })
                continue

            new_fact = self._new_fact(session_id, turn, candidate, now)
            records.append(new_fact)
            updates.append({
                "turn": turn, "action": "added",
                "category": candidate.category, "key": candidate.key,
                "fact_id": new_fact["fact_id"],
            })

        return updates

    def _score(
        self,
        fact: dict,
        query_embedding: dict[str, float],
        now: datetime,
    ) -> dict[str, float]:
        last_accessed = fact.get("last_accessed_at") or fact["created_at"]
        delta_hours = max(0.0, (now - _timestamp(last_accessed)).total_seconds() / 3600.0)
        recency = self.RECENCY_DECAY_PER_HOUR ** delta_hours
        importance = float(fact["importance"]) / 10.0
        relevance = _cosine(
            fact.get("embedding")
            or _fact_embedding(fact["category"], fact["key"], fact["value"]),
            query_embedding,
        )
        score = (
            self.ALPHA * recency
            + self.BETA * importance
            + self.GAMMA * relevance
        )
        return {
            "recency": recency,
            "importance": importance,
            "relevance": relevance,
            "score": score,
        }

    @staticmethod
    def _line(fact: dict) -> str:
        return f"- {fact['category']} ({fact['key']}): {fact['value']}"

    def read(
        self,
        session_id: str,
        query: str,
        budget_tokens: int,
        count_tokens: Callable[[str], int],
    ) -> MemoryRead:
        counts = {
            "candidates_seen": 0,
            "rejected_session_id": 0,
            "rejected_validity": 0,
            "rejected_status": 0,
            "category_mismatches": 0,
            "scored": 0,
            "threshold_accepted": 0,
            "rejected_threshold": 0,
            "rejected_budget": 0,
            "selected": 0,
        }
        candidate_details: list[dict[str, object]] = []
        diagnostics: dict[str, object] = {
            "query_categories": [],
            "budget_tokens": budget_tokens,
            **counts,
            "candidate_details": candidate_details,
        }
        self.last_read_diagnostics = diagnostics
        if budget_tokens <= 0:
            diagnostics["rejection"] = "non_positive_budget"
            return MemoryRead()

        query_embedding = _embedding(query)
        compatible_categories = _query_categories(query)
        diagnostics["query_categories"] = sorted(compatible_categories)
        now = self._now()
        eligible = []
        for fact in self.facts.get(session_id, []):
            counts["candidates_seen"] += 1
            detail: dict[str, object] = {
                "fact_id": fact.get("fact_id"),
                "category": fact.get("category"),
                "key": fact.get("key"),
                "value": fact.get("value"),
            }
            if fact.get("session_id") != session_id:
                counts["rejected_session_id"] += 1
                detail["rejection_reason"] = "session_id_mismatch"
                if len(candidate_details) < self.DIAGNOSTIC_CANDIDATE_LIMIT:
                    candidate_details.append(detail)
                continue
            if not fact.get("valid"):
                counts["rejected_validity"] += 1
                detail["rejection_reason"] = "invalid"
                if len(candidate_details) < self.DIAGNOSTIC_CANDIDATE_LIMIT:
                    candidate_details.append(detail)
                continue
            if fact.get("status") != "active":
                counts["rejected_status"] += 1
                detail["rejection_reason"] = "inactive_status"
                if len(candidate_details) < self.DIAGNOSTIC_CANDIDATE_LIMIT:
                    candidate_details.append(detail)
                continue
            category_compatible = (
                not compatible_categories
                or fact.get("category") in compatible_categories
            )
            if not category_compatible:
                counts["category_mismatches"] += 1
            components = self._score(fact, query_embedding, now)
            detail.update(category_compatible=category_compatible, **components)
            if len(candidate_details) < self.DIAGNOSTIC_CANDIDATE_LIMIT:
                candidate_details.append(detail)
            eligible.append((
                components["score"], category_compatible, fact, components, detail
            ))

        # Category compatibility is a stable tie-break only, never part of the score.
        eligible.sort(key=lambda item: (-item[0], not item[1]))
        counts["scored"] = len(eligible)
        threshold_eligible = []
        for score, category_compatible, fact, components, detail in eligible:
            if score >= self.min_score_threshold:
                detail["threshold_accepted"] = True
                counts["threshold_accepted"] += 1
                threshold_eligible.append(
                    (score, category_compatible, fact, components, detail)
                )
            else:
                detail["threshold_accepted"] = False
                detail["rejection_reason"] = "below_threshold"
                counts["rejected_threshold"] += 1

        diagnostics.update(counts)
        if counts["candidates_seen"] > len(candidate_details):
            diagnostics["candidate_details_omitted"] = (
                counts["candidates_seen"] - len(candidate_details)
            )
        if not threshold_eligible:
            diagnostics["rejection"] = "no_candidate_met_threshold"
            return MemoryRead()

        selected: list[tuple[dict, dict[str, float], dict[str, object]]] = []
        lines: list[str] = []
        for _, _, fact, components, detail in threshold_eligible:
            proposed_lines = lines + [self._line(fact)]
            proposed_text = "\n".join(proposed_lines)
            if count_tokens(proposed_text) <= budget_tokens:
                selected.append((fact, components, detail))
                lines = proposed_lines
                detail["selected"] = True
            else:
                detail["selected"] = False
                detail["rejection_reason"] = "over_token_budget"
                counts["rejected_budget"] += 1

        if not selected:
            diagnostics.update(counts)
            diagnostics["rejection"] = "no_candidate_fit_budget"
            return MemoryRead()

        counts["selected"] = len(selected)
        diagnostics.update(counts)
        accessed_at = now.isoformat()
        items = []
        retrieval_hint_parts = []
        for fact, components, _ in selected:
            fact["last_accessed_at"] = accessed_at
            items.append({
                "fact_id": fact["fact_id"],
                "category": fact["category"],
                "key": fact["key"],
                "value": fact["value"],
                "source_turn": fact["source_turn"],
                **components,
            })
            retrieval_hint_parts.append(fact["value"])

        return MemoryRead(
            text="\n".join(lines),
            doc_ids=[],
            items=items,
            retrieval_hint=" ".join(retrieval_hint_parts),
        )

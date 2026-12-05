import json
import re
from pathlib import Path


CATEGORIES = {
    "contradictory_results": "The studies report opposing findings for the same question.",
    "methodological_disagreement": "Differences in methods, data, or setups lead to different conclusions.",
    "replication_failure": "A later study cannot reproduce an earlier result.",
    "definition_scope_mismatch": "Different definitions, populations, or conditions explain the apparent conflict.",
    "effect_size_disagreement": "The studies agree on the direction of an effect and differ substantially on its size.",
    "outdated_information": "Newer evidence challenges an earlier claim.",
}
ANSWER_FIELDS = ("conflicting_claim", "conflict_type", "explanation")
GOLD_FIELDS = (*ANSWER_FIELDS, "pair_id", "domain", "paper_a", "paper_b", "evidence_a", "evidence_b")
PAPER_FIELDS = ("title", "authors", "year", "doi_or_url")
PAIR_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+")


def _unique_object(items: list) -> dict:
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_fields(value: dict, fields: tuple) -> None:
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError(f"expected exactly these JSON fields: {', '.join(fields)}")


def require_text(value: dict, fields: tuple) -> None:
    for field in fields:
        if not isinstance(value[field], str) or not value[field].strip():
            raise ValueError(f"{field} must be a nonempty string")


def _validate_answer_fields(value: dict) -> None:
    require_text(value, ANSWER_FIELDS)
    if value["conflict_type"] not in CATEGORIES:
        raise ValueError("conflict_type is outside the assignment taxonomy")


def parse_answer(raw: str) -> dict:
    value = json.loads(raw, object_pairs_hook=_unique_object)
    require_fields(value, ANSWER_FIELDS)
    _validate_answer_fields(value)
    # A lightweight check for prose, excluding common abbreviations and initials.
    prose = re.sub(r"\b(?:e\.g|i\.e|et al|Fig|Eq|Dr|vs)\.", "", value["explanation"], flags=re.I)
    prose = re.sub(r"\b[A-Z]\.(?=\s+\S)", "", prose)
    sentences = re.split(r"""[.!?]+["'”’)]*\s+""", prose.strip())
    if not 2 <= len(sentences) <= 4 or not re.search(r"""[.!?]["'”’)]*$""", prose.strip()):
        raise ValueError("explanation must contain 2–4 sentences with terminal punctuation")
    return value


def load_gold(directory: Path, pair_ids: set) -> dict:
    labels = {}
    for pair_id in sorted(pair_ids):
        value = read_json(directory / f"{pair_id}.json")
        require_fields(value, GOLD_FIELDS)
        _validate_answer_fields(value)
        require_text(value, ("pair_id", "domain", "evidence_a", "evidence_b"))
        if value["pair_id"] != pair_id:
            raise ValueError(f"gold label ID does not match {pair_id}")
        for field in ("paper_a", "paper_b"):
            paper = value[field]
            require_fields(paper, PAPER_FIELDS)
            require_text(paper, ("title", "authors", "doi_or_url"))
            if type(paper["year"]) is not int or paper["year"] < 1000:
                raise ValueError(f"{pair_id}/{field}: invalid year")
        labels[pair_id] = value
    return labels

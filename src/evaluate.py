import csv
from pathlib import Path

from .prompts import STRATEGIES
from .schema import ANSWER_FIELDS, load_gold, read_json


MANUAL = ("type_correct", "claim_correct", "explanation_score", "rationale")
FIELDS = (
    "run_id", "pair_id", "strategy", "status", "attempt_path", "error",
    *(f"gold_{name}" for name in ANSWER_FIELDS), "evidence_a", "evidence_b",
    *(f"model_{name}" for name in ANSWER_FIELDS), "exact_type_match", *MANUAL,
)


def worksheet(run_dir: Path, gold_dir: Path, output: Path, pair_ids: set) -> None:
    run = read_json(run_dir / "run.json")
    if run["mode"] != "live" or "finished_at" not in run:
        raise ValueError("the worksheet requires a finished live run")
    if set(run["pair_ids"]) != pair_ids or tuple(run["strategies"]) != STRATEGIES:
        raise ValueError("the live run does not cover the expected pairs and strategies")
    labels = load_gold(gold_dir, pair_ids)
    rows = []
    for pair_id in sorted(pair_ids):
        label = labels[pair_id]
        for strategy in STRATEGIES:
            attempt = Path(pair_id) / strategy
            record = read_json(run_dir / attempt / "attempt.json")
            answer = read_json(run_dir / attempt / "answer.json") if record["status"] == "ok" else {}
            rows.append({
                "run_id": run["run_id"], "pair_id": pair_id, "strategy": strategy,
                "status": record["status"], "attempt_path": attempt.as_posix(),
                "error": record.get("error", ""),
                **{f"gold_{name}": label[name] for name in ANSWER_FIELDS},
                "evidence_a": label["evidence_a"], "evidence_b": label["evidence_b"],
                **{f"model_{name}": answer.get(name, "") for name in ANSWER_FIELDS},
                "exact_type_match": ("yes" if answer["conflict_type"] == label["conflict_type"]
                                     else "no") if answer else "",
            })
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def evaluated_rows(path: Path, pair_ids: set) -> list:
    expected = {(pair_id, strategy) for pair_id in pair_ids for strategy in STRATEGIES}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or ()):
            raise ValueError("expected an evaluation worksheet")
        rows = list(reader)
    actual = {(row["pair_id"], row["strategy"]) for row in rows}
    run_ids = {row["run_id"] for row in rows}
    if actual != expected or len(rows) != len(expected) or len(run_ids) != 1 or "" in run_ids:
        raise ValueError("expected one row per pair/strategy from one run")
    for row in rows:
        if (
            row["type_correct"] not in {"yes", "no"}
            or row["claim_correct"] not in {"yes", "no"}
            or row["explanation_score"] not in {"1", "2", "3", "4", "5"}
        ):
            raise ValueError(f"{row['pair_id']}/{row['strategy']}: fill in the three manual fields")
    return sorted(rows, key=lambda row: (row["pair_id"], row["strategy"]))


def comparison_table(path: Path, pair_ids: set) -> str:
    lines = [
        "| Pair | Strategy | Status | Type correct | Claim correct | Explanation (1–5) |",
        "| --- | --- | --- | --- | --- | ---: |",
    ]
    for row in evaluated_rows(path, pair_ids):
        fields = ("pair_id", "strategy", "status", *MANUAL[:3])
        lines.append("| " + " | ".join(row[key] for key in fields) + " |")
    return "\n".join(lines)

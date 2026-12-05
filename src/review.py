import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from .evaluate import MANUAL, worksheet
from .gemini_provider import MODEL
from .prompts import STRATEGIES
from .schema import read_json


REVIEW_ARCHIVE = Path("local_review/REVIEW_GATE_2.zip")


def package_review(run_dir: Path, pair_ids: set) -> Path:
    directory = run_dir.resolve()
    if directory.parent != Path("results/live").resolve():
        raise ValueError("use a run directory under results/live")
    run = read_json(directory / "run.json")
    if (run.get("run_id") != directory.name or run.get("mode") != "live"
            or run.get("provider") != "google-gemini" or run.get("model") != MODEL
            or not run.get("finished_at")):
        raise ValueError("the review package requires a finished Gemini study run")
    if REVIEW_ARCHIVE.exists():
        raise FileExistsError(f"review archive already exists: {REVIEW_ARCHIVE}")

    gold_dir = Path("gold_labels")
    sheet = directory / "evaluation.csv"
    if not sheet.exists():
        worksheet(directory, gold_dir, sheet, pair_ids)
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(pair_id, strategy) for pair_id in pair_ids for strategy in STRATEGIES}
    if (len(rows) != len(expected)
            or {(row.get("pair_id"), row.get("strategy")) for row in rows} != expected
            or any(row.get("run_id") != run["run_id"] for row in rows)
            or any(row.get(field) != "" for row in rows for field in MANUAL)):
        raise ValueError("the review archive requires a blank manual worksheet for this run")

    files = [
        Path("README.md"), Path("local_review/WORK_LOG.md"),
        Path("local_review/proposed_model_config.json"),
        *(gold_dir / f"{pair_id}.json" for pair_id in sorted(pair_ids)),
        directory / "run.json", sheet,
    ]
    for pair_id, strategy in sorted(expected):
        attempt_dir = directory / pair_id / strategy
        record = read_json(attempt_dir / "attempt.json")
        if "finished_at" not in record:
            raise ValueError(f"{pair_id}/{strategy} has no finished attempt record")
        files.append(attempt_dir / "attempt.json")
        for name in ("response_body.txt", "raw.txt", "answer.json"):
            path = attempt_dir / name
            if path.is_file():
                files.append(path)

    with TemporaryDirectory(dir=REVIEW_ARCHIVE.parent) as temp:
        staged = Path(temp) / REVIEW_ARCHIVE.name
        with ZipFile(staged, "w", ZIP_DEFLATED) as archive:
            for path in files:
                relative = path.resolve().relative_to(Path.cwd().resolve())
                archive.write(path, relative.as_posix())
        with ZipFile(staged) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(files):
                raise OSError("the review ZIP failed its integrity check")
        staged.rename(REVIEW_ARCHIVE)
    return REVIEW_ARCHIVE

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

from .dataset import digest
from .prompts import STRATEGIES, render
from .provider import Provider, ProviderError
from .schema import parse_answer, write_json


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_experiment(pairs: list, provider: Provider, results: Path,
                   *, preflight: Optional[dict] = None) -> tuple:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
    directory = results / ("mock" if provider.is_mock else "live") / run_id
    directory.mkdir(parents=True, exist_ok=False)
    run = {
        "run_id": run_id,
        "mode": "mock" if provider.is_mock else "live",
        "started_at": timestamp(),
        "provider": provider.name,
        "model": provider.model,
        "parameters": provider.parameters,
        "tools": [],
        "shared_prompt": "shared-v1",
        "pair_ids": [pair.pair_id for pair in pairs],
        "strategies": list(STRATEGIES),
    }
    if preflight is not None:
        run["preflight"] = preflight
    write_json(directory / "run.json", run)
    failures = 0
    returned_models = set()
    for pair in pairs:
        for strategy in STRATEGIES:
            prompt = render(pair, strategy)
            attempt = directory / pair.pair_id / strategy
            attempt.mkdir(parents=True)
            record = {
                "pair_id": pair.pair_id,
                "strategy": strategy,
                "paper_a_sha256": digest(pair.paper_a),
                "paper_b_sha256": digest(pair.paper_b),
                "input_sha256": digest(pair.input_block()),
                "prompt_sha256": digest(prompt),
                "started_at": timestamp(),
            }
            write_json(attempt / "attempt.json", {**record, "status": "started"})
            try:
                response = provider.complete(prompt)
            except ProviderError as error:
                if error.raw is not None:
                    (attempt / "raw.txt").write_bytes(error.raw.encode("utf-8"))
                body = error.response_body
                record.update(status=error.status, error=str(error))
                if error.metadata is not None:
                    record["response_metadata"] = error.metadata
                failures += 1
            else:
                (attempt / "raw.txt").write_bytes(response.text.encode("utf-8"))
                body = response.response_body
                record["response_metadata"] = response.metadata
                try:
                    answer = parse_answer(response.text)
                except ValueError as error:
                    record.update(status="invalid_output", error=str(error))
                    failures += 1
                else:
                    write_json(attempt / "answer.json", answer)
                    record["status"] = "ok"
            if body is not None:
                (attempt / "response_body.txt").write_bytes(body)
            model = record.get("response_metadata", {}).get("model")
            if isinstance(model, str) and model:
                returned_models.add(model)
            write_json(attempt / "attempt.json", {**record, "finished_at": timestamp()})
    write_json(directory / "run.json", {
        **run, "finished_at": timestamp(), "failures": failures,
        "returned_models": sorted(returned_models),
    })
    return directory, failures

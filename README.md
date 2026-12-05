# Detecting Scientific Conflicts with Prompting

Assignment 1 compares a direct zero-shot prompt with a structured comparison prompt on three real-time systems paper pairs. Both strategies use the same two abstracts, category definitions, and JSON contract. The CLI supports local input preparation, synthetic testing, live Gemini requests, and manual evaluation.

The [report](report/report.pdf) analyzes six genuine Gemini responses. The approved judgments give 3/6 for conflict type, 4/6 for the conflicting claim, and a mean explanation score of 3.00/5.

## Paper pairs

| Pair | Paper A | Paper B |
| --- | --- | --- |
| 1 | Zuepke et al. (2024), [MemPol: polling-based microsecond-scale per-core memory bandwidth regulation](https://doi.org/10.1007/s11241-024-09422-8) | Chen, Yun, and Mancuso (2026), [Revisiting MemGuard Overhead: A Reproduction Report](https://arxiv.org/abs/2609.04547v1), arXiv v1 |
| 2 | Shi and Burns (2008), [Real-Time Communication Analysis for On-Chip Networks with Wormhole Switching](https://doi.org/10.1109/NOCS.2008.4492735) | Indrusiak, Burns, and Nikolić (2016), [Analysis of buffering effects on hard real-time priority-preemptive wormhole networks](https://arxiv.org/abs/1606.02942v1), arXiv v1 |
| 3 | Radojković et al. (2012), [On the Evaluation of the Impact of Shared Resources in Multithreaded COTS Processors in Time-Critical Environments](https://doi.org/10.1145/2086696.2086713) | Carletti et al. (2025), [Taking a closer look at memory interference effects in commercial-off-the-shelf multicore SoCs](https://doi.org/10.1016/j.sysarc.2025.103487) |

## Repository structure

- [data/pairs](data/pairs) records PDF versions, download links, extraction markers and hashes. [gold_labels](gold_labels) contains complete paper metadata, evidence locators and reference answers.
- [prompts](prompts) contains both strategy templates and shared instructions. [src](src) implements extraction, rendering, providers, execution and evaluation. [tests](tests) covers the workflow and mocked API calls.
- [results/assignment1](results/assignment1/20261204T190705Z-2618852bb708) contains the six genuine response bodies, extracted answer text, parsed JSON, metadata, and the completed evaluation.
- [report](report) contains the PDF, editable HTML, and report generator. Local mock and scratch live runs go under `results/mock/` and `results/live/`.

## Setup and smoke test

Python 3.11 or newer is recommended. Run from the project root. The providers and unit tests use the standard library. The pinned PyMuPDF dependency extracts the abstracts and builds the report.

PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.cli mock
```

Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m src.cli mock
```

The mock command uses three synthetic pairs and a fixed synthetic response. It requires no credentials or PDFs. It writes six attempts under `results/mock/<run-id>/`.

## Reproduce the inputs and inspect prompts

1. Use the [input manifests](data/pairs) to obtain the six listed versions. Save each PDF under its manifest filename in `local_sources/`. For Pair 3 Paper B, use the download link on [the university repository record](https://iris.unimore.it/handle/11380/1387328) or the [publisher PDF hosted by the university](https://iris.unimore.it/retrieve/60759b80-f2ed-4c69-ac04-bddc42b53481/1-s2.0-S1383762125001596-main.pdf). The public PDF was verified in a web reader. The download returned HTTP 403 to the local script, so use the browser link if automation fails.
2. With the environment activated, use the commands below. You can also substitute the environment's Python executable from the setup examples.

```text
python -m src.cli extract
python -m src.cli validate --inputs
python -X utf8 -m src.cli preview nigam-pair1 direct-v1
python -X utf8 -m src.cli preview nigam-pair1 structured-v1
```

Extraction checks each PDF's SHA-256, reads the first page with the pinned PyMuPDF version, and takes the text between the manifest's start and end markers. It normalizes Unicode and line wrapping, verifies the SHA-256 of each UTF-8 abstract, and writes it to `local_sources/abstracts/`. If a public copy of the listed version has different PDF bytes, run `python -m src.cli extract --allow-matching-abstracts`. This logs the PDF mismatch and still requires the approved abstract hash to match exactly. The Saarland University download for Pair 3 Paper A was verified to have the same normalized abstract. The prompts contain the abstract bodies in labeled Paper A and Paper B blocks.

The exact prompt instructions are in [the prompt files](prompts).

The repository distributes links and extraction instructions for all six papers. Pair 1 A, Pair 1 B and Pair 3 B are marked [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The York-hosted PDF for Pair 2 A had no public republication grant identified, Pair 2 B lists [arXiv's non-exclusive distribution licence](https://arxiv.org/licenses/nonexclusive-distrib/1.0/), and Pair 3 A's ACM notice limits general redistribution. [Pair 1 A rights](https://link.springer.com/article/10.1007/s11241-024-09422-8#rightslink) · [Pair 1 B licence record](https://arxiv.org/abs/2609.04547v1) · [Pair 3 B licence record](https://iris.unimore.it/handle/11380/1387328)

## Run the approved live experiment

The CLI checks the included gold labels locally and sends only the rendered prompt with the two abstracts to the Gemini Developer API. Reproducing the report or reviewing the saved run requires no API key.

Google lists free standard input and output for `gemini-3.1-flash-lite`. In Google AI Studio, confirm that the key belongs to a **Free Tier** project with no active Cloud Billing account. Check that the project shows access to this model and enough remaining request and token quota for the six consecutive requests. Stop if the project requires billing or lacks free quota. [Model pricing](https://aistudio.google.com/docs/pricing#gemini-3.1-flash-lite) · [Projects](https://aistudio.google.com/projects) · [Rate limits](https://aistudio.google.com/rate-limit)

Set `GEMINI_API_KEY` in the environment of the process that runs the CLI. The example file lists the variable name. The CLI reads the process environment directly.

PowerShell

```powershell
$geminiSecret = Read-Host "Gemini API key" -AsSecureString
$geminiKeyPointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($geminiSecret)
try {
    $env:GEMINI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($geminiKeyPointer)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($geminiKeyPointer)
    Remove-Variable geminiSecret, geminiKeyPointer
}
```

Bash

```bash
read -rsp 'Gemini API key: ' GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
```

In the same shell, with the virtual environment active or using its Python executable, run the checks below. The access check retrieves model metadata and checks for `generateContent`. It sends no study input. Free-tier status and available quota come from the project dashboard.

```text
python -m src.cli validate --inputs --gold-dir gold_labels
python -m src.cli check-api
```

To reproduce the experimental procedure, run one six-attempt batch after confirming Free Tier eligibility. The live command repeats the model lookup before sending prompts.

```text
python -m src.cli live --confirm --free-tier-verified
```

The Gemini REST API requests use `gemini-3.1-flash-lite`, `MINIMAL` thinking, one candidate, and up to 500 output tokens. External tools and Google Search grounding are disabled. The prompt requests JSON and the CLI validates the output. The six requests have independent contexts and share the same model settings. There are zero automatic retries and no provider or model fallback. Reruns may produce different responses. [Model documentation](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) · [REST reference](https://aistudio.google.com/api-reference/generate-content)

The CLI prints a new `results/live/<run-id>/` directory. `run.json` records the settings, successful model lookup, operator confirmation of Free Tier, and returned model versions. Each pair/strategy directory contains `attempt.json` with timestamps, input and prompt hashes, status, token usage and model metadata when returned, and error details when applicable. `response_body.txt` preserves the API body with any echo of the submitted credential redacted. `raw.txt` stores extracted model text. `answer.json` appears when that text passes validation. Failed attempts, including quota errors, are preserved and give the run a nonzero exit status. A model lookup failure exits before creating a run.

Clear the variable when finished using `Remove-Item Env:GEMINI_API_KEY` in PowerShell or `unset GEMINI_API_KEY` in Bash.

The optional [OpenAI adapter](src/openai_provider.py) remains available for future assignments through the Python provider interface. The Assignment 1 live CLI uses Gemini exclusively. Both adapters use Python's standard-library HTTPS transport.

## Evaluate a finished live run

Generate one row per pair and strategy for a new run. In the worksheet, manually judge the predicted type and claim against the gold answer using `yes` or `no`, and score explanation quality from 1 to 5. A rationale can be added in the last column. Use the exact category match as a comparison aid.

```text
python -m src.cli worksheet results/live/RUN_ID results/live/RUN_ID/evaluation.csv
python -X utf8 -m src.cli comparison results/live/RUN_ID/evaluation.csv
```

## Reproduce the submitted table and report

```text
python -X utf8 -m src.cli comparison results/assignment1/20261204T190705Z-2618852bb708/evaluation.csv
python -m report.generate
```

The report generator reads the archived manual judgments and the exact prompt templates. It writes `report/report.pdf` from `report/report_source.html` without model access.

The comparison covers one model, three selected pairs and one response per strategy per pair. Abstracts omit numerical and methodological evidence needed to judge some disputes. Model availability, quota, and responses can vary over time. The saved run and approved evaluation are the basis for the reported results.

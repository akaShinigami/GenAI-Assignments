import argparse
from pathlib import Path
import sys

from .dataset import extract_abstracts, load_pairs, manifests
from .evaluate import comparison_table, worksheet
from .experiment import run_experiment
from .gemini_provider import GeminiProvider
from .prompts import STRATEGIES, render
from .provider import MockProvider, ProviderError, synthetic_pairs
from .review import REVIEW_ARCHIVE, package_review
from .schema import load_gold, read_json


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description="Assignment 1 scientific conflict prompting")
    commands = parser.add_subparsers(dest="command", required=True)
    extract = commands.add_parser("extract", help="extract and hash-check the six local abstracts")
    extract.add_argument("--source-dir", type=Path, default=Path("local_sources"))
    extract.add_argument("--allow-matching-abstracts", action="store_true",
                         help="allow another PDF copy only when its extracted abstract matches exactly")
    check = commands.add_parser("validate", help="validate the manifest and optional local inputs and gold labels")
    check.add_argument("--inputs", action="store_true")
    check.add_argument("--gold-dir", type=Path)
    preview = commands.add_parser("preview", help="print a prompt using only the two local abstracts")
    preview.add_argument("pair_id")
    preview.add_argument("strategy", choices=STRATEGIES)
    commands.add_parser("mock", help="exercise the workflow on three synthetic pairs")
    commands.add_parser("check-api", help="check Gemini model access without sending paper text")
    live = commands.add_parser("live", help="run the six Gemini requests after approval")
    live.add_argument("--confirm", action="store_true", help="confirm authorization for one live run")
    live.add_argument("--free-tier-verified", action="store_true",
                      help="confirm this key's project has free-tier quota and no active billing")
    live.add_argument("--review-package", action="store_true",
                      help="create the manual worksheet and Gate 2 ZIP after the run")
    package = commands.add_parser("review-package", help="package an existing run without sending requests")
    package.add_argument("run", type=Path)
    sheet = commands.add_parser("worksheet", help="create a blank manual worksheet from a finished live run")
    sheet.add_argument("run", type=Path)
    sheet.add_argument("output", type=Path)
    table = commands.add_parser("comparison", help="print a Markdown table from a completed manual worksheet")
    table.add_argument("worksheet", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "mock":
            directory, failures = run_experiment(synthetic_pairs(), MockProvider(), Path("results"))
            print(f"Synthetic mock run: {directory} ({failures} failures)")
            return int(bool(failures))
        if args.command == "check-api":
            provider = GeminiProvider()
            provider.check_access()
            print(f"Gemini model lookup succeeded for {provider.model}. Check project quota in AI Studio.")
            return 0
        if args.command == "live" and not args.confirm:
            raise ValueError("the live command requires --confirm after experiment approval")
        if args.command == "live" and not args.free_tier_verified:
            raise ValueError("verify the project's free tier and quota in AI Studio before passing --free-tier-verified")
        entries = manifests(Path("data/pairs"))
        input_dir = Path("local_sources/abstracts")
        if args.command == "extract":
            extract_abstracts(entries, args.source_dir, input_dir,
                              allow_matching_abstracts=args.allow_matching_abstracts)
            print(f"Extracted and verified six abstracts in {input_dir}")
        elif args.command == "validate":
            if args.inputs:
                load_pairs(entries, input_dir)
            if args.gold_dir:
                load_gold(args.gold_dir, set(entries))
            print(f"Validated {len(entries)} manifests"
                  + (", six abstracts" if args.inputs else "")
                  + (", and three gold-label JSON files (schema only)" if args.gold_dir else ""))
        elif args.command == "preview":
            pairs = {pair.pair_id: pair for pair in load_pairs(entries, input_dir)}
            if args.pair_id not in pairs:
                raise ValueError(f"unknown pair: {args.pair_id}")
            print(render(pairs[args.pair_id], args.strategy), end="")
        elif args.command == "live":
            if args.review_package:
                if REVIEW_ARCHIVE.exists():
                    raise ValueError("the Gate 2 ZIP already exists")
                if any(Path("results/live").glob("*/run.json")):
                    raise ValueError("a study run already exists. Review it or use review-package")
            load_gold(Path("gold_labels"), set(entries))
            pairs = load_pairs(entries, input_dir)
            provider = GeminiProvider()
            model_info = provider.check_access()
            directory, failures = run_experiment(pairs, provider, Path("results"), preflight={
                "model_lookup": model_info,
                "free_tier_and_quota": "confirmed by the operator in Google AI Studio",
            })
            print(f"Gemini live run: {directory} ({failures} failed attempts)")
            if args.review_package:
                print(f"Created review archive: {package_review(directory, set(entries))}")
            returned_models = read_json(directory / "run.json")["returned_models"]
            if len(returned_models) > 1:
                print("Error: Gemini reported multiple model versions in this run.", file=sys.stderr)
                return 1
            return int(bool(failures))
        elif args.command == "review-package":
            print(f"Created review archive: {package_review(args.run, set(entries))}")
        elif args.command == "worksheet":
            worksheet(args.run, Path("gold_labels"), args.output, set(entries))
            print(f"Created worksheet: {args.output}")
        elif args.command == "comparison":
            print(comparison_table(args.worksheet, set(entries)))
    except (OSError, ValueError, ImportError, ProviderError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

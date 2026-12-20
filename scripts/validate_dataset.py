"""Validate legacy or v2 JSONL annotations across all splits."""

import argparse
from collections import Counter

from five_s_assist.dataset.registry import DomainRegistry
from five_s_assist.dataset.schema import json_lines
from five_s_assist.dataset.validation import validate_dataset
from five_s_assist.validation import validate


def add_arguments(parser):
    parser.add_argument("--annotations", default="data/annotations/samples.jsonl")
    parser.add_argument("--schema-only", action="store_true", help="Skip image existence and hashing")
    parser.add_argument("--manifest", help="Optional image provenance JSONL")
    parser.add_argument("--domain", nargs=3, action="append", metavar=("WORKSPACE", "INSTRUCTIONS", "RULES"),
                        help="Repeat for each versioned domain snapshot")


def run_v2(args):
    registry = DomainRegistry.from_files(args.domain)
    return validate_dataset(args.annotations, registry, not args.schema_only, args.manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--schema", choices=("auto", "legacy", "2.0"), default="auto")
    args = parser.parse_args()
    try:
        schema = args.schema
        if schema == "auto":
            first = next(json_lines(args.annotations), {})
            schema = "2.0" if "schema_version" in first or "semantic_group" in first else "legacy"
        if schema == "legacy":
            if args.domain or args.manifest:
                parser.error("--domain and --manifest require schema 2.0")
            errors, counts = validate(args.annotations, not args.schema_only)
        else:
            report = run_v2(args)
            errors = report.errors
            counts = Counter((item.metadata["split"], item.question.id) for item in report.items)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    for (split, label), count in sorted(counts.items()):
        print(f"{split:5} {label:24} {count}")
    for error in errors:
        print(error)
    print(f"Validated records: {sum(counts.values())}; errors: {len(errors)}")
    return 1 if errors or not counts else 0


if __name__ == "__main__":
    raise SystemExit(main())

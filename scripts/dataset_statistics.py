"""Print overall and per-split statistics for v2 annotations."""

import argparse
import json
import sys

from five_s_assist.dataset.statistics import statistics
from validate_dataset import add_arguments, run_v2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    try:
        report = run_v2(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(statistics(report), indent=2, ensure_ascii=False))
    for error in report.errors:
        print(error, file=sys.stderr)
    return int(bool(report.errors))


if __name__ == "__main__":
    raise SystemExit(main())

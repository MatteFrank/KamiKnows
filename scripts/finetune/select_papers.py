"""Draw a random list of arXiv papers by primary category and submission date (e.g. a held-out set).

Example (login node, uses the arXiv API):
    python scripts/finetune/select_papers.py --group hep-ex=90 --group hep-ph=90 --group physics.ins-det=45 \\
        --date-from 20260101 --date-to 20261217 --seed 2026 \\
        --exclude data/input/arxiv_ids_higgs30.txt data/input/arxiv_ids_fastcalo23.txt \\
        --ids-file data/input/arxiv_ids_heldout2026.txt --output-dir outputs/selection_heldout2026
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kamiknows.finetune.selection import run_selection


def quota(value: str) -> tuple[str, int]:
    category, _, count = value.partition("=")
    if not category or not count.isdigit() or int(count) < 1:
        raise argparse.ArgumentTypeError(f"expected <category>=<count>, got {value!r}")
    return category, int(count)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", type=quota, action="append", required=True,
                        help="primary arXiv category and how many papers to draw, e.g. hep-ex=90 (repeatable)")
    parser.add_argument("--date-from", required=True, help="first submission date, YYYYMMDD")
    parser.add_argument("--date-to", required=True, help="last submission date, YYYYMMDD (inclusive)")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-pages", type=int, default=4,
                        help="drop papers whose arXiv comment gives fewer pages (default: 4)")
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="id lists whose papers are never drawn")
    parser.add_argument("--ids-file", type=Path, required=True, help="new id list to write")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=120, help="per HTTP request (default: 120)")
    args = parser.parse_args(argv)
    try:
        summary = run_selection(quotas=dict(args.group), date_from=args.date_from, date_to=args.date_to,
                                seed=args.seed, min_pages=args.min_pages, exclude_files=args.exclude,
                                output_dir=args.output_dir, ids_file=args.ids_file,
                                timeout_seconds=args.timeout_seconds)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"selection failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
main.py
-------
CLI entry-point for the UPI Payment Screenshot Extractor.

Usage:
    python main.py <image_path> [--pretty]

Example:
    python main.py receipt.png --pretty
"""

import argparse
import json
import sys

from extractor import process_payment_screenshot


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract structured payment info from a UPI screenshot."
    )
    parser.add_argument(
        "image_path",
        help="Path to the UPI payment screenshot image.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        default=False,
        help="Pretty-print the JSON output.",
    )
    args = parser.parse_args()

    try:
        result = process_payment_screenshot(args.image_path)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"[ERROR] Unexpected error: {exc}", file=sys.stderr)
        sys.exit(2)

    indent = 2 if args.pretty else None
    print(json.dumps(result, indent=indent, ensure_ascii=False))


if __name__ == "__main__":
    main()

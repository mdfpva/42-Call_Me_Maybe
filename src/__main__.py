"""Command-line entry point for the function-calling tool."""

import argparse
import sys
from pathlib import Path

from .io import load_functions, load_tests


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Translate natural-language prompts into function calls."
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="Path to the prompts JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calls.json"),
        help="Path where the function calls JSON will be written.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the command-line interface."""
    args = parse_args()
    try:
        functions = load_functions(args.functions_definition)
        tests = load_tests(args.input)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Loaded {len(functions)} functions and {len(tests)} test cases.")
    print(f"Output will be written to {args.output}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

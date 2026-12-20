"""Command-line entry point for the function-calling tool."""

import argparse
import sys
import time
from pathlib import Path

from .io import ProjectIO
from .pipeline import FunctionCallPipeline

__all__ = ["Cli"]


class Cli:
    """Command-line application."""

    @staticmethod
    def parse_args() -> argparse.Namespace:
        """Parse command-line arguments."""
        parser = argparse.ArgumentParser(
            description=(
                "Translate natural-language prompts into function calls."
            )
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

    def run(self) -> int:
        """Run the command-line interface."""
        args = self.parse_args()
        started = time.perf_counter()
        try:
            functions = ProjectIO.load_functions(
                args.functions_definition
            )
            tests = ProjectIO.load_tests(args.input)
            calls = (
                FunctionCallPipeline(functions).run(tests) if tests else []
            )
            ProjectIO.write_calls(args.output, calls)
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        elapsed = time.perf_counter() - started
        print(
            f"Wrote {len(calls)} function call(s) to {args.output} "
            f"in {elapsed:.1f}s."
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(Cli().run())

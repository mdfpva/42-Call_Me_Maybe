import json
import os
from pathlib import Path
import tempfile

from .models import (
    FunctionDefinition,
    FunctionCall,
    TestCase
)

__all__ = [
    "load_functions",
    "load_tests",
    "write_calls"
]


def load_functions(path: Path) -> list[FunctionDefinition]:
    """Read and validate function definitions from a JSON file."""

    raw_data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(raw_data, list):
        raise ValueError(
            f"Expected a top-level JSON list in {path}, "
            f"got {type(raw_data).__name__}."
        )

    functions = [FunctionDefinition.model_validate(item) for item in raw_data]

    seen_names: set[str] = set()
    for func in functions:
        if func.name in seen_names:
            raise ValueError(
                f"Duplicate function name found in {path}: '{func.name}'."
            )
        seen_names.add(func.name)

    return functions


def load_tests(path: Path) -> list[TestCase]:
    """Read and validate test cases from a JSON file."""

    raw_data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(raw_data, list):
        raise ValueError(
            f"Expected a top-level JSON list in {path}, "
            f"got {type(raw_data).__name__}."
        )

    return [TestCase.model_validate(item) for item in raw_data]


def write_calls(
    path: Path,
    calls: list[FunctionCall],
) -> None:
    """Atomically write function calls to a JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [call.model_dump() for call in calls]

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            json.dump(
                payload,
                tmp_file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

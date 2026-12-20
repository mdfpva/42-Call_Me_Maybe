"""End-to-end function-calling pipeline."""

import json
import sys
from importlib.util import find_spec
from typing import Any

from llm_sdk import Small_LLM_Model

from .decoder import ConstrainedDecoder, DecodingError
from .grammar import Grammar
from .models import FunctionCall, FunctionDefinition, TestCase
from .prompting import PromptBuilder
from .vocab import Vocab

__all__ = ["FunctionCallPipeline"]


class FunctionCallPipeline:
    """Translate prompts into validated function calls."""

    DEFAULT_MODEL = "Qwen/Qwen3-0.6B"

    def __init__(self, functions: list[FunctionDefinition]) -> None:
        """Load the model and prepare the constrained decoder."""
        if not functions:
            raise ValueError(
                "functions definition file is empty; cannot select a function"
            )
        self.functions = functions
        # The SDK uses device_map="auto" on CUDA, which requires accelerate.
        # Without accelerate, force CPU instead of adding another dependency.
        device = "cpu" if find_spec("accelerate") is None else None
        self.model = Small_LLM_Model(self.DEFAULT_MODEL, device=device)
        vocab = Vocab.from_model(self.model)
        self.decoder = ConstrainedDecoder(self.model, vocab)

    def run(self, tests: list[TestCase]) -> list[FunctionCall]:
        """Translate every test prompt into a validated function call."""
        if not tests:
            return []

        calls: list[FunctionCall] = []
        for test in tests:
            try:
                calls.append(self._process(test))
            except (DecodingError, ValueError) as exc:
                print(
                    "warning: using fallback for prompt "
                    f"{test.prompt!r}: {exc}",
                    file=sys.stderr,
                )
                calls.append(self._fallback_call(test.prompt))
        return calls

    def _process(self, test: TestCase) -> FunctionCall:
        """Select a function and extract its parameters for one prompt."""
        function = self._select_function(test.prompt)
        parameters = self._extract_parameters(test.prompt, function)
        return FunctionCall(
            prompt=test.prompt,
            name=function.name,
            parameters=parameters,
        )

    def _encode_prompt(self, text: str) -> list[int]:
        """Encode a prompt into a plain list of token IDs."""
        encoded = self.model.encode(text)
        return [int(token_id) for token_id in encoded[0].tolist()]

    def _select_function(self, prompt: str) -> FunctionDefinition:
        """Ask the constrained model to choose one of the functions."""
        selection_prompt = PromptBuilder.build_selection_prompt(
            prompt, self.functions
        )
        input_ids = self._encode_prompt(selection_prompt)
        names = [function.name for function in self.functions]
        chosen = self.decoder.generate_name(input_ids, names)
        for function in self.functions:
            if function.name == chosen:
                return function
        raise DecodingError(f"selected unknown function name: {chosen!r}")

    def _extract_parameters(
        self, prompt: str, function: FunctionDefinition
    ) -> dict[str, Any]:
        """Generate every required parameter value with its typed grammar."""
        parameters: dict[str, Any] = {}
        for param_name, spec in function.parameters.items():
            value_prompt = PromptBuilder.build_value_prompt(
                prompt, function, param_name, spec.type
            )
            input_ids = self._encode_prompt(value_prompt)
            grammar = Grammar.for_type(spec.type)
            max_steps = 24 if spec.type == "string" else 16
            raw = self.decoder.generate_value(
                input_ids, grammar, max_steps=max_steps
            )
            if spec.type == "string":
                text = raw.rstrip("\r\n")
                raw_json = f'"{text}' if text.endswith('"') else f'"{text}"'
                value: Any = self.parse_value("string", raw_json)
                if isinstance(value, str):
                    value = value.strip()
            else:
                value = self.parse_value(spec.type, raw)
            parameters[param_name] = value
        return parameters

    @staticmethod
    def parse_value(value_type: str, raw: str) -> Any:
        """Parse a generated JSON value and normalise it to its type."""
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON value {raw!r}: {exc}") from exc

        if value_type == "string":
            if not isinstance(parsed, str):
                raise ValueError(f"expected a string, got {raw!r}")
            return parsed
        if value_type == "number":
            if isinstance(parsed, bool) or not isinstance(
                parsed, (int, float)
            ):
                raise ValueError(f"expected a number, got {raw!r}")
            return float(parsed)
        if value_type == "integer":
            if isinstance(parsed, bool) or not isinstance(parsed, int):
                raise ValueError(f"expected an integer, got {raw!r}")
            return parsed
        if value_type == "boolean":
            if not isinstance(parsed, bool):
                raise ValueError(f"expected a boolean, got {raw!r}")
            return parsed
        raise ValueError(f"unsupported parameter type: {value_type!r}")

    @staticmethod
    def default_value(value_type: str) -> Any:
        """Return a schema-valid placeholder for a parameter type."""
        if value_type == "string":
            return ""
        if value_type == "number":
            return 0.0
        if value_type == "integer":
            return 0
        if value_type == "boolean":
            return False
        raise ValueError(f"unsupported parameter type: {value_type!r}")

    def _fallback_call(self, prompt: str) -> FunctionCall:
        """Build a valid call used only when generation fails for a prompt."""
        function = self.functions[0]
        parameters = {
            name: self.default_value(spec.type)
            for name, spec in function.parameters.items()
        }
        return FunctionCall(
            prompt=prompt,
            name=function.name,
            parameters=parameters,
        )

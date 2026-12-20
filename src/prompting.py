"""Prompt construction for function selection and argument extraction."""

from .models import FunctionDefinition

__all__ = ["PromptBuilder"]


class PromptBuilder:
    """Build prompts for selection and value extraction."""

    THINK_SUFFIX = " thinking\n\n</think>\n\n"

    @staticmethod
    def format_signature(function: FunctionDefinition) -> str:
        """Return a compact signature such as ``fn_add(a: number)``."""
        params = ", ".join(
            f"{name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        return f"{function.name}({params})"

    @classmethod
    def build_string_examples(cls, function: FunctionDefinition) -> str:
        """Build few-shot examples for a function with multiple strings.

        The examples use the real signature and the first three string
        parameter names, so the model sees the same format it must complete.
        """
        names = [
            name
            for name, spec in function.parameters.items()
            if spec.type == "string"
        ]
        if len(names) < 3:
            return ""
        first, second, third = names[:3]
        header = (
            f"Function: {cls.format_signature(function)}: "
            f"{function.description}\n"
        )
        return (
            'User request: Replace all digits in "a1b2" with X\n'
            + header
            + f'{first} = "a1b2"\n{second} = "[0-9]"\n{third} = "X"\n\n'
            + 'User request: Replace all vowels in "banana" with *\n'
            + header
            + f'{first} = "banana"\n{second} = "[aeiou]"\n{third} = "*"\n\n'
            + "User request: Replace the word 'foo' with 'bar' in "
            + "'foo and foo'\n"
            + header
            + f'{first} = "foo and foo"\n{second} = "foo"\n'
            + f'{third} = "bar"\n'
        )

    @classmethod
    def wrap_chat(cls, system: str, user: str, prefill: str = "") -> str:
        """Format a single-turn Qwen3 chat prompt without thinking."""
        return (
            "<|im_start|>system\n"
            + system
            + "<|im_end|>\n<|im_start|>user\n"
            + user
            + "<|im_end|>\n<|im_start|>assistant\n"
            + cls.THINK_SUFFIX
            + prefill
        )

    @classmethod
    def build_selection_prompt(
        cls, prompt: str, functions: list[FunctionDefinition]
    ) -> str:
        """Build the prompt that asks the model to choose a function name."""
        lines = []
        for function in functions:
            lines.append(
                f"- {cls.format_signature(function)}: "
                f"{function.description}"
            )
        user = (
            "Available functions:\n"
            + "\n".join(lines)
            + "\n\nUser request: "
            + prompt
            + "\nFunction name:"
        )
        system = (
            "You are a helpful assistant that selects the correct function "
            "for a user request. Reply with the function name only."
        )
        return cls.wrap_chat(system, user)

    @classmethod
    def build_value_prompt(
        cls,
        prompt: str,
        function: FunctionDefinition,
        param_name: str,
        param_type: str,
    ) -> str:
        """Build a plain completion prompt for one parameter value.

        For strings the prompt ends with the opening quote; the grammar then
        generates the content and a closing quote or newline.
        """
        string_names = [
            name
            for name, spec in function.parameters.items()
            if spec.type == "string"
        ]
        use_examples = (
            param_type == "string"
            and len(string_names) >= 3
            and param_name != string_names[0]
        )
        parts: list[str] = []
        if use_examples:
            parts.append(cls.build_string_examples(function))
        parts.append(f"User request: {prompt}")
        parts.append(
            f"Function: {cls.format_signature(function)}: "
            f"{function.description}"
        )
        if use_examples:
            parts.append(
                "Write a regex that matches the target text. If the target "
                "is a set of characters, use a character class such as "
                "[abc]. If the target is a word, use the word itself."
            )
        elif param_type == "string":
            parts.append(
                f"Copy the exact value of parameter {param_name} from the "
                "user request, preserving its spelling and capitalisation."
            )
        elif param_type in ("number", "integer"):
            parts.append(
                f"Copy the number for parameter {param_name} exactly from "
                "the user request. Do not add decimal digits that are not "
                "in the request."
            )
        elif param_type == "boolean":
            parts.append(
                f"Write true or false for parameter {param_name} based on "
                "the user request."
            )
        quote = '"' if param_type == "string" else ""
        parts.append(f"{param_name} = {quote}")
        return "\n".join(parts)

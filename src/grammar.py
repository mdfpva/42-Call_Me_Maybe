"""Character-level grammars used for constrained decoding."""

from abc import ABC, abstractmethod
from functools import lru_cache


class Grammar(ABC):
    """A character-level automaton describing one JSON value type."""

    @abstractmethod
    def initial_state(self) -> str:
        """Return the state before any character is generated."""

    @abstractmethod
    def advance(self, state: str, text: str) -> str | None:
        """Return the next state after *text*, or None if it is invalid."""

    @abstractmethod
    def is_accepting(self, state: str) -> bool:
        """Return True if *state* is a complete valid value."""

    def is_terminal(self, state: str) -> bool:
        """Return True if generation must stop immediately in *state*."""
        return False

    def first_chars(self, state: str) -> set[str] | None:
        """Return possible first characters of a token, or None for any."""
        return None

    @staticmethod
    @lru_cache(maxsize=None)
    def for_type(type_name: str) -> "Grammar":
        """Return the shared grammar enforcing a parameter type."""
        if type_name == "string":
            return StringGrammar()
        if type_name == "number":
            return NumberGrammar()
        if type_name == "integer":
            return NumberGrammar(integer_only=True)
        if type_name == "boolean":
            return BooleanGrammar()
        raise ValueError(f"unsupported parameter type: {type_name!r}")


class StringGrammar(Grammar):
    """JSON string grammar; the opening quote is prefilled by the caller.

    A string normally ends on an unescaped double quote.  The grammar also
    accepts a raw newline as an ending, because the small model often stops a
    line before emitting the closing quote; the caller normalises both endings
    into a valid JSON string.
    """

    _HEX = frozenset("0123456789abcdefABCDEF")
    _ESCAPES = frozenset('"\\/bfnrt')

    def initial_state(self) -> str:
        return "in"

    def is_accepting(self, state: str) -> bool:
        return state == "done"

    def is_terminal(self, state: str) -> bool:
        return state == "done"

    def first_chars(self, state: str) -> set[str] | None:
        if state == "in":
            return None
        if state == "esc":
            return set(self._ESCAPES) | {"u"}
        if state in ("u1", "u2", "u3", "u4"):
            return set(self._HEX)
        return set()

    def advance(self, state: str, text: str) -> str | None:
        for ch in text:
            if state == "done":
                return None
            if state == "in":
                if ch == '"' or ch == "\n":
                    state = "done"
                elif ch == "\\":
                    state = "esc"
                elif ord(ch) < 0x20:
                    return None
            elif state == "esc":
                if ch in self._ESCAPES:
                    state = "in"
                elif ch == "u":
                    state = "u1"
                else:
                    return None
            else:
                if ch not in self._HEX:
                    return None
                if state == "u4":
                    state = "in"
                else:
                    state = f"u{int(state[1]) + 1}"
        return state


class NumberGrammar(Grammar):
    """JSON number grammar with bounded fraction and exponent digits.

    The model tends to keep writing decimal digits until the mask stops it.
    Bounding the fractional and exponent parts keeps numbers short without
    rejecting ordinary decimal values.
    """

    def __init__(
        self,
        *,
        integer_only: bool = False,
        max_fraction_digits: int = 6,
        max_exponent_digits: int = 3,
    ) -> None:
        self.integer_only = integer_only
        self.max_fraction_digits = max_fraction_digits
        self.max_exponent_digits = max_exponent_digits

    def initial_state(self) -> str:
        return "start"

    def is_accepting(self, state: str) -> bool:
        if state in ("zero", "int"):
            return True
        if state.startswith("frac"):
            return True
        if state.startswith("exp"):
            return state[3:].isdigit()
        return False

    @staticmethod
    def _count(state: str) -> int:
        suffix = state[4:] if state.startswith("frac") else state[3:]
        return int(suffix) if suffix else 0

    def first_chars(self, state: str) -> set[str] | None:
        if state == "start":
            return set("0123456789-")
        if state == "sign":
            return set("0123456789")
        if state == "zero":
            return set() if self.integer_only else {".", "e", "E"}
        if state == "int":
            chars = set("0123456789")
            if not self.integer_only:
                chars |= {".", "e", "E"}
            return chars
        if state == "dot":
            return set("0123456789")
        if state.startswith("frac"):
            if self._count(state) >= self.max_fraction_digits:
                return set()
            return set("0123456789") | {"e", "E"}
        if state == "exp":
            return set("0123456789+-")
        if state == "exp_sign":
            return set("0123456789")
        if state.startswith("exp"):
            if self._count(state) >= self.max_exponent_digits:
                return set()
            return set("0123456789")
        return set()

    def advance(self, state: str, text: str) -> str | None:
        for ch in text:
            if state == "start":
                if ch == "-":
                    state = "sign"
                elif ch == "0":
                    state = "zero"
                elif "1" <= ch <= "9":
                    state = "int"
                else:
                    return None
            elif state == "sign":
                if ch == "0":
                    state = "zero"
                elif "1" <= ch <= "9":
                    state = "int"
                else:
                    return None
            elif state == "zero":
                if not self.integer_only and ch == ".":
                    state = "dot"
                elif not self.integer_only and ch in "eE":
                    state = "exp"
                else:
                    return None
            elif state == "int":
                if "0" <= ch <= "9":
                    state = "int"
                elif not self.integer_only and ch == ".":
                    state = "dot"
                elif not self.integer_only and ch in "eE":
                    state = "exp"
                else:
                    return None
            elif state == "dot":
                if "0" <= ch <= "9":
                    state = "frac1"
                else:
                    return None
            elif state.startswith("frac"):
                if "0" <= ch <= "9":
                    count = self._count(state)
                    if count >= self.max_fraction_digits:
                        return None
                    state = f"frac{count + 1}"
                elif ch in "eE":
                    state = "exp"
                else:
                    return None
            elif state == "exp":
                if ch in "+-":
                    state = "exp_sign"
                elif "0" <= ch <= "9":
                    state = "exp1"
                else:
                    return None
            elif state == "exp_sign":
                if "0" <= ch <= "9":
                    state = "exp1"
                else:
                    return None
            elif state.startswith("exp"):
                if "0" <= ch <= "9":
                    count = self._count(state)
                    if count >= self.max_exponent_digits:
                        return None
                    state = f"exp{count + 1}"
                else:
                    return None
            else:
                return None
        return state


class BooleanGrammar(Grammar):
    """JSON boolean grammar for ``true`` and ``false``."""

    _VALUES = ("true", "false")

    def initial_state(self) -> str:
        return ""

    def is_accepting(self, state: str) -> bool:
        return state in self._VALUES

    def is_terminal(self, state: str) -> bool:
        return state in self._VALUES

    def first_chars(self, state: str) -> set[str] | None:
        return {
            value[len(state)]
            for value in self._VALUES
            if value.startswith(state) and len(value) > len(state)
        }

    def advance(self, state: str, text: str) -> str | None:
        new_state = state + text
        if any(value.startswith(new_state) for value in self._VALUES):
            return new_state
        return None

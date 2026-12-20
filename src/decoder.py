"""Greedy constrained decoding over the model's logits."""

import numpy as np
from llm_sdk import Small_LLM_Model

from .grammar import Grammar
from .vocab import Vocab


class DecodingError(RuntimeError):
    """Raised when constrained decoding cannot produce a valid value."""


class ConstrainedDecoder:
    """Generate text while masking every token the grammar forbids."""

    def __init__(self, model: Small_LLM_Model, vocab: Vocab) -> None:
        self.model = model
        self.vocab = vocab
        self.text_to_ids: dict[str, list[int]] = {}
        self.by_first_char: dict[str, list[int]] = {}
        for token_id, text in vocab.token_text.items():
            self.text_to_ids.setdefault(text, []).append(token_id)
            if text:
                self.by_first_char.setdefault(text[0], []).append(token_id)
        self._grammar_cache: dict[tuple[Grammar, str], dict[int, str]] = {}

    def _allowed_for_grammar(
        self, grammar: Grammar, state: str
    ) -> dict[int, str]:
        key = (grammar, state)
        cached = self._grammar_cache.get(key)
        if cached is not None:
            return cached
        chars = grammar.first_chars(state)
        if chars is None:
            candidates = list(self.vocab.token_text)
        else:
            candidates = []
            for ch in chars:
                candidates.extend(self.by_first_char.get(ch, []))
        allowed: dict[int, str] = {}
        for token_id in candidates:
            next_state = grammar.advance(
                state, self.vocab.token_text[token_id]
            )
            if next_state is not None:
                allowed[token_id] = next_state
        self._grammar_cache[key] = allowed
        return allowed

    def _choose(self, input_ids: list[int], allowed_ids: list[int]) -> int:
        logits = self.model.get_logits_from_input_ids(input_ids)
        scores = np.full(len(logits), -np.inf, dtype=np.float32)
        indices = np.asarray(allowed_ids, dtype=np.int64)
        values = np.asarray(logits, dtype=np.float32)
        scores[indices] = values[indices]
        return int(np.argmax(scores))

    def generate_name(self, input_ids: list[int], names: list[str]) -> str:
        """Generate one function name from the allowed *names*."""
        if not names:
            raise DecodingError("no function names available")
        ids = list(input_ids)
        name_set = set(names)
        prefix = ""
        for _ in range(64):
            allowed: dict[int, str] = {}
            for name in names:
                if name.startswith(prefix):
                    suffix = name[len(prefix):]
                    for k in range(1, len(suffix) + 1):
                        chunk = suffix[:k]
                        for token_id in self.text_to_ids.get(chunk, []):
                            allowed[token_id] = chunk
            accepting = prefix in name_set
            if accepting and not allowed:
                return prefix
            if not allowed and not accepting:
                raise DecodingError(f"mask empty at name prefix {prefix!r}")
            allowed_ids = list(allowed)
            if accepting:
                allowed_ids.extend(sorted(self.vocab.eos_ids))
            best = self._choose(ids, allowed_ids)
            if best in self.vocab.eos_ids:
                if not accepting:
                    raise DecodingError("EOS chosen before a full name")
                return prefix
            prefix += allowed[best]
            ids.append(best)
        if prefix in name_set:
            return prefix
        raise DecodingError("function name generation exceeded 64 tokens")

    def generate_value(
        self,
        input_ids: list[int],
        grammar: Grammar,
        max_steps: int = 64,
    ) -> str:
        """Generate a JSON value matching *grammar*; return its raw text.

        For strings the caller must prefill the opening quote; the returned
        text contains the content and the closing quote.
        """
        ids = list(input_ids)
        state = grammar.initial_state()
        generated = ""
        if grammar.is_terminal(state):
            return generated
        for _ in range(max_steps):
            allowed = self._allowed_for_grammar(grammar, state)
            accepting = grammar.is_accepting(state)
            if accepting and not allowed:
                return generated
            allowed_ids = list(allowed)
            if accepting:
                allowed_ids.extend(sorted(self.vocab.eos_ids))
            if not allowed_ids:
                raise DecodingError(f"mask empty at grammar state {state!r}")
            best = self._choose(ids, allowed_ids)
            if best in self.vocab.eos_ids:
                if not accepting:
                    raise DecodingError("EOS chosen in a non-accepting state")
                return generated
            generated += self.vocab.token_text[best]
            state = allowed[best]
            ids.append(best)
            if grammar.is_terminal(state):
                return generated
        if grammar.is_accepting(state):
            return generated
        raise DecodingError(
            f"value generation exceeded {max_steps} tokens in {state!r}"
        )

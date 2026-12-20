"""Byte-level BPE vocabulary mapping for the Qwen tokenizer."""

import json
from pathlib import Path
from typing import Any

from llm_sdk import Small_LLM_Model
from pydantic import BaseModel, ConfigDict

__all__ = ["Vocab"]


class Vocab(BaseModel):
    """Mapping of valid UTF-8 token IDs to text and EOS token IDs."""

    model_config = ConfigDict(frozen=True)

    token_text: dict[int, str]
    eos_ids: set[int]

    @staticmethod
    def bytes_to_unicode() -> dict[int, int]:
        """Return the GPT-2 byte-to-unicode code point mapping."""
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        return dict(zip(bs, cs))

    @staticmethod
    def unicode_to_bytes() -> dict[str, int]:
        """Return the inverse mapping from GPT-2 unicode chars to bytes."""
        return {
            chr(unicode_code): raw_byte
            for raw_byte, unicode_code in Vocab.bytes_to_unicode().items()
        }

    @staticmethod
    def _decode_bpe_token(
        token: str, unicode_to_bytes: dict[str, int]
    ) -> str | None:
        """Decode a byte-level BPE token to UTF-8, or None if invalid."""
        try:
            raw_bytes = bytes(unicode_to_bytes[ch] for ch in token)
            return raw_bytes.decode("utf-8")
        except (KeyError, UnicodeDecodeError):
            return None

    @classmethod
    def from_model(cls, model: Small_LLM_Model) -> "Vocab":
        """Build a Vocab instance from a Small_LLM_Model."""
        vocab_path = Path(model.get_path_to_vocab_file())
        tokenizer_path = Path(model.get_path_to_tokenizer_file())

        raw_vocab: dict[str, int] = json.loads(
            vocab_path.read_text(encoding="utf-8")
        )
        tokenizer_data: dict[str, Any] = json.loads(
            tokenizer_path.read_text(encoding="utf-8")
        )

        unicode_to_bytes = cls.unicode_to_bytes()
        token_text: dict[int, str] = {}

        for token_str, token_id in raw_vocab.items():
            decoded = cls._decode_bpe_token(token_str, unicode_to_bytes)
            if decoded is not None:
                token_text[token_id] = decoded

        eos_tokens = {"<|endoftext|>", "<|im_end|>"}
        eos_ids: set[int] = set()

        for item in tokenizer_data.get("added_tokens", []):
            if item.get("content") in eos_tokens:
                eos_ids.add(int(item["id"]))

        return cls(token_text=token_text, eos_ids=eos_ids)

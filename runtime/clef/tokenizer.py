"""Offline Qwen4 tokenizer for Clef-2 (Apache-2.0).

Adapted from Qwen4Tokenizer in python/yasakani/qwen4_tokenizer.py in
YASAKANI, Copyright 2026 the YASAKANI authors, licensed under the Apache
License, Version 2.0. Reads only the local checkpoint's tiktoken.model and
tokenizer_config.json; this standalone port has no YASAKANI or server imports.
"""

from __future__ import annotations

import json
from pathlib import Path

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

NUM_RESERVED_SPECIAL_TOKENS = 276

DEFAULT_ADDED_TOKENS: dict[int, str] = {
    248044: "<|endoftext|>",
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248047: "<|object_ref_start|>",
    248048: "<|object_ref_end|>",
    248049: "<|box_start|>",
    248050: "<|box_end|>",
    248051: "<|quad_start|>",
    248052: "<|quad_end|>",
    248053: "<|vision_start|>",
    248054: "<|vision_end|>",
    248055: "<|vision_pad|>",
    248056: "<|image_pad|>",
    248057: "<|video_pad|>",
    248058: "<tool_call>",
    248059: "</tool_call>",
    248060: "<|fim_prefix|>",
    248061: "<|fim_middle|>",
    248062: "<|fim_suffix|>",
    248063: "<|fim_pad|>",
    248064: "<|repo_name|>",
    248065: "<|file_sep|>",
    248066: "<tool_response>",
    248067: "</tool_response>",
    248068: "<think>",
    248069: "</think>",
    248070: "<|audio_start|>",
    248071: "<|audio_end|>",
    248072: "<tts_pad>",
    248073: "<tts_text_bos>",
    248074: "<tts_text_eod>",
    248075: "<tts_text_bos_single>",
    248076: "<|audio_pad|>",
}


class Qwen4Tokenizer:
    def __init__(self, checkpoint: Path):
        directory = Path(checkpoint)
        vocab_file = directory / "tiktoken.model"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"Qwen4 tiktoken.model not found in {directory}")

        known_specials: dict[int, str] = dict(DEFAULT_ADDED_TOKENS)
        cfg_file = directory / "tokenizer_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            added_tokens_decoder = cfg.get("added_tokens_decoder")
            if added_tokens_decoder is not None:
                known_specials = {}
                for token_id, token in added_tokens_decoder.items():
                    if isinstance(token, dict):
                        content = str(token.get("content", ""))
                    else:
                        content = str(token)
                    known_specials[int(token_id)] = content

        try:
            import tiktoken
            from tiktoken.load import load_tiktoken_bpe
        except ImportError as ex:
            raise ImportError("Qwen4Tokenizer needs tiktoken>=0.7") from ex

        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        first_special = len(mergeable_ranks)
        if first_special + NUM_RESERVED_SPECIAL_TOKENS != 248320:
            raise ValueError("expected the 248320-token Clef-2 vocabulary")
        self.special_tokens: dict[str, int] = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(
                first_special, first_special + NUM_RESERVED_SPECIAL_TOKENS
            )
        }
        self.model = tiktoken.Encoding(
            name=vocab_file.name,
            pat_str=PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

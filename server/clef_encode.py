"""Offline Qwen4 BPE tokenizer and prompt encoder for Clef-2."""

import base64
import json
from pathlib import Path
from typing import NotRequired, TypedDict

import regex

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

DEFAULT_ADDED_TOKENS = {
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


def _load_tiktoken_bpe(path: Path) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    for line in path.read_bytes().splitlines():
        if not line:
            continue
        token, rank = line.split()
        ranks[base64.b64decode(token)] = int(rank)
    return ranks


def _bpe_encode(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if len(piece) == 1:
        return [ranks[piece]]
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        min_rank = None
        min_idx = None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_rank = rank
                min_idx = i
        if min_idx is None:
            break
        parts = (
            parts[:min_idx]
            + [parts[min_idx] + parts[min_idx + 1]]
            + parts[min_idx + 2 :]
        )
    return [ranks[part] for part in parts]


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
                    content = (
                        str(token.get("content", ""))
                        if isinstance(token, dict)
                        else str(token)
                    )
                    known_specials[int(token_id)] = content

        mergeable_ranks = _load_tiktoken_bpe(vocab_file)
        first_special = len(mergeable_ranks)
        if first_special + NUM_RESERVED_SPECIAL_TOKENS != 248320:
            raise ValueError("expected the 248320-token Clef-2 vocabulary")
        self.special_tokens: dict[str, int] = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(
                first_special, first_special + NUM_RESERVED_SPECIAL_TOKENS
            )
        }
        self._ranks = mergeable_ranks
        self._pat = regex.compile(PAT_STR)
        ordered_specials = sorted(self.special_tokens, key=len, reverse=True)
        self._special_re = regex.compile(
            "|".join(regex.escape(s) for s in ordered_specials)
        )
        self._tiktoken = None
        try:
            import tiktoken

            self._tiktoken = tiktoken.Encoding(
                name=vocab_file.name,
                pat_str=PAT_STR,
                mergeable_ranks=mergeable_ranks,
                special_tokens=self.special_tokens,
            )
        except ImportError:
            pass

    def _encode_ordinary(self, text: str) -> list[int]:
        out: list[int] = []
        ranks = self._ranks
        for match in self._pat.finditer(text):
            piece = match.group(0).encode("utf-8")
            rank = ranks.get(piece)
            if rank is not None:
                out.append(rank)
            else:
                out.extend(_bpe_encode(piece, ranks))
        return out

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        if self._tiktoken is not None:
            if allow_special:
                return self._tiktoken.encode(text, allowed_special="all")
            return self._tiktoken.encode(text, disallowed_special=())
        if not allow_special:
            return self._encode_ordinary(text)
        out: list[int] = []
        pos = 0
        for match in self._special_re.finditer(text):
            if match.start() > pos:
                out.extend(self._encode_ordinary(text[pos : match.start()]))
            out.append(self.special_tokens[match.group(0)])
            pos = match.end()
        if pos < len(text):
            out.extend(self._encode_ordinary(text[pos:]))
        return out


def _render(value) -> str:
    return (
        value
        if isinstance(value, str)
        else json.dumps(
            value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
    )


VISION_START = 248053
VISION_END = 248054
IMAGE_PAD = 248056


class EncodedRecord(TypedDict):
    ids: list[int]
    questions: list[list[int]]
    options: list[list[int]]
    counts: list[int]
    types: list[int]
    labels: list[list[str]]
    images: NotRequired[list[dict[str, str | int]]]


def encode_clef_record(
    tokenizer: Qwen4Tokenizer, body, specs, limit: int = 16384, images=()
) -> EncodedRecord:
    ids: list[int] = []
    questions: list[list[int]] = []
    options: list[list[int]] = []
    labels: list[list[str]] = []
    wire_images: list[dict[str, str | int]] = []

    def append(text: str) -> list[int]:
        start = len(ids)
        ids.extend(tokenizer.tokenize_segment(text, allow_special=True))
        if len(ids) > limit:
            raise ValueError(f"Clef input exceeds {limit} tokens")
        return [start, len(ids)]

    def append_ids(new_ids) -> None:
        ids.extend(new_ids)
        if len(ids) > limit:
            raise ValueError(f"Clef input exceeds {limit} tokens")

    append(
        "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. "
        "Each answer must be exactly one of that field's allowed options.<|im_end|>\n"
        "<|im_start|>user\nSTATE:\n"
    )
    append(_render(body["state"]))
    for image in images:
        append_ids([VISION_START])
        start = len(ids)
        append_ids([IMAGE_PAD] * image.tokens)
        append_ids([VISION_END])
        wire_images.append(
            {
                "start": start,
                "grid_height": image.grid_height,
                "grid_width": image.grid_width,
                "pixels": base64.b64encode(image.pixels).decode("ascii"),
            }
        )
    append("\n\nSCHEMA FIELDS:\n")
    for index, (qid, spec) in enumerate(specs, 1):
        append(f"\nFIELD {index}\nID: {qid}\nTYPE: {spec.kind}\nINSTRUCTION: ")
        questions.append(append(_render(spec.instructions)))
        append("\nALLOWED OPTIONS:\n")
        pairs = list(zip(spec.labels, spec.descriptions))
        if spec.kind == "choice":
            pairs.sort()
        elif spec.kind == "noul":
            criteria = body["questions"][qid].get("criteria") or {}
            pairs = [
                (
                    "true",
                    criteria.get(
                        "true", "The proposition is true or the answer is yes."
                    ),
                ),
                (
                    "false",
                    criteria.get(
                        "false", "The proposition is false or the answer is no."
                    ),
                ),
            ]
        labels.append([key for key, _ in pairs])
        for number, (key, description) in enumerate(pairs, 1):
            append(f"OPTION {number}: ")
            item = {"option_id": key}
            if description is not None:
                item["description"] = description
            options.append(append(_render(item)))
            append("\n")
        append("END FIELD\n")
    append(
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    )
    types = [("noul", "choice", "score").index(spec.kind) for _, spec in specs]
    counts = [len(group) for group in labels]
    encoded: EncodedRecord = {
        "ids": ids,
        "questions": questions,
        "options": options,
        "counts": counts,
        "types": types,
        "labels": labels,
    }
    if wire_images:
        encoded["images"] = wire_images
    return encoded

"""Word timestamps and forced alignment for Cohere Transcribe 2.

The native engine runs the model's two alignment heads next to the encoder and
returns their logits: the word timestamp head's CTC log-probabilities over the
encoder frames and the word boundary head's logits over the spectrogram
frames. This module ports the release processor's alignment and boundary
placement dynamic programs (transformers' processing_cohere_asr_v2.py) to numpy
and the tokenizers library, and formats subtitle cues from the timed words.
"""

from __future__ import annotations

import math
import unicodedata
from itertools import pairwise
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, pre_tokenizers

SAMPLING_RATE = 16000
HOP_LENGTH = 160
SUBSAMPLING_FACTOR = 8
NO_SPACE_LANGUAGES = frozenset({"ja", "zh"})
WORD_START_TOKEN = "\u2581"
WORD_BOUNDARY_WINDOW_FRAMES = 48
WORD_BOUNDARY_PENALTY = 0.05
WORD_BOUNDARY_MIN_DURATION_FRAMES = 6


def _is_chinese_or_japanese_char(char):
    code = ord(char)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x20000 <= code <= 0x2A6DF
        or 0x2A700 <= code <= 0x2B73F
        or 0x2B740 <= code <= 0x2B81F
        or 0x2B820 <= code <= 0x2CEAF
        or 0xF900 <= code <= 0xFAFF
        or 0x2F800 <= code <= 0x2FA1F
        or 0x3040 <= code <= 0x30FF
        or 0x31F0 <= code <= 0x31FF
        or 0xFF66 <= code <= 0xFF9F
    )


def _is_chinese_or_japanese_script(text):
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(char) for char in letters) > len(
        letters
    )


def _uses_no_spaces(text, language):
    return language in NO_SPACE_LANGUAGES or (
        language is None and _is_chinese_or_japanese_script(text)
    )


def _forced_align(log_probs, targets, blank):
    """CTC forced alignment of the single target sequence `targets` to
    `log_probs` [frames][classes], as torchaudio.functional.forced_align: the
    Viterbi path over the CTC states (blank between labels, skipping blanks
    between distinct adjacent labels), accumulated in float32 and breaking
    ties toward staying in the current state."""
    log_probs = np.asarray(log_probs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.int64)
    frames = log_probs.shape[0]
    length = len(targets)
    if length == 0:
        return np.full(frames, blank, dtype=np.int64)
    repeats = int(np.sum(targets[1:] == targets[:-1]))
    if frames < length + repeats:
        raise ValueError("target sequence is too long for the CTC frames")
    states = 2 * length + 1
    tokens = np.empty(states, dtype=np.int64)
    tokens[0::2] = blank
    tokens[1::2] = targets
    alphas = np.full((2, states), -np.inf, dtype=np.float32)
    alphas[0, 0] = log_probs[0, blank]
    alphas[0, 1] = log_probs[0, targets[0]]
    back = np.zeros((frames, states), dtype=np.int8)
    odd = np.arange(states) % 2 == 1
    skip = np.zeros(states, dtype=bool)
    if states > 3:
        skip[3:] = odd[3:] & (tokens[3:] != tokens[1:-2])
    skip_indices = np.nonzero(skip)[0]
    for t in range(1, frames):
        previous = alphas[(t - 1) % 2]
        x0 = previous
        x1 = np.empty(states, dtype=np.float32)
        x1[0] = -np.inf
        x1[1:] = previous[:-1]
        x2 = np.full(states, -np.inf, dtype=np.float32)
        if len(skip_indices):
            x2[skip_indices] = previous[skip_indices - 2]
        result = x0.copy()
        source = np.zeros(states, dtype=np.int8)
        from_skip = (x2 > x1) & (x2 > x0)
        from_previous = (x1 > x0) & (x1 >= x2)
        result[from_skip] = x2[from_skip]
        source[from_skip] = 2
        result[from_previous] = x1[from_previous]
        source[from_previous] = 1
        alphas[t % 2] = result + log_probs[t, tokens]
        back[t] = source
    last = alphas[(frames - 1) % 2]
    state = states - 1 if last[states - 1] > last[states - 2] else states - 2
    path = np.empty(frames, dtype=np.int64)
    for t in range(frames - 1, -1, -1):
        path[t] = tokens[state]
        state -= int(back[t, state])
    return path


def _merge_spans(path, blank):
    """Consecutive runs of equal non-blank labels in a CTC path, as
    (start, end) frame intervals (as torchaudio's merge_tokens)."""
    spans = []
    if len(path) == 0:
        return spans
    start = 0
    token = int(path[0])
    for index in range(1, len(path)):
        current = int(path[index])
        if current != token:
            if token != blank:
                spans.append((start, index))
            start = index
            token = current
    if token != blank:
        spans.append((start, len(path)))
    return spans


def _place_word_boundaries(
    start_scores, end_scores, anchors, window, penalty, min_duration
):
    """The release processor's boundary-placement dynamic program: every
    word's start and end within `window` frames of its CTC anchor, words at
    least `min_duration` frames long and in order, maximizing boundary scores
    minus `penalty` per frame of distance from the anchor."""
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[
            low : high + 1
        ] - penalty * np.abs(positions - anchor)
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            gap = min_duration if boundary % 2 == 1 else 0
            latest = (
                np.minimum(positions - gap, previous_start + len(previous_values) - 1)
                - previous_start
            )
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (
                    previous_start,
                    np.where(reachable, previous_best_index[latest], 0),
                )
            )
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(
            np.where(values >= previous_best, indices, 0)
        )
    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


def _logsigmoid_f64(values):
    values = np.asarray(values, dtype=np.float32)
    result = np.empty_like(values)
    positive = values >= 0
    result[positive] = -np.log1p(np.exp(-values[positive]))
    result[~positive] = values[~positive] - np.log1p(np.exp(values[~positive]))
    return result.astype(np.float64)


class WordAligner:
    """Loads a model root's tokenizers and times words against the alignment
    heads' logits for one audio (split into chunks)."""

    def __init__(
        self,
        model_root,
        *,
        subsampling_factor=SUBSAMPLING_FACTOR,
        window=WORD_BOUNDARY_WINDOW_FRAMES,
        penalty=WORD_BOUNDARY_PENALTY,
        min_duration=WORD_BOUNDARY_MIN_DURATION_FRAMES,
    ):
        root = Path(model_root)
        try:
            self.tokenizer = Tokenizer.from_file(
                str(root / "tokenizer" / "tokenizer.json")
            )
            self.alignment_tokenizer = Tokenizer.from_file(
                str(root / "alignment_tokenizer" / "tokenizer.json")
            )
        except Exception as error:
            raise RuntimeError(
                f"cannot load the model's tokenizers for word alignment: {error}"
            ) from error
        self.blank_id = self.alignment_tokenizer.token_to_id(WORD_START_TOKEN)
        if self.blank_id is None:
            raise RuntimeError("alignment tokenizer has no word-start blank token")
        self.subsampling_factor = subsampling_factor
        self.hop_duration = HOP_LENGTH / float(SAMPLING_RATE)
        self.window = window
        self.penalty = penalty
        self.min_duration = min_duration
        self._metaspace = pre_tokenizers.Metaspace(
            replacement=WORD_START_TOKEN, prepend_scheme="never", split=True
        )

    # ------------------------------------------------------------------
    # Tokenization

    def _convert_tokens_to_string(self, tokens):
        return self.tokenizer.decoder.decode(list(tokens))

    def _split_words(self, text, no_space):
        if no_space:
            words, byte_pieces = [], []
            for piece in self.tokenizer.encode(text, add_special_tokens=False).tokens:
                word = self._convert_tokens_to_string([piece])
                if word == "\ufffd":
                    byte_pieces.append(piece)
                else:
                    if byte_pieces:
                        words.extend(self._convert_tokens_to_string(byte_pieces))
                    words.append(word)
                    byte_pieces = []
            if byte_pieces:
                words.extend(self._convert_tokens_to_string(byte_pieces))
            return words
        normalized = self.tokenizer.normalizer.normalize_str(text)
        return [
            self._convert_tokens_to_string([word])
            for word, _ in self._metaspace.pre_tokenize_str(normalized)
        ]

    def _map_to_ctc_labels(self, text, no_space):
        words = []
        for word in self._split_words(text, no_space):
            encoded = self.alignment_tokenizer.encode(
                unicodedata.normalize("NFKC", word).casefold(),
                add_special_tokens=False,
            )
            words.append(
                (word, [label for label in encoded.ids if label != self.blank_id])
            )
        return words

    def _alignment_targets(self, text, language):
        no_space = _uses_no_spaces(text, language)
        words = self._map_to_ctc_labels(text, no_space)
        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(label == next_label for label, next_label in pairwise(labels))
        return words, labels, repeats

    def _unaligned_words(self, words, first=0):
        timeable = [word for word, word_labels in words if word_labels]
        return [
            {"text": word, "index": index}
            for index, word in enumerate(timeable)
            if index >= first
        ]

    # ------------------------------------------------------------------
    # Alignment over chunk rows

    @staticmethod
    def _row_frames(row):
        """(encoder frames, spectrogram frames) of a native alignment result."""
        log_probs = row["log_probs"]
        boundary_logits = row.get("boundary_logits")
        if boundary_logits is not None:
            spectrogram_frames = int(np.shape(boundary_logits)[0])
        else:
            spectrogram_frames = int(row["frames"]) * SUBSAMPLING_FACTOR
        return int(np.shape(log_probs)[0]), spectrogram_frames

    def _align_row(self, text, language, row):
        words, labels, repeats = self._alignment_targets(text, language)
        if not labels:
            return [], [], None
        log_probs_all = np.asarray(row["log_probs"], dtype=np.float32)
        num_frames = int(log_probs_all.shape[0])
        # A frame per label, and one between repeated labels; for faster
        # speech each frame is split in two.
        split = next(
            (parts for parts in (1, 2) if num_frames * parts >= len(labels) + repeats),
            None,
        )
        if split is None:
            error = (
                f"{num_frames} frames are too few for {len(labels)} CTC labels "
                f"with {repeats} adjacent repeats, even with each frame split in two."
            )
            return [], self._unaligned_words(words), error
        log_probs = log_probs_all[:num_frames]
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        path = _forced_align(log_probs, labels, self.blank_id)
        step = self.subsampling_factor // split
        label_spans = [
            (start * step, end * step)
            for start, end in _merge_spans(path, self.blank_id)
        ]
        timed, error = self._time_words(words, label_spans, [row])
        return timed, [], error

    def _align_labels_across_chunks(self, labels, rows, num_frames):
        blank_id = self.blank_id
        spans = []
        window_log_probs = []
        first_chunk, first_label = 0, 0
        for cut in range(1, len(rows) + 1):
            if first_label == len(labels):
                break
            chunks = range(first_chunk, min(cut + 2, len(rows)))
            reaches_end = chunks.stop == len(rows)
            end_label = (
                len(labels)
                if reaches_end
                else first_label + sum(num_frames[chunk] for chunk in chunks)
            )
            for chunk in chunks[len(window_log_probs) :]:
                row = rows[chunk]
                window_log_probs.append(
                    np.asarray(row["log_probs"], dtype=np.float32)[: num_frames[chunk]]
                )
            piece_labels = labels[first_label:end_label]
            piece_repeats = sum(
                label == next_label for label, next_label in pairwise(piece_labels)
            )
            combined = list(piece_labels) + [blank_id]
            classes, targets = np.unique(
                np.asarray(combined, dtype=np.int64), return_inverse=True
            )
            log_probs = np.concatenate(
                [chunk_log_probs[:, classes] for chunk_log_probs in window_log_probs]
            )
            if not reaches_end or len(log_probs) < len(piece_labels) + piece_repeats:
                free_frames = np.zeros(
                    (len(piece_labels) + piece_repeats, len(classes)),
                    dtype=np.float32,
                )
                log_probs = np.concatenate([log_probs, free_frames])
            blank_index = len(classes) - 1
            path = _forced_align(log_probs, targets[:-1].astype(np.int64), blank_index)
            frame_labels = classes[path]
            end = sum(num_frames[first_chunk:cut])
            if cut < len(rows) and not (
                frame_labels[end - 1] == frame_labels[end] == blank_id
            ):
                continue
            offset = sum(num_frames[:first_chunk])
            kept = _merge_spans(frame_labels[:end], blank_id)
            spans += [(start + offset, stop + offset) for start, stop in kept]
            window_log_probs = window_log_probs[cut - first_chunk :]
            first_chunk, first_label = cut, first_label + len(kept)
        return spans

    def _spectrogram_spans(self, spans, lengths, num_frames):
        chunk_starts = np.cumsum([0] + list(lengths))
        frame_starts = np.concatenate(
            [
                start + self.subsampling_factor * np.arange(count)
                for start, count in zip(chunk_starts, num_frames)
            ]
        ).tolist()
        chunk_ends = np.repeat(chunk_starts[1:], num_frames).tolist()
        return [
            (
                frame_starts[start],
                min(
                    frame_starts[end - 1] + self.subsampling_factor,
                    chunk_ends[end - 1],
                ),
            )
            for start, end in spans
        ]

    def _align_text_across_chunks(self, text, language, rows):
        if len(rows) == 1:
            return self._align_row(text, language, rows[0])
        lengths = [self._row_frames(row)[1] for row in rows]
        num_frames = [-(-length // self.subsampling_factor) for length in lengths]
        words, labels, _ = self._alignment_targets(text, language)
        spans = self._align_labels_across_chunks(labels, rows, num_frames)
        kept_words, kept_labels = [], 0
        for word, word_labels in words:
            if kept_labels + len(word_labels) > len(spans):
                break
            kept_words.append((word, word_labels))
            kept_labels += len(word_labels)
        unaligned = self._unaligned_words(
            words,
            first=sum(1 for _, word_labels in kept_words if word_labels),
        )
        label_spans = self._spectrogram_spans(spans[:kept_labels], lengths, num_frames)
        timed, error = self._time_words(kept_words, label_spans, rows)
        if unaligned:
            leftover = (
                f"The last {len(unaligned)} words of the text could not be "
                "aligned; it may not match the audio."
            )
            error = leftover if error is None else f"{leftover} {error}"
        return timed, unaligned, error

    def _time_words(self, words, label_spans, rows):
        lengths = [self._row_frames(row)[1] for row in rows]
        total_length = sum(lengths)
        label_spans = iter(label_spans)
        word_spans = []
        for word, word_labels in words:
            spans = [next(label_spans) for _ in word_labels]
            if spans:
                word_spans.append((word, spans[0][0], spans[-1][1]))
        ctc_timed = [
            (
                word,
                start * self.hop_duration,
                min(end, total_length) * self.hop_duration,
            )
            for word, start, end in word_spans
        ]
        if any(row.get("boundary_logits") is None for row in rows):
            return ctc_timed, None
        pieces = [
            np.asarray(row["boundary_logits"], dtype=np.float32)[:length]
            for row, length in zip(rows, lengths)
        ]
        if not pieces:
            return ctc_timed, None
        scores = np.concatenate(pieces, axis=0)
        scores = _logsigmoid_f64(scores)
        scores = np.concatenate([scores, scores[-1:]], axis=0)
        boundaries = _place_word_boundaries(
            scores[:, 0],
            scores[:, 1],
            [(start, end) for _, start, end in word_spans],
            window=self.window,
            penalty=self.penalty,
            min_duration=self.min_duration,
        )
        if boundaries is None:
            return ctc_timed, (
                f"Infeasible word boundary placement: {len(word_spans)} words "
                f"in {total_length} spectrogram frames with "
                f"`word_boundary_min_duration_frames={self.min_duration}` and "
                f"`word_boundary_window_frames={self.window}`; the words keep "
                "the word timestamp head's times."
            )
        timed = [
            (word, start * self.hop_duration, end * self.hop_duration)
            for (word, _, _), (start, end) in zip(word_spans, boundaries, strict=True)
        ]
        return timed, None

    # ------------------------------------------------------------------
    # Public API

    @staticmethod
    def _format_errors(errors):
        joined = " ".join(error for error in errors if error)
        return joined or None

    def align_chunks(self, texts, rows, language):
        """Times each chunk's transcript on its own alignment logits and joins
        the words, shifting each chunk's words by the spectrogram time of the
        chunks before it. Returns (words, unaligned_words, error) where words
        are (text, start_seconds, end_seconds) tuples rounded to 10 ms."""
        words, unaligned, errors = [], [], []
        offset = 0.0
        for text, row in zip(texts, rows, strict=True):
            timed, row_unaligned, error = self._align_row(text or "", language, row)
            position = len(words) + len(unaligned)
            words.extend(
                (word, round(offset + start, 2), round(offset + end, 2))
                for word, start, end in timed
            )
            unaligned.extend(
                {"text": item["text"], "index": position + item["index"]}
                for item in row_unaligned
            )
            if error is not None:
                errors.append(error)
            offset += self._row_frames(row)[1] * self.hop_duration
        return words, unaligned, self._format_errors(errors)

    def align_text(self, text, rows, language):
        """Times one transcript over all the chunks of an audio (forced
        alignment). Returns (words, unaligned_words, error)."""
        timed, unaligned, error = self._align_text_across_chunks(text, language, rows)
        words = [(word, round(start, 2), round(end, 2)) for word, start, end in timed]
        return words, unaligned, error


# ----------------------------------------------------------------------
# Subtitles


def words_to_segments(words, language):
    """Groups timed words into subtitle cues: short enough for two 42-column
    lines and six seconds, split at pauses, sentence endings or line breaks.
    Returns dicts with id, start, end and text."""
    non_empty = [
        (str(word), float(start), float(end)) for word, start, end in words if word
    ]
    if not non_empty:
        return []
    joined_text = "".join(word for word, _, _ in non_empty)
    separator = "" if _uses_no_spaces(joined_text, language) else " "
    segments = []
    current = []
    current_start = current_end = 0.0

    def flush():
        nonlocal current
        if not current:
            return
        text = separator.join(word for word, _, _ in current)
        segments.append(
            {
                "id": len(segments),
                "start": round(current_start, 2),
                "end": round(current_end, 2),
                "text": text,
            }
        )
        current = []

    for word, start, end in non_empty:
        start = max(0.0, start)
        end = max(start, end)
        if current:
            candidate = separator.join([item[0] for item in current] + [word])
            if (
                start - current_end > 0.8
                or end - current_start > 6.0
                or len(candidate) > 84
            ):
                flush()
        if not current:
            current_start = start
            current_end = end
        else:
            current_start = min(current_start, start)
            current_end = max(current_end, end)
        current.append((word, start, end))
    flush()
    return segments


def _wrap_cue_text(text, width=42):
    lines = []
    remaining = text
    while len(remaining) > width:
        split = remaining.rfind(" ", 0, width + 1)
        if split <= 0:
            split = width
        line = remaining[:split].rstrip()
        if line:
            lines.append(line)
        remaining = remaining[split:].lstrip()
    if remaining:
        lines.append(remaining)
    return "\n".join(lines) if lines else text


def _format_timestamp(seconds, separator):
    milliseconds = max(0, round(float(seconds) * 1000.0))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def format_srt(segments):
    blocks = []
    for index, segment in enumerate(segments, start=1):
        start = segment["start"]
        end = max(start, segment["end"])
        if end <= start:
            end = start + 0.001
        blocks.append(
            f"{index}\n"
            f"{_format_timestamp(start, ',')} --> {_format_timestamp(end, ',')}\n"
            f"{_wrap_cue_text(segment['text'])}"
        )
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def format_vtt(segments):
    blocks = []
    for segment in segments:
        start = segment["start"]
        end = max(start, segment["end"])
        if end <= start:
            end = start + 0.001
        blocks.append(
            f"{_format_timestamp(start, '.')} --> {_format_timestamp(end, '.')}\n"
            f"{_wrap_cue_text(segment['text'])}"
        )
    body = "\n\n".join(blocks)
    return "WEBVTT\n\n" + body + ("\n" if body else "")

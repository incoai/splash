"""DeepSeek-V4.1 Engram 哈希表（engram_hash.bin）确定性生成器。

严格复刻官方 inference/engram.py 中 NgramHashState 的词表规范化压缩、
逐层随机奇数乘数（numpy PCG64 种子 10007 * layer_id）以及互不重叠的质数桶偏移表，
用于向原生 FP8+MXFP4 safetensors 加载器（DeepSeek41Safetensors.cpp）提供与官方逐比特一致的查表索引。
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

ENGRAM_HASH_MAGIC = b"DS41ENGH"
ENGRAM_HASH_VERSION = 1
ENGRAM_HASH_FILENAME = "engram_hash.bin"

# 64 位整数确定性 Miller-Rabin 素性测试底数集（对所有 n < 2^64 100% 精确，无需 sympy）。
_MILLER_RABIN_BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)


def is_prime(n: int) -> bool:
    """使用确定性 Miller-Rabin 判定 64 位正整数是否为质数。

    参数：
        n: 待测整数。
    返回值：
        若 n 为质数返回 True，否则返回 False。
    """
    if n < 2:
        return False
    for small in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == small:
            return True
        if n % small == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MILLER_RABIN_BASES:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    """查找严格大于 start 且未出现在 seen 集合中的最小质数。

    参数：
        start: 起始下界（不含）。
        seen: 已分配质数集合。
    返回值：
        满足条件的最小质数。
    """
    candidate = start + 1
    while not is_prime(candidate) or candidate in seen:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer_json: Path, vocab_size: int) -> tuple[list[int], int]:
    """根据 tokenizer.json 构建与官方 engram.py 逐比特一致的规范化压缩词表映射。

    参数：
        tokenizer_json: 检查点 tokenizer.json 路径。
        vocab_size: 模型 text_config.vocab_size（129280）。
    返回值：
        (token_map, compressed_vocab_size) 元组：token_map 长度为 vocab_size，
        compressed_vocab_size 为压缩后去重词表大小（DeepSeek-V4.1 为 99092）。
    """
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_file(str(tokenizer_json))
    tokenizer_len = backend.get_vocab_size(with_added_tokens=True)
    if tokenizer_len > vocab_size:
        raise ValueError(
            f"tokenizer vocabulary ({tokenizer_len}) exceeds text_config vocab_size ({vocab_size})"
        )

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_size
    for token_id in range(tokenizer_len):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, compressed_vocab_size: int
) -> np.ndarray:
    """按官方 PCG64 种子 10007 * layer_id 生成各 Engram 层的奇数哈希乘数表。

    参数：
        layer_ids: Engram 所在层号元组（如 (1, 14)）。
        max_ngram_size: 最大 n-gram 长度（4）。
        compressed_vocab_size: 压缩词表大小（99092）。
    返回值：
        形状为 [len(layer_ids), max_ngram_size]、dtype 为 int64 的数组。
    """
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // compressed_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(values * 2 + 1)
    return np.stack(rows, axis=0).astype("<i8", copy=False)


def build_engram_hash_bytes(config_path: Path, tokenizer_json: Path) -> bytes:
    """从 config.json 与 tokenizer.json 生成 engram_hash.bin 二进制内容并做全量边界校验。

    参数：
        config_path: 模型 config.json 路径。
        tokenizer_json: 模型 tokenizer.json 路径。
    返回值：
        符合 DeepSeek41Safetensors.cpp 格式规范的完整字节流。
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    vocab_size = int(text["vocab_size"])
    layer_ids = tuple(int(v) for v in text["engram_layer_ids"])
    num_embeddings = tuple(int(v) for v in text["engram_num_embeddings"])
    max_ngram = int(text["engram_max_ngram_size"])
    n_heads = int(text["engram_n_heads"])
    engram_vocab_size = int(text["engram_vocab_size"])
    expected_compressed = int(text["engram_compressed_vocab_size"])

    if len(layer_ids) != len(num_embeddings) or not layer_ids:
        raise ValueError("invalid engram_layer_ids / engram_num_embeddings in config.json")

    token_map, compressed_vocab = build_compressed_token_map(tokenizer_json, vocab_size)
    if compressed_vocab != expected_compressed:
        raise ValueError(
            f"engram compressed vocab size mismatch: got {compressed_vocab}, expected {expected_compressed}"
        )

    multipliers = compute_hash_multipliers(layer_ids, max_ngram, compressed_vocab)

    primes_list: list[int] = []
    offsets_list: list[int] = []
    seen: set[int] = set()
    for layer_index, expected_rows in enumerate(num_embeddings):
        layer_primes: list[int] = []
        for _ in range(max_ngram - 1):
            current = engram_vocab_size - 1
            for _ in range(n_heads):
                current = find_next_prime(current, seen)
                seen.add(current)
                layer_primes.append(current)
        if sum(layer_primes) != expected_rows:
            raise ValueError(
                f"engram layer {layer_ids[layer_index]} prime sum {sum(layer_primes)} != {expected_rows}"
            )
        cursor = 0
        for p in layer_primes:
            primes_list.append(p)
            offsets_list.append(cursor)
            cursor += p

    header = struct.pack(
        "<8s6I",
        ENGRAM_HASH_MAGIC,
        ENGRAM_HASH_VERSION,
        vocab_size,
        len(layer_ids),
        max_ngram,
        n_heads,
        0,
    )
    token_arr = np.asarray(token_map, dtype="<i4")
    primes_arr = np.asarray(primes_list, dtype="<i8")
    offsets_arr = np.asarray(offsets_list, dtype="<i8")
    return header + token_arr.tobytes() + multipliers.tobytes() + primes_arr.tobytes() + offsets_arr.tobytes()


def write_engram_hash_file(config_path: Path, tokenizer_json: Path, destination: Path) -> Path:
    """原子写入 engram_hash.bin 到 destination（先写临时文件再 rename，防半截文件）。

    参数：
        config_path: 模型 config.json 路径。
        tokenizer_json: 模型 tokenizer.json 路径。
        destination: 输出 engram_hash.bin 路径。
    返回值：
        写入完成的 destination 路径。
    """
    payload = build_engram_hash_bytes(config_path, tokenizer_json)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".engram_hash.", dir=str(destination.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return destination

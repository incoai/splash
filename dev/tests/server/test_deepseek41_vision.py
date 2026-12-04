"""DeepSeek-V4.1 视觉预处理、图像 token 计数与 Engram 哈希表生成的单元测试。"""

from __future__ import annotations

import io
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageOps

from install import engram_hash, families, upstream
from server import chat_format, images


class DeepSeek41ImagePrepTests(unittest.TestCase):
    """验证 DeepSeek-V4.1 图像网格规划、居中灰底填充与 token 数公式。"""

    def _png_bytes(self, width: int, height: int, mode: str = "RGB") -> bytes:
        """构造给定尺寸与色彩模式的合成 PNG 字节流。"""
        color = (30, 120, 210, 180) if mode == "RGBA" else (30, 120, 210)
        img = Image.new(mode, (width, height), color)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def test_grid_and_tokens_across_aspect_ratios(self):
        """校验小图放大、常规分辨率、超大图缩放到 <= 1024 token 及极端长宽比。"""
        cases = [
            (14, 14),
            (100, 100),
            (640, 480),
            (1024, 1024),
            (1920, 1080),
            (3000, 2000),
            (500, 4000),
            (4000, 500),
        ]
        for width, height in cases:
            with self.subTest(size=(width, height)):
                bh, bw = images.deepseek41_grid(height, width, images.MAX_PIXELS)
                self.assertEqual(bh % images.DEEPSEEK41_PATCH, 0)
                self.assertEqual(bw % images.DEEPSEEK41_PATCH, 0)
                self.assertGreater(bh, 0)
                self.assertGreater(bw, 0)

                prepared = images.prepare_deepseek41(
                    self._png_bytes(width, height), images.MAX_PIXELS
                )
                self.assertEqual(prepared.patch, images.DEEPSEEK41_PATCH)
                self.assertEqual(prepared.grid_height, bh // images.DEEPSEEK41_PATCH)
                self.assertEqual(prepared.grid_width, bw // images.DEEPSEEK41_PATCH)
                self.assertEqual(len(prepared.pixels), bh * bw * 3)
                llm_h = math.ceil(prepared.grid_height / images.DEEPSEEK41_DOWNSAMPLE)
                llm_w = math.ceil(prepared.grid_width / images.DEEPSEEK41_DOWNSAMPLE)
                self.assertEqual(prepared.tokens, llm_h * (llm_w + 1) + 2)
                self.assertLessEqual(prepared.tokens, images.DEEPSEEK41_MAX_TOKENS)

    def test_pad_color_matches_reference(self):
        """校验非正方形图像经 ImageOps.pad 后居中填充色为 (127, 127, 127)。"""
        src = Image.new("RGB", (600, 300), (10, 20, 30))
        buf = io.BytesIO()
        src.save(buf, format="PNG")
        prepared = images.prepare_deepseek41(buf.getvalue(), images.MAX_PIXELS)
        bh, bw = images.deepseek41_grid(300, 600, images.MAX_PIXELS)
        ref = ImageOps.pad(src, (bw, bh), color=(127, 127, 127))
        self.assertEqual(prepared.pixels, ref.tobytes())

    def test_transparent_png_is_composited(self):
        """校验带透明通道的 PNG 能无异常解码为 RGB 像素缓冲。"""
        prepared = images.prepare_deepseek41(
            self._png_bytes(400, 400, mode="RGBA"), images.MAX_PIXELS
        )
        self.assertEqual(prepared.patch, images.DEEPSEEK41_PATCH)
        self.assertGreater(prepared.tokens, 2)

    def test_family_and_chat_format_wiring(self):
        """校验 DeepSeek-V4.1-Flash 家族配置、图像格式与视觉前缀列表已正确注册。"""
        family = families.named("DeepSeek-V4.1-Flash")
        self.assertIsNotNone(family)
        self.assertTrue(family.vision)
        self.assertTrue(family.text_fallback)
        self.assertIs(family.image_format, images.DEEPSEEK41_IMAGES)
        self.assertEqual(chat_format.DEEPSEEK.image_pad, chat_format.DEEPSEEK_IMAGE)
        for prefix in ("vision.", "aligner.", "image_start", "image_newline", "image_end"):
            self.assertIn(prefix, upstream.VISION_TOWER)


class EngramHashGeneratorTests(unittest.TestCase):
    """验证 install/engram_hash.py 确定性素数筛选、乘数生成与二进制文件写出。"""

    def test_deterministic_primes_and_multipliers(self):
        """校验 16,000,000 附近质数序列与官方 PCG64 种子 10007*layer_id 乘数精确匹配。"""
        seen: set[int] = set()
        got = []
        cur = 16_000_000 - 1
        for _ in range(6):
            cur = engram_hash.find_next_prime(cur, seen)
            seen.add(cur)
            got.append(cur)
        self.assertEqual(got, [16000057, 16000079, 16000081, 16000097, 16000121, 16000129])

        mult = engram_hash.compute_hash_multipliers((1, 14), 4, 99092)
        self.assertEqual(
            mult.reshape(-1).tolist(),
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391,
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591,
            ],
        )

    def test_write_engram_hash_file_roundtrip(self):
        """校验基于最小 WordLevel tokenizer 与 config.json 原子写出并解析 engram_hash.bin。"""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        vocab = {"<pad>": 0, "hello": 1, "Hello": 2, "world": 3, "foo": 4, "bar": 5}
        tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))

        # 计算该 6 词表（"hello"/"Hello" 归一化合并后 compressed=5）在 engram_vocab_size=100 下的质数和
        seen: set[int] = set()
        layer_rows = []
        for _ in (1, 14):
            ps = []
            for _ in range(3):
                c = 99
                for _ in range(2):
                    c = engram_hash.find_next_prime(c, seen)
                    seen.add(c)
                    ps.append(c)
            layer_rows.append(sum(ps))

        with tempfile.TemporaryDirectory(prefix="ds41-engram-test-") as tmp:
            root = Path(tmp)
            tok_path = root / "tokenizer.json"
            cfg_path = root / "config.json"
            out_path = root / "engram_hash.bin"
            tok.save(str(tok_path))
            cfg_path.write_text(
                json.dumps(
                    {
                        "text_config": {
                            "vocab_size": 6,
                            "engram_layer_ids": [1, 14],
                            "engram_num_embeddings": layer_rows,
                            "engram_max_ngram_size": 4,
                            "engram_n_heads": 2,
                            "engram_vocab_size": 100,
                            "engram_compressed_vocab_size": 5,
                        }
                    }
                ),
                encoding="utf-8",
            )
            engram_hash.write_engram_hash_file(cfg_path, tok_path, out_path)
            raw = out_path.read_bytes()
            magic, ver, v_size, layers, ngram, heads, reserved = struct.unpack_from(
                "<8s6I", raw, 0
            )
            self.assertEqual((magic, ver, v_size, layers, ngram, heads, reserved),
                             (b"DS41ENGH", 1, 6, 2, 4, 2, 0))
            expected_bytes = 32 + 6 * 4 + (2 * 4 + 2 * 6 + 2 * 6) * 8
            self.assertEqual(len(raw), expected_bytes)
            token_map = struct.unpack_from("<6i", raw, 32)
            # "hello"(1) 与 "Hello"(2) 规范化后映射到同一个压缩 ID
            self.assertEqual(token_map[1], token_map[2])


if __name__ == "__main__":
    unittest.main()

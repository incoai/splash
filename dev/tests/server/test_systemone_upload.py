import gzip
import random
import sys
import unittest

from server import json_codec
from server.dialects import scoring
from server.errors import APIError, RequestValidationError
from server.protocol import MAX_IMAGE_SPANS
from server.systemone_upload import parse_upload

JSON = "application/json"
FORM = 'Multipart/Form-Data; boundary="cut"'


def compressed(data):
    yield "gzip", gzip.compress(data)
    if sys.version_info >= (3, 14):
        from compression import zstd
    else:
        from backports import zstd

    for known_size in (1, 0):
        options = {
            zstd.CompressionParameter.content_size_flag: known_size,
            zstd.CompressionParameter.checksum_flag: 1,
        }
        yield "zstd", zstd.compress(data, options=options)


def part(name, data, media=None, extra=""):
    header = f'Content-Disposition: form-data; name="{name}"{extra}\r\n'
    if media is not None:
        header += f"Content-Type: {media}\r\n"
    return b"--cut\r\n" + header.encode() + b"\r\n" + data + b"\r\n"


REQUEST = part("request", b"{}", JSON)
END = b"--cut--\r\n"


class SystemOneUploadTests(unittest.TestCase):
    def parse(self, payload, media=JSON, encoding="identity", limit=1 << 20):
        self.charges = []
        return parse_upload(
            bytearray(payload), media, encoding, limit, self.charges.append
        )

    def rejected(self, status, *args):
        with self.assertRaises(APIError) as caught:
            self.parse(*args)
        self.assertEqual(caught.exception.status, status)

    def test_exact_decoded_limit_and_reservation(self):
        data = '{"state":"照片"}'.encode().ljust(256 * 1024)
        for encoding, wire in [("identity", data), *compressed(data)]:
            with self.subTest(encoding=encoding, size=len(wire)):
                media = "Application/JSON; charset=utf-8"
                parsed = self.parse(wire, media, encoding, len(data))
                self.assertEqual(parsed, ({"state": "照片"}, {}))
                if encoding == "identity":
                    self.assertEqual(self.charges, [])
                else:
                    self.assertEqual(sum(self.charges), len(data))
                self.rejected(413, wire, media, encoding, len(data) - 1)
                self.assertLessEqual(sum(self.charges), len(data) - 1)

    def test_reservation_refusal_stops_decoding_before_a_truncated_trailer(self):
        def refuse(size):
            raise APIError(413, "input budget exhausted")

        for encoding, wire in compressed(b"{}".ljust(256 * 1024)):
            with (
                self.subTest(encoding=encoding, size=len(wire)),
                self.assertRaisesRegex(APIError, "input budget exhausted"),
            ):
                parse_upload(bytearray(wire[:-1]), JSON, encoding, 1 << 20, refuse)

    def test_compressed_body_is_one_complete_frame(self):
        for encoding, wire in compressed(b"{}"):
            corrupt = wire[:-1] + bytes([wire[-1] ^ 1])
            for invalid in (b"", b"bad", wire[:-1], corrupt, wire + b"x", wire * 2):
                with self.subTest(encoding=encoding, data=invalid):
                    self.rejected(400, invalid, JSON, encoding)

    def test_zstd_rejects_excessive_size_and_window_before_output(self):
        # A 1 TiB size claim needs only the frame header.
        header = bytes.fromhex("28 b5 2f fd e0") + (1 << 40).to_bytes(8, "little")
        self.rejected(413, header, JSON, "zstd")
        self.assertEqual(self.charges, [])
        # Unknown length, 16 MiB window, a single raw block holding {}.
        frame = bytes.fromhex("28 b5 2f fd 00 70 11 00 00") + b"{}"
        self.rejected(400, frame, JSON, "zstd")
        self.assertEqual(self.charges, [])

    def test_json_rules_apply_inside_and_outside_multipart(self):
        depth = json_codec.MAX_DEPTH
        deep = b'{"state":' + b"[" * depth + b"]" * depth + b"}"
        for data in (
            b"[]",
            b"null",
            b"{",
            b'{"bad":"\xff"}',
            b'{"n":1e400}',
            b'{"n":NaN}',
            b"\xef\xbb\xbf{}",
            "{}".encode("utf-16"),
            deep,
        ):
            form = part("request", data, JSON) + END
            for wire, media in ((data, JSON), (form, FORM)):
                with (
                    self.subTest(media=media, data=data),
                    self.assertRaises(APIError) as caught,
                ):
                    self.parse(wire, media)
                status, _, payload = scoring.ERRORS.answer(caught.exception)
                if data in (b"[]", b"null"):
                    self.assertIsInstance(caught.exception, RequestValidationError)
                    self.assertEqual(status, 422)
                    self.assertEqual(payload["detail"][0]["loc"], ["body"])
                else:
                    self.assertEqual(status, 400)
                    self.assertIn("JSON", payload["detail"]["message"])

    def test_files_keep_their_exact_bytes_and_names(self):
        binary = (
            b"\r\n--cut-prefix\r\n\x00\xff\n--cut\r\n--cut--suffix"
            + random.Random(42).randbytes(180000)
            + b"\r\n\r\n"
        )
        data = (
            part("request", b'{"state":1}', "application/json; charset=UTF-8")
            + part('图;\\"1', binary, "IMAGE/PNG", '; filename="photo;1.png"')
            + part("two", b"2", "image/jpeg")
            + part("three", b"3", "image/jpg")
            + part("four", b"4", "application/octet-stream")
            + part("five", b"5")
            + END
        )
        expected = {
            '图;"1': binary,
            "two": b"2",
            "three": b"3",
            "four": b"4",
            "five": b"5",
        }
        for encoding, wire in [("identity", data), *compressed(data)]:
            with self.subTest(encoding=encoding, size=len(wire)):
                body, files = self.parse(wire, FORM, encoding, len(data))
                self.assertEqual(body, {"state": 1})
                self.assertEqual(files, expected)
                for value in files.values():
                    self.assertIsInstance(value, bytes)
        media = "multipart/form-data; boundary=cut"
        self.assertEqual(self.parse(REQUEST + END.rstrip(), media), ({}, {}))

    def test_rejects_ambiguous_headers_and_invalid_part_order_or_types(self):
        file = part("photo", b"raw", "image/png")
        for parts in (
            file + REQUEST,
            part("body", b"{}", JSON),
            part("request", b"{}"),
            part("request", b"{}", "text/plain"),
            REQUEST + REQUEST,
            REQUEST + file + file,
            REQUEST + part("request", b"raw"),
            REQUEST + part("", b"raw"),
            REQUEST + part("  ", b"raw"),
            REQUEST + part("a", b"raw", "image/webp"),
            REQUEST + part("a", b"raw", ""),
            REQUEST + part("a", b"raw", extra='; NAME="b"'),
            REQUEST + part("a", b"raw", extra="\r\nContent-Transfer-Encoding: base64"),
            REQUEST + part("a", b"raw", extra="\r\nContent-Encoding: gzip"),
            REQUEST + file.replace(b"image/png", b"image/png\r\ncontent-TYPE: x"),
            REQUEST + file.replace(b"form-data", b"attachment"),
            REQUEST + file.replace(b'"photo"', b'"photo'),
            REQUEST + file.replace(b"photo", b"\xff"),
            REQUEST + file.replace(b"photo", b"a\nb"),
        ):
            with self.subTest(parts=parts):
                self.rejected(400, parts + END, FORM)

    def test_requires_exact_boundaries(self):
        for params in (
            "",
            '; boundary=""',
            "; boundary=cut; BOUNDARY=other",
            "; boundary=" + "x" * 71,
            '; boundary="cut\r\nX: y"',
            "; boundary=other",
        ):
            with self.subTest(params=params):
                self.rejected(400, REQUEST + END, "multipart/form-data" + params)
        for wire in (
            END,
            REQUEST,
            REQUEST + END[:-3],
            REQUEST + END + b"tail",
            b"--cut\r\n",
        ):
            with self.subTest(wire=wire):
                self.rejected(400, wire, FORM)

    def test_bounds_headers_and_file_count(self):
        long = "x" * 16384
        self.rejected(413, REQUEST + END, FORM + "; name=" + long)
        self.rejected(413, REQUEST + part(long, b"x") + END, FORM)
        many = b"".join(part(str(i), b"x") for i in range(MAX_IMAGE_SPANS + 1))
        self.rejected(413, REQUEST + many + END, FORM)

    def test_unsupported_content_type_and_encoding(self):
        self.rejected(415, b"{}", "text/plain")
        self.rejected(415, b"{}", JSON, "deflate")

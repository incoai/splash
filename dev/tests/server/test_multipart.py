import tracemalloc
import unittest

import httpx

from server import multipart
from server.errors import APIError
from server.multipart import File


class MultipartTest(unittest.TestCase):
    def read(self, **sent):
        """The fields of a form as a client writes it."""
        request = httpx.Request("POST", "http://localhost/", **sent)
        boundary = request.headers["Content-Type"].partition("boundary=")[2]
        return multipart.fields(bytearray(request.read()), boundary)

    def test_texts_and_files_keep_their_order_and_every_byte(self):
        data = b"\r\n--\0\xff\r\n"
        form = self.read(
            data={"prompt": "Ein K\u00e4tzchen\r\n\r\n--", "seed": 7},
            files=[
                ("image[]", ("a.png", data, "image/png")),
                ("image[]", ("b", b"", "image/webp")),
            ],
        )
        self.assertEqual(
            form,
            {
                "prompt": ["Ein K\u00e4tzchen\r\n\r\n--"],
                "seed": ["7"],
                "image[]": [
                    File("a.png", "image/png", data),
                    File("b", "image/webp", b""),
                ],
            },
        )

    def test_a_file_is_a_view_of_the_form(self):
        body = bytearray(
            b'--b\r\nContent-Disposition: form-data; name="a"; filename="a"'
        )
        body += b"\r\n\r\n" + bytes(10_000_000) + b"\r\n--b--"
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        [file] = multipart.fields(body, "b")["a"]
        self.assertLess(tracemalloc.get_traced_memory()[1], 1_000_000)
        self.assertEqual(len(file.data), 10_000_000)

    def test_a_form_that_is_not_whole_is_refused(self):
        part = b'--b\r\nContent-Disposition: form-data; name="a"\r\n\r\n1'
        self.assertEqual(
            multipart.fields(bytearray(part + b"\r\n--b--\r\n"), "b"), {"a": ["1"]}
        )
        many = (part + b"\r\n") * (multipart.MAX_PARTS + 1) + b"--b--"
        for body in (
            b"",
            b"--b",
            part,
            part + b"\r\n--b",
            b"--c--",
            b"xx--",
            b"--b\r\nno head\r\n--b--",
            b"--b\r\nContent-Type: text/plain\r\n\r\n1\r\n--b--",
            b'--b\r\nContent-Disposition: form-data; name="a"\r\n\r\n\xff\r\n--b--',
            many,
        ):
            with self.subTest(body=body[:80]), self.assertRaises(APIError) as refused:
                multipart.fields(bytearray(body), "b")
            self.assertEqual(refused.exception.status, 400)


if __name__ == "__main__":
    unittest.main()

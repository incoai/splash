"""The server's TLS listener: HTTPS over a certificate chain and key, and the
plain HTTP connections it closes without an answer."""

import datetime
import ipaddress
import socket
import tempfile
import unittest
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from dev.tests.server_fixtures import FakeRuntime, HarnessTestCase, chat_body
from server import server as api


def self_signed_certificate(directory):
    """A certificate for localhost and 127.0.0.1, and its private key, as
    the PEM files a start is given."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.datetime.now(datetime.UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert = Path(directory) / "cert.pem"
    key_file = Path(directory) / "key.pem"
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    return cert, key_file


class TlsTests(HarnessTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.cert, self.key = self_signed_certificate(directory)

    def context(self):
        return api.tls_context(self.cert, self.key)

    def test_serves_https_and_keeps_its_connections(self):
        harness = self.harness(FakeRuntime(), tls_context=self.context())
        # http.server's loop serves every request a TLS connection carries.
        connection = harness._connection()
        try:
            for path in ("/health", "/ready"):
                connection.request("GET", path)
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
        finally:
            connection.close()
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertIn(b'"instance"', payload)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", chat_body()
        )
        self.assertEqual(status, 200, payload)

    def test_plain_http_is_closed_without_an_answer(self):
        harness = self.harness(FakeRuntime(), tls_context=self.context())
        with socket.create_connection(harness.server.server_address, timeout=3) as raw:
            raw.sendall(
                b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            try:
                reply = raw.recv(4096)
            except ConnectionResetError:
                reply = b""
        self.assertFalse(reply.startswith(b"HTTP/"))
        self.assertEqual(harness.request("GET", "/health")[0], 200)

    def test_a_missing_certificate_or_key_is_refused(self):
        missing = Path(self.cert.parent) / "missing.pem"
        with self.assertRaises(OSError):
            api.tls_context(missing, self.key)
        with self.assertRaises(OSError):
            api.tls_context(self.cert, missing)


if __name__ == "__main__":
    unittest.main()

"""The Sparkle appcast of a desktop app release, signed with the release key."""

import base64
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from dev.tools import package_app

ROOT = Path(__file__).resolve().parents[2]
# The release key's account in the login keychain, under Sparkle's own service.
ACCOUNT = package_app.BUNDLE_ID
SERVICE = "https://sparkle-project.org"
# Where SwiftPM unpacks the Sparkle package that app/Package.swift pins.
TOOLS = ROOT / "app/.build/artifacts/sparkle/Sparkle/bin"
SPARKLE = "{http://www.andymatuschak.org/xml-namespaces/sparkle}"


def generate(image, notes, version, key_file):
    """The appcast generate_appcast writes for image and notes, signed with
    key_file or, by default, the login keychain's key."""
    with tempfile.TemporaryDirectory(prefix=".appcast-", dir=image.parent) as temporary:
        folder = Path(temporary)
        os.link(image, folder / image.name)
        shutil.copyfile(notes, folder / f"{image.stem}.md")
        key = ["--ed-key-file", str(key_file)] if key_file else ["--account", ACCOUNT]
        subprocess.run(
            [str(TOOLS / "generate_appcast"), *key]
            + ["--download-url-prefix", f"{package_app.RELEASES}/download/{version}/"]
            + ["--embed-release-notes"]
            + ["--full-release-notes-url", package_app.RELEASES]
            + ["-o", str(folder / "appcast.xml"), str(folder)],
            check=True,
        )
        return (folder / "appcast.xml").read_bytes()


def keychain_holds_key():
    """Whether a keychain holds the release key, found without reading it."""
    found = subprocess.run(
        ["security", "find-generic-password", "-s", SERVICE, "-a", ACCOUNT],
        capture_output=True,
    )
    return found.returncode == 0


def check(appcast, image, version, macos_min, build, previous):
    """Check that appcast offers image alone, signed with the release key, where
    generate_appcast only warns; previous is the last release's tag and build."""
    items = ElementTree.fromstring(appcast).findall("channel/item")
    if len(items) != 1:
        raise RuntimeError(f"the appcast offers {len(items)} updates, not 1")
    item = items[0]
    enclosure = item.find("enclosure")
    expected = {
        "url": f"{package_app.RELEASES}/download/{version}/{image.name}",
        "length": str(image.stat().st_size),
        "version": build,
        "shortVersionString": package_app.short_version(version),
        "minimumSystemVersion": macos_min,
    }
    found = {
        "url": enclosure.get("url"),
        "length": enclosure.get("length"),
        "version": item.findtext(f"{SPARKLE}version"),
        "shortVersionString": item.findtext(f"{SPARKLE}shortVersionString"),
        "minimumSystemVersion": item.findtext(f"{SPARKLE}minimumSystemVersion"),
    }
    if found != expected:
        raise RuntimeError(f"the appcast offers {found}, not {expected}")
    if previous and int(build) <= int(previous[1]):
        raise RuntimeError(
            f"the appcast offers build {build}, not above build {previous[1]} of "
            f"release {previous[0]}, whose apps Sparkle would not update"
        )
    key = base64.b64decode(package_app.SPARKLE_PUBLIC_KEY)
    signature = base64.b64decode(enclosure.get(f"{SPARKLE}edSignature", ""))
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature, image.read_bytes())
    except InvalidSignature:
        raise RuntimeError(
            f"{image.name} is not signed with the release key whose public half "
            "is SPARKLE_PUBLIC_KEY in dev/tools/package_app.py"
        ) from None

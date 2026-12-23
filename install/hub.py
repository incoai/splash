"""The Hugging Face Hub and its cache, as the installers read them.

A source is one repository at one commit (Repository): listed by the Hub,
read from that commit's snapshot in the Hub cache, or local files. An
installation pins every snapshot it links with a ref of its
own, refs/splash/<installation>/<commit>, so neither pruning the cache nor
another installation can remove its files; an assembly a server holds when
another replaces it keeps its snapshots pinned in its own name until it goes
(upstream.publish, assembly.collect_garbage). An installation also records
whose its pins are (PIN_OWNERS), so that those of one whose models root went
no longer keep its files. The commit the Hub names for a
default branch is recorded as refs/main, as huggingface_hub records a branch
it downloads, for installs without the Hub.

huggingface_hub is imported where it is used: the launcher imports the
installer modules before the environment that provides it exists, and the
tests replace its functions.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

from server import serve_options

from . import models
from .paths import PIN_OWNERS

# Seconds the Hub may take to resolve a revision before the installed
# assembly starts without it.
HUB_TIMEOUT = 5
# The variables that name a proxy, in either case (clients.PROXY_VARIABLES),
# and the hosts a proxy taken from the system never receives.
PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy")
DIRECT_HOSTS = ("127.0.0.1", "localhost", "::1")


def take_system_proxy(environment=os.environ):
    """Name the macOS system proxy, as System Settings and the proxy apps set
    it, in an environment that names none: the Hub's clients, httpx and
    hf-xet, take their proxy from the environment alone, so without it a Mac
    that reaches the Hub only through that proxy cannot download. Loopback and
    the hosts the system exempts stay direct (no_proxy), but for the entries
    httpx cannot read (_no_proxy_entry). An environment that names a proxy, or
    a Mac without one, is left as it is."""
    if any(
        value and name.lower() in PROXY_VARIABLES for name, value in environment.items()
    ):
        return
    try:
        import _scproxy
        import urllib.request

        proxies = urllib.request.getproxies_macosx_sysconf()
        exceptions = _scproxy._get_proxy_settings().get("exceptions", [])
    except (ImportError, AttributeError, OSError):
        return
    named = {s: proxies[s] for s in ("http", "https") if proxies.get(s)}
    if not named:
        return
    for scheme, url in named.items():
        environment[f"{scheme}_proxy"] = url
    inherited = environment.get("no_proxy") or environment.get("NO_PROXY") or ""
    hosts = ",".join((inherited, *DIRECT_HOSTS, *exceptions)).split(",")
    entries = filter(None, map(_no_proxy_entry, hosts))
    environment["no_proxy"] = ",".join(dict.fromkeys(entries))


def _no_proxy_entry(entry):
    """entry as httpx reads it in no_proxy, an IPv6 address without its
    brackets, or None where httpx cannot: it makes each entry a URL pattern,
    and one it cannot parse, as an IPv6 network (fe80::/10), fails every
    client it builds."""
    # Imported here for the start that needs no request (Repository.resolve).
    import ipaddress

    import httpx

    entry = entry.strip()
    address = entry[1:-1] if entry.startswith("[") and entry.endswith("]") else entry
    try:
        ipaddress.IPv6Address(address)
    except ValueError:
        pattern = entry if "://" in entry else f"all://*{entry}"
    else:
        entry, pattern = address, f"all://[{address}]"
    try:
        # The client reads the host too, which decodes a punycode name.
        httpx.URL(pattern).host
    except (httpx.InvalidURL, UnicodeError):
        return None
    return entry


# Seconds between two measurements of a download's progress.
PROGRESS_INTERVAL = 0.25
# Seconds after which a log gets a download's progress line even short of
# its next tenth (_ConsoleProgress).
LOG_PROGRESS_SECONDS = 30
# Seconds a download's caller waits on it at a time, the longest Ctrl+C
# takes to reach that caller (_interruptible).
INTERRUPT_INTERVAL = 0.1

# Whether Repository.download reports its progress as JSON lines, for a front
# end (report_json_progress), and the stream they go to: stdout where None.
json_progress = False
json_output = None


def report_json_progress(output=None):
    """Have every download report its progress as JSON lines on stdout
    (_download_progress), as `install/models.py ... prepare --json-progress`
    asks, or on output, as `splash generate --json` has them, whose installer
    prints to stderr; and huggingface_hub draw no progress bars: their
    carriage returns would run into those lines and the installer's own."""
    global json_progress, json_output
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    json_progress, json_output = True, output


def token():
    """The token Hub requests carry: HF_TOKEN, else the saved `hf auth login`;
    None to an endpoint that gets none (insecure_endpoint)."""
    from huggingface_hub import get_token

    if insecure_endpoint():
        return None
    return os.environ.get("HF_TOKEN") or get_token()


def insecure_endpoint() -> str | None:
    """HF_ENDPOINT where a token sent there could be read on the way: it is on
    another computer, and not https; None for any other."""
    from urllib.parse import urlsplit

    endpoint = os.environ.get("HF_ENDPOINT", "")
    url = urlsplit(endpoint)
    if not endpoint or url.scheme == "https" or url.hostname in DIRECT_HOSTS:
        return None
    return endpoint


def withhold_token():
    """Have huggingface_hub, which adds the token to its requests by itself, add
    none where HF_ENDPOINT gets none (insecure_endpoint)."""
    from huggingface_hub import constants

    if insecure_endpoint():
        constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True


def reason(error) -> str:
    """The Hub's reason for error on one line, with the configured token
    redacted and, for denied access, how to authenticate; of a gated repository
    what its reader has to do."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError

    endpoint = insecure_endpoint()
    withheld = (
        f"; HF_ENDPOINT, {endpoint}, is not https, so it gets no token"
        if endpoint
        else ""
    )
    if isinstance(error, GatedRepoError):
        return (
            f"its license has to be accepted first: open {_page(error)}, sign in to Hugging "
            "Face and accept it there, then run 'hf auth login', or set HF_TOKEN, "
            f"with a token of the same account that may read gated repositories{withheld}"
        )
    message = " ".join(str(error).split()) or type(error).__name__
    if secret := token():
        message = message.replace(secret, "[redacted]")
    if (
        isinstance(error, HfHubHTTPError)
        and error.response is not None
        and error.response.status_code in (401, 403)
    ):
        message += (
            "; set HF_TOKEN or run 'hf auth login' with access to this repository"
            + withheld
        )
    return message


def _page(error) -> str:
    """The page of the repository that a GatedRepoError refused: on Hugging Face,
    where its license is accepted, whichever HF_ENDPOINT refused it."""
    # /OWNER/NAME/resolve/... or /api/models/OWNER/NAME...
    path = error.response.url.path.removeprefix("/api/models")
    return "https://huggingface.co/" + "/".join(path.split("/")[1:3])


def failure_details(error) -> dict:
    """What the app words a refusal of access by beside its kind
    (models.ModelError.details): the Hub's status, and whether a token went
    with the request: with none no account is signed in, and with one 401 is a
    token the Hub does not know; and of a gated repository the page its license
    is accepted on."""
    from huggingface_hub.errors import GatedRepoError

    if failure_kind(error) not in ("auth", "gated"):
        return {}
    details = {"status": error.response.status_code, "signed_in": bool(token())}
    if isinstance(error, GatedRepoError):
        details["page"] = _page(error)
    return details


def failure_kind(error) -> str | None:
    """What the app words a Hub, network or disk failure by
    (models.ModelError.kind): no such repository, no connection (a SOCKS
    proxy's too, network_errors), a connection that dropped during the
    download ("interrupted"), access
    denied, or a disk that filled ("disk", without the figures
    _require_room gives, as a disk can fill after that check, which counts
    the purgeable space macOS frees only as it is needed); None for any
    other, which the app shows by its message, such as a revision or file
    the repository lacks. A gated repository, which huggingface_hub refuses
    as a RepositoryNotFoundError (GatedRepoError), is "gated": the app
    leads to its page and to signing in (failure_details)."""
    import httpx
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
    )
    from socksio.exceptions import SOCKSError

    status = (
        error.response.status_code
        if isinstance(error, HfHubHTTPError) and error.response is not None
        else None
    )
    if isinstance(error, GatedRepoError):
        return "gated"
    if isinstance(error, RepositoryNotFoundError):
        return "not_found"
    if status in (401, 403):
        return "auth"
    if isinstance(error, (httpx.ConnectError, httpx.TimeoutException, SOCKSError)):
        return "offline"
    if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError)):
        return "interrupted"
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "disk"
    return None


def network_errors():
    """What a Hub request raises where the Hub, the network, the cache or a
    proxy fails: OSError, httpx's errors, and socksio's, which httpx raises
    as they are where a SOCKS proxy's answer is no SOCKS reply, as ssh -D's
    when its far end cannot reach the Hub (it closes the channel)."""
    import httpx
    from socksio.exceptions import SOCKSError

    return (OSError, httpx.HTTPError, SOCKSError)


@contextmanager
def as_model_errors(context: str):
    """Report a Hub, network or cache failure in the block as a ModelError,
    "context: reason", which callers print without a traceback, classed for
    the app (failure_kind)."""
    try:
        yield
    except network_errors() as error:
        raise models.ModelError(
            f"{context}: {reason(error)}",
            kind=failure_kind(error),
            details=failure_details(error),
        ) from error


def folder_name(repo_id: str) -> str:
    """The folder of a model repository in any Hub cache."""
    return "models--" + repo_id.replace("/", "--")


def folder(repo_id: str) -> Path:
    """Where the Hub cache keeps repo_id."""
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / folder_name(repo_id)


def _repository_id(name: str) -> str:
    """The ID of the model repository a Hub cache keeps in the folder named
    name (folder_name)."""
    return name.removeprefix("models--").replace("--", "/")


def cached_repositories() -> list[str]:
    """The IDs of the model repositories the Hub cache holds."""
    from huggingface_hub import constants

    return sorted(
        _repository_id(path.name)
        for path in Path(constants.HF_HUB_CACHE).glob("models--*")
    )


def snapshot(repo_id: str, commit: str) -> Path:
    return folder(repo_id) / "snapshots" / commit


def cached_snapshots(repo_id: str) -> list[str]:
    """The commits of repo_id whose snapshots the Hub cache holds, the one
    whose folder changed last first."""
    snapshots = [
        path
        for path in (folder(repo_id) / "snapshots").glob("*")
        if models.is_hex_digest(path.name, 40) and path.is_dir()
    ]
    snapshots.sort(key=lambda path: path.stat().st_mtime_ns, reverse=True)
    return [path.name for path in snapshots]


def snapshot_commit(path: Path, repo_id: str) -> str:
    """The commit of path, which must be a snapshot folder of repo_id in a Hub
    cache, wherever that cache is."""
    if (
        path.parent.name != "snapshots"
        or path.parent.parent.name != folder_name(repo_id)
        or not models.is_hex_digest(path.name, 40)
    ):
        raise models.ModelError(f"{path} is not a snapshot of {repo_id} in a Hub cache")
    return path.name


def snapshot_of(path) -> Path | None:
    """The Hub snapshot folder a cached file's path lies in; None for a file
    outside any Hub cache."""
    for parent in Path(path).absolute().parents:
        if parent.parent.name == "snapshots":
            return parent
    return None


def _in_snapshot(path: Path) -> bool:
    """Whether path is a snapshot folder of a Hub cache or lies in one, told
    from its own parts, wherever that cache is and whether or not it is
    there: a model repository's folder (folder_name), `snapshots` and a
    commit, in that order, as snapshot builds one (snapshot_commit). A path
    through folders that are only named like some of these lies in none."""
    for candidate in (path, *path.parents):
        repo_id = _repository_id(candidate.parent.parent.name)
        try:
            snapshot_commit(candidate, models.validate_repo_id(repo_id))
        except models.ModelError:
            continue
        return True
    return False


def pin_owner(installation: Path) -> str:
    """The refs/splash folder holding an installation's pins, named by its
    selection link's path, or, for an assembly a server held when another
    replaced it, by the assembly's own path (upstream.publish), its folders
    resolved, with each part as its folder lists it (_listed): a
    case-insensitive volume (APFS) finds the link by its model's ID in any
    case, and the models root by any case of its path, and a start or a
    removal by another spelling must pin and unpin as the link's own name
    does, which garbage collection lists (assembly.collect_garbage). Each
    installation owns its references; Hub branch updates and other
    installations must not unpin this installation's current weights."""
    return hashlib.sha256(os.fsencode(_owner_link(installation))).hexdigest()


def _owner_link(installation: Path) -> Path:
    """The path pin_owner names installation's pins by."""
    owner = Path("/")
    for part in (installation.parent.resolve() / installation.name).parts[1:]:
        owner /= _listed(owner, part)
    return owner


def pin_owners(installation: Path) -> set[str]:
    """The owners whose pins are installation's own: pin_owner's, and the
    one an earlier release named them by, its path with the models root
    resolved as given and the link's own name, as it named every pin of a
    models root given in a case its folders do not list (SPLASH_DATA_DIR or
    --models). Where the two differ a case-insensitive volume finds both as
    the one link, so the earlier owner is no other installation's."""
    earlier = installation.parent.resolve() / installation.name
    return {pin_owner(installation), hashlib.sha256(os.fsencode(earlier)).hexdigest()}


def _listed(folder: Path, name: str) -> str:
    """name as folder lists it: itself, or the name of the entry a case- or
    normalization-insensitive volume finds by it (_file); name itself where
    folder lists no such entry, as before a link is made, or cannot be
    listed. An entry that goes between the listing and the look at it, as
    another process's file in a shared folder can, is passed over. The
    listing, not the kernel's path of the entry (F_GETPATH), which keeps
    the spelling a rename over it gave, as publishing a selection link by
    another spelling does (models.link_selection)."""
    try:
        names = os.listdir(folder)
        if name in names:
            return name
        entry = _file(folder / name)
        for listed in names:
            with suppress(FileNotFoundError):
                if _file(folder / listed) == entry:
                    return listed
    except OSError:
        pass
    return name


def pinned(path: Path, installation: Path) -> Path:
    """installation's pin of the snapshot at path, the reference pin writes:
    refs/splash/<installation>/<commit> in its repository's folder."""
    return path.parent.parent / "refs" / "splash" / pin_owner(installation) / path.name


def pins_of(path: Path, installation: Path) -> list[Path]:
    """installation's pins of the snapshot at path by each of its owners
    (pin_owners): the one pin writes, and one an earlier release wrote."""
    folder = path.parent.parent / "refs" / "splash"
    return [folder / owner / path.name for owner in sorted(pin_owners(installation))]


def pin(path: Path, repo_id: str, installation: Path) -> Path:
    """Pin the snapshot at path for installation (pinned), so pruning the Hub
    cache cannot remove files the installation links."""
    commit = snapshot_commit(path, repo_id)
    ref = pinned(path, installation)
    try:
        existing = ref.read_text()
    except FileNotFoundError:
        pass
    else:
        if existing != commit:
            raise models.ModelError(f"invalid installed snapshot reference: {ref}")
        return ref
    # A pin's content is its own name, so writers never disagree.
    _publish(ref, commit)
    return ref


def unpin(ref: Path):
    """Remove a pin (pinned), and its owner's folder once that is empty."""
    ref.unlink(missing_ok=True)
    with suppress(OSError):
        ref.parent.rmdir()


def record_owner(installation: Path):
    """Record in PIN_OWNERS whose installation's pins are, under the name of
    the folder they lie in (pin_owner): its selection link, and the UUID of
    the volume that holds it (_volume), unless recorded so already; or,
    where the link is not there or its volume has no UUID, remove that
    record. Call it before pinning and once the link is published: until
    then another models root takes the pins for an installation's that is
    there (_pin_scope), as it must while one is published, its pins written
    before its link, even where a link removed earlier left its record. A
    record that cannot be written or removed stays as it was."""
    link = _owner_link(installation)
    record = PIN_OWNERS / hashlib.sha256(os.fsencode(link)).hexdigest()
    with suppress(OSError):
        volume = _volume(link.parent) if os.path.lexists(link) else None
        if volume is None:
            record.unlink(missing_ok=True)
            return
        content = json.dumps({"link": str(link), "volume": volume})
        if not (record.is_file() and record.read_text() == content):
            _publish(record, content)


def _pin_scope(snapshot: Path, ref: Path) -> Path | None:
    """What this pin keeps. A standalone component in a snapshot subfolder
    owns that folder. An installation elsewhere, a pin of the snapshot root
    or one whose owner we cannot verify keeps the snapshot whole. Only a
    missing owner on its recorded volume has gone."""
    from . import components

    owner = ref.parent.name
    try:
        record = models.read_json(PIN_OWNERS / owner)
        link = Path(record["link"])
        volume = record["volume"]
        if hashlib.sha256(os.fsencode(link)).hexdigest() != owner or not volume:
            return snapshot
        pin = ref.lstat()
        if not stat.S_ISREG(pin.st_mode) or pin.st_size != len(snapshot.name):
            return snapshot
        if ref.read_bytes() != snapshot.name.encode():
            return snapshot
        try:
            status = link.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None if _volume(link.parent) == volume else snapshot
        if (
            stat.S_ISDIR(status.st_mode)
            and (root := snapshot.resolve()) in link.parents
            and link.resolve() == link
            and _volume(link.parent) == volume
            and components.pinned_adapter(root, link)
        ):
            return link
    except (models.ModelError, OSError, KeyError, TypeError, ValueError):
        pass
    return snapshot


def known_models_roots() -> list[Path] | None:
    """The models roots of this account whose installations may link files
    of the Hub cache, as far as it can tell: the app's, beside PIN_OWNERS,
    whose installations an earlier release made may have left no record,
    and the models root of each link recorded there (record_owner), two
    folders above it. A standalone component's record names no models root
    and is left out, wherever its volume is: its link is its own folder in a
    Hub snapshot (components.fetch, _in_snapshot), whose files its pin
    keeps. A root gone from the volume its record names is left out; None
    where one cannot be told apart from a root still there, as one whose
    volume is not mounted at its place or that cannot be looked at, whose
    installations may link any file."""
    # Derived from PIN_OWNERS so a test that moves those reads no real models root.
    roots, gone = {PIN_OWNERS.parent / "models"}, set()
    try:
        records = list(PIN_OWNERS.iterdir())
    except FileNotFoundError:
        records = []
    except OSError:
        return None
    for path in records:
        try:
            record = models.read_json(path)
            link, volume = Path(record["link"]), record["volume"]
        except (models.ModelError, KeyError, TypeError, ValueError):
            continue  # a record being written, or none: it names no root
        root = link.parent.parent
        if (
            not isinstance(volume, str)
            or _in_snapshot(link)
            or root in roots
            or (root, volume) in gone
        ):
            continue
        try:
            root.lstat()
        except (FileNotFoundError, NotADirectoryError):
            if _volume(root) != volume:
                return None
            gone.add((root, volume))
            continue
        except OSError:
            return None
        roots.add(root)
    return sorted(roots)


def _volume(path: Path) -> str | None:
    """The UUID of the volume that holds the nearest of path and its folders
    that is there: it names that volume wherever and whenever it is mounted,
    where a device number names the disk attached last at its place. None
    for a volume that has none, as devfs."""
    import ctypes

    def text(cf, string):
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFStringGetCString.argtypes = (
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_long,
            ctypes.c_uint32,
        )
        buffer = ctypes.create_string_buffer(64)
        utf8 = 0x08000100  # kCFStringEncodingUTF8
        if cf.CFStringGetCString(string, buffer, len(buffer), utf8):
            return buffer.value.decode()
        return None

    folder = next(p for p in (path, *path.parents) if p.exists())
    return _volume_property(folder, "kCFURLVolumeUUIDStringKey", text)


def release(entries, kept, owners, *, keep_shared=False) -> int:
    """Remove the Hub cache files an assembly that went linked, entries (the
    snapshot files its record names), and return the bytes freed: each entry
    no remaining installation links, kept naming the files the remaining
    assemblies link, compared as entries, not as the blobs they name; then
    the blobs the entries removed named, once no entry left in any snapshot
    of their repository names them; then the references to a snapshot that
    went and the Hub's listing of it, and what empties: an entry's folders up
    to its snapshot, and the Hub's folders of a repository whose snapshots and
    blobs are empty, with the repository's own unless something else lies in
    it. A snapshot an installation of another models root pins (a pin whose
    owner is not in owners and did not go: _pinned_elsewhere) keeps every
    entry. A pin of a component subfolder keeps its entries. The files the
    installations of the other models roots this account knows link are among
    kept, pinned or not (assembly.collect_garbage). With keep_shared, as an
    update asks, so does one another tool has downloaded into (_holds_others),
    which may use the rest, and nobody asked for them to go as a deletion
    does. Nothing else is touched: no
    entry or blob the assembly did not link, such as another tool's download
    of the same commit or a download under way, and no partial .incomplete
    file. It only frees space: a failure is a warning (models.freeing), and
    the rest goes on."""
    kept = list(kept)
    kept_entries, kept_files = _identities(kept, os.lstat), _identities(kept, os.stat)
    snapshots = {}
    for entry in map(Path, entries):
        if (snapshot := snapshot_of(entry)) is not None:
            snapshots.setdefault(snapshot, set()).add(entry)
    freed = 0
    # Each repository folder an entry went from -> the blobs those named.
    named = {}
    for snapshot, paths in sorted(snapshots.items()):
        folder = snapshot.parent.parent
        protected = _pinned_elsewhere(snapshot, owners)
        if snapshot in protected:
            continue
        if keep_shared and _holds_others(snapshot, paths, kept_entries):
            continue
        blobs = named.setdefault(folder, set())
        with models.freeing():
            folders = {_file(path) for path in protected}
            for entry in sorted(paths):
                try:
                    if _file(entry) in kept_entries:
                        continue
                    if folders and folders & _identities(entry.parents, os.stat):
                        continue
                    if entry.is_symlink():
                        blobs.add(entry.resolve())
                except FileNotFoundError:
                    continue
                freed += _unlink(entry)
                _remove_empty(entry.parent, snapshot)
            if not snapshot.exists():
                _remove_references(folder, snapshot.name)
    for folder, blobs in named.items():
        with models.freeing():
            left = _identities((folder / "snapshots").rglob("*"), os.stat)
            for blob in sorted(blobs):
                try:
                    identity = _file(blob, os.stat)
                    ours = os.path.samefile(blob.parent, folder / "blobs")
                except FileNotFoundError:
                    continue
                if ours and identity not in left and identity not in kept_files:
                    freed += _unlink(blob)
            if not any((folder / "snapshots").glob("*")) and not any(
                (folder / "blobs").glob("*")
            ):
                _remove_repository(folder)
    return freed


def _pinned_elsewhere(snapshot, owners):
    """Folders protected by other owners. Retire the pins of owners that
    went, or even hf cache prune would keep their snapshots."""
    protected = set()
    for ref in (snapshot.parent.parent / "refs" / "splash").glob(f"*/{snapshot.name}"):
        if ref.parent.name in owners:
            continue
        scope = _pin_scope(snapshot, ref)
        if scope is not None:
            protected.add(scope)
        else:
            with models.freeing():
                unpin(ref)
    return protected


def _holds_others(snapshot, entries, kept):
    """Whether another tool has downloaded into snapshot: it holds a file that
    is neither one of entries nor one of kept, the entries remaining
    assemblies link. Splash downloads what it links and reads a repository's
    JSON metadata besides, so those leave no sign, nor does the .DS_Store
    Finder writes; a whole repository's download leaves its other weights,
    README.md or .gitattributes."""
    files = (
        path
        for path in snapshot.rglob("*")
        if path.suffix != ".json"
        and path.name != ".DS_Store"
        and not (path.is_dir() and not path.is_symlink())
    )
    return bool(_identities(files, os.lstat) - _identities(entries, os.lstat) - kept)


def _remove_references(folder, commit):
    """Remove the references that name commit, whose snapshot went: the Hub's
    cache scan refuses a repository with a reference to a missing commit,
    which would hide the commits it still holds. And the listing of commit's
    files huggingface_hub keeps as it downloads a snapshot."""
    for ref in (folder / "refs").rglob("*"):
        if ref.is_file() and ref.read_bytes().strip() == commit.encode():
            ref.unlink()
    (folder / "trees" / f"{commit}.json").unlink(missing_ok=True)


def _remove_repository(folder):
    """Remove the folders the Hub cache keeps of a repository, then its own,
    unless something else, a user's file or another tool's, lies in it."""
    for name in ("snapshots", "blobs", "refs", "trees", ".no_exist"):
        if (folder / name).exists():
            shutil.rmtree(folder / name)
    with suppress(OSError):
        folder.rmdir()


def _identities(paths, status):
    """The (device, inode) of each of paths by status, os.lstat for the path
    itself or os.stat for the file a link names; a path that names nothing
    is left out."""
    identities = set()
    for path in paths:
        try:
            identities.add(_file(path, status))
        except (FileNotFoundError, NotADirectoryError):
            continue
    return identities


def _unlink(path) -> int:
    """Remove the file or link at path, and return the bytes this frees: a
    file's size once its last link goes; nothing for a symbolic link or a
    path already gone."""
    try:
        status = path.lstat()
        path.unlink()
    except FileNotFoundError:
        return 0
    if stat.S_ISREG(status.st_mode) and status.st_nlink == 1:
        return status.st_size
    return 0


def _remove_empty(folder, top):
    """Remove folder, then each of its parents up to top, while each is
    empty."""
    while folder.is_relative_to(top):
        try:
            folder.rmdir()
        except OSError:
            return
        folder = folder.parent


def retire_other_pins(pins, replaced=()):
    """Remove the installation's pins beside pins, and beside replaced, its
    pins before these, which may be in repositories pins do not name. Call
    it only after publishing and verifying the installation these pin; other
    installations own other folders. replaced may name a cache by another
    path than pins do, so pins are told apart as files (_file)."""
    try:
        kept = {_file(ref) for ref in pins}
        for folder in {ref.parent for ref in (*pins, *replaced)}:
            for previous in folder.iterdir() if folder.is_dir() else ():
                if (
                    models.is_hex_digest(previous.name, 40)
                    and _file(previous) not in kept
                ):
                    previous.unlink()
    except OSError as error:
        # Keeping an old pin uses cache space but cannot invalidate the
        # verified installation or its successfully retained current pin.
        models.warn(f"could not retire old Hub cache references: {error}")


def _file(path, status=os.lstat):
    """The entry at path, however the path spells it (through a symbolic link
    to a folder, or in another case on a case-insensitive volume): its device
    and inode. By default a symbolic link at path is itself, not the file it
    names, so one that names nothing is no pin rather than an error; os.stat
    takes the file it names."""
    result = status(path)
    return result.st_dev, result.st_ino


def repair_pins(installation: Path, snapshots):
    """Pin a verified installation's (snapshot, repository ID) pairs again,
    restoring a pin that was lost or never written, and the record of whose
    they are (record_owner), which one an earlier release pinned for lacks,
    and retire its older pins. Only local files are written; a read-only
    cache leaves the verified model usable, with a warning."""
    try:
        pins = [pin(path, repo_id, installation) for path, repo_id in snapshots]
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        models.warn(
            "the verified model can be used, but its Hub cache reference could "
            f"not be retained; protect this snapshot from external cache pruning: {error}"
        )
        return
    if pins:
        record_owner(installation)
    retire_other_pins(pins)


class Repository:
    """One source at one commit: a Hub repository at the commit its revision
    resolved to, listed by the Hub (paths None) or read from that commit's
    cached snapshot, or local files (revision None): a draft directory, or
    the files a model is prepared from (local.py). The commit of a verified
    installation that starts without the Hub is not listed at all: that
    installation's links name its files."""

    def __init__(
        self,
        name,
        revision,
        files,
        paths=None,
        *,
        sizes=None,
        unreachable_reason=None,
        unreachable_kind=None,
        unreachable_details=None,
        default_branch=False,
    ):
        self.name, self.revision, self.files = name, revision, files
        # Whether revision is the commit the Hub named for the default
        # branch, which a download records (_record_default_branch).
        self.default_branch = default_branch
        # Each file's local path, for a cached snapshot or local files.
        self.paths = paths
        # Hub filename -> (bytes, blob ID), to report what a download fetches.
        self.sizes = sizes or {}
        # Why the Hub did not resolve this source, when its cached snapshot
        # stands in, that failure's class (failure_kind) and what the app
        # words it by (failure_details); None when no stand-in was needed.
        self.unreachable_reason = unreachable_reason
        self.unreachable_kind = unreachable_kind
        self.unreachable_details = unreachable_details

    @property
    def listed(self):
        """Whether the Hub listed this source this start (resolve): not local
        files or a cached snapshot (paths), nor a commit known without a
        listing (no files)."""
        return self.paths is None and bool(self.files)

    @classmethod
    def local_directory(cls, path):
        path = Path(path)
        if not path.is_dir():
            raise models.ModelError(f"local draft directory not found: {path}")
        return cls.local_files(str(path), _paths(path))

    @classmethod
    def local_files(cls, name, paths):
        """name, the local files paths maps each file name to, wherever each
        lies."""
        return cls(name, None, set(paths), dict(paths))

    @classmethod
    def cached(
        cls,
        name,
        commit,
        path=None,
        *,
        unreachable_reason=None,
        unreachable_kind=None,
        unreachable_details=None,
    ):
        """name at commit from its snapshot folder in a Hub cache, path, by
        default HF_HUB_CACHE's, without the Hub; only the files downloaded
        before are available."""
        path = path or snapshot(name, commit)
        if not path.is_dir():
            raise models.ModelError(f"the Hub cache has no snapshot {commit} of {name}")
        paths = _paths(path)
        return cls(
            name,
            commit,
            set(paths),
            paths,
            unreachable_reason=unreachable_reason,
            unreachable_kind=unreachable_kind,
            unreachable_details=unreachable_details,
        )

    @classmethod
    def resolve(
        cls,
        name,
        revision=None,
        *,
        installation=None,
        installed=None,
        unreachable=None,
        unreachable_kind=None,
        unreachable_details=None,
    ):
        """name at the commit revision names now; this decides whether the
        Hub is asked.

        Only an absolute path is a local directory (parse_draft_model makes
        --draft-model absolute; a target is always a Hub ID). installed is the
        commit a verified installation records, whose links name its files
        wherever HF_HUB_CACHE points now; with it, a commit revision (which
        never moves) or HF_HUB_OFFLINE returns that commit, unlisted, without a
        request or a look at the Hub cache. Otherwise one request resolves
        revision; a default branch's commit is recorded here where it is
        installed, else once a download of it ends (_record_default_branch).
        When the Hub cannot answer, installed stands in the same way, with
        unreachable_reason, its class (unreachable_kind, failure_kind) and
        what the app words it by (unreachable_details, failure_details);
        without it, a cached snapshot does
        (_cached_commits); without either, the ModelError carries both for the
        app. unreachable, unreachable_kind and unreachable_details, from
        another repository this start, stand for the Hub's answer without a
        request. A different
        revision is never substituted here; offline, a default branch's GGUF
        variant the recorded snapshot lacks may be taken from another
        (upstream._cached_holding)."""
        from huggingface_hub import constants

        if Path(name).is_absolute():
            return cls.local_directory(name)
        models.validate_repo_id(name)
        if installed and (
            constants.HF_HUB_OFFLINE or models.is_hex_digest(revision, 40)
        ):
            return cls(name, installed, frozenset())
        details = None
        if constants.HF_HUB_OFFLINE:
            # Not a network failure: the reason, which the app shows as it
            # is, names the setting.
            why, kind = "HF_HUB_OFFLINE is set", None
        elif unreachable:
            why, kind, details = unreachable, unreachable_kind, unreachable_details
        else:
            # Only a request needs the client and the Hub's API: an offline
            # or pinned start of an installed model imports neither (httpx
            # alone took 67 ms of that start's 0.14 s). The clients take the
            # system's proxy from the environment (take_system_proxy).
            take_system_proxy()
            # Every other request follows this one.
            withhold_token()
            from huggingface_hub import HfApi

            try:
                info = HfApi().model_info(
                    name, revision=revision, files_metadata=True, timeout=HUB_TIMEOUT
                )
            except network_errors() as error:
                why, kind = reason(error), failure_kind(error)
                details = failure_details(error)
            else:
                if not models.is_hex_digest(info.sha, 40):
                    raise models.ModelError(
                        f"the Hub did not resolve {name} to a commit"
                    )
                if revision is None and info.sha == installed:
                    _record_default_branch(name, info.sha)
                return cls(
                    name,
                    info.sha,
                    {item.rfilename for item in info.siblings},
                    sizes={
                        item.rfilename: (
                            item.size,
                            item.lfs.sha256 if item.lfs else item.blob_id,
                        )
                        for item in info.siblings
                        if item.size is not None
                    },
                    default_branch=revision is None,
                )
        if installed:
            return cls(
                name,
                installed,
                frozenset(),
                unreachable_reason=why,
                unreachable_kind=kind,
                unreachable_details=details,
            )
        commits = _cached_commits(name, revision, installation)
        for commit in commits:
            if snapshot(name, commit).is_dir():
                return cls.cached(
                    name,
                    commit,
                    unreachable_reason=why,
                    unreachable_kind=kind,
                    unreachable_details=details,
                )
        branch = revision or "the default branch"
        if commits:
            cache = "the Hub cache has no snapshot of " + ", ".join(commits)
        elif installation is not None:
            cache = (
                "neither this installation nor the Hub cache records a commit "
                f"for {branch}"
            )
        else:
            cache = f"the Hub cache records no commit for {branch}"
        raise models.ModelError(
            f"cannot resolve {name}: {why}; {cache}", kind=kind, details=details
        )

    def _require(self, name):
        if name not in self.files:
            if self.unreachable_reason:
                raise models.ModelError(
                    f"could not reach the Hub ({self.unreachable_reason}), and "
                    f"the Hub cache lacks {name} of {self.name}",
                    kind=self.unreachable_kind,
                    details=self.unreachable_details,
                )
            raise models.ModelError(f"missing {name} in {self.name}")
        if not models.is_safe_path(name):
            raise models.ModelError(f"unsupported file name in {self.name}: {name}")

    def file(self, name):
        self._require(name)
        if self.paths is not None:
            return self.paths[name]
        from huggingface_hub import hf_hub_download

        self._remove_cut([name])
        return Path(hf_hub_download(self.name, name, revision=self.revision))

    def open(self, name, *, block_size=8 << 20):
        """A binary stream of one file read on demand: reading a GGUF header
        costs a few range requests, not a download, each of the bytes asked
        for and block_size more."""
        self._require(name)
        if self.paths is not None:
            return self.paths[name].open("rb")
        from huggingface_hub import HfFileSystem, try_to_load_from_cache

        self._remove_cut([name])
        cached = try_to_load_from_cache(self.name, name, revision=self.revision)
        if isinstance(cached, str):
            return open(cached, "rb")
        return HfFileSystem().open(
            f"{self.name}/{name}", "rb", revision=self.revision, block_size=block_size
        )

    def stored(self, names):
        """(bytes, blob ID) of each of names the Hub lists: what a download
        of names comes to, the blobs the Hub cache has and those it lacks."""
        if self.paths is not None:
            return []
        return [self.sizes[n] for n in names if n in self.sizes]

    def missing(self, names):
        """(bytes, blob ID) of each of names whose blob the Hub cache lacks,
        or holds in another size than the Hub lists (_remove_cut): what a
        download of names fetches. A name it could not get is refused."""
        for name in names:
            self._require(name)
        if self.paths is not None:
            return []
        blobs = folder(self.name) / "blobs"
        return [
            (size, blob)
            for size, blob in self.stored(names)
            if not blob or size_of(blobs / blob) != size
        ]

    def _remove_cut(self, names):
        """Remove the blob of each of names the Hub cache holds in another
        size than the Hub lists, as a crash or an interrupted copy of the
        cache cuts one short: huggingface_hub and delta.update take a blob
        that is there for whole, and an assembly its name for its digest
        (assembly._digest)."""
        blobs = folder(self.name) / "blobs"
        for size, blob in self.stored(names):
            if blob and size_of(blobs / blob) not in (None, size):
                (blobs / blob).unlink(missing_ok=True)

    def cached_paths(self, names):
        """Where the Hub cache has each of names once they are downloaded:
        its entry in the snapshot and its blob, which another commit's entry
        may name already (stored)."""
        if self.paths is not None:
            return [self.paths[name] for name in names if name in self.paths]
        blobs = folder(self.name) / "blobs"
        return [snapshot(self.name, self.revision) / name for name in names] + [
            blobs / blob for _, blob in self.stored(names) if blob
        ]

    def download(self, names, *, reserve=0, within=None):
        """Each of names -> its local path, downloading what the cache lacks:
        of a weight file another commit's cached snapshot holds, only the
        tensors that changed (_update). reserve is the bytes of the downloads
        that follow this one into the Hub cache, which its room check counts
        too, so that a disk without room for all of them refuses the first
        (_require_room); the bytes another process has of a file it downloads
        now, which this one waits for, have their room. within, (repository,
        bytes, bytes in all), reports this download as part of that
        repository's, on top of the bytes its other parts have. Before a
        download, the partial files killed ones left in the repository's
        blobs folder are removed, and names' blobs that were cut short.
        Ctrl+C stops the wait for it at once (_interruptible)."""
        fetch = self.missing(names)
        if self.paths is not None:
            return {name: self.paths[name] for name in names}
        blobs = folder(self.name) / "blobs"
        if fetch:
            _remove_partial_files(blobs)
            self._remove_cut(names)
            fetch = self._update(names, reserve)
        total = sum(size for size, _ in fetch)
        if fetch:
            _require_room(blobs, total - _written(blobs, fetch) + reserve)
            print(
                f"Fetching {len(fetch)} file(s), {total / 1e9:.2f} GB, "
                f"from {self.name}@{self.revision[:12]}; cached files are reused.",
                flush=True,
            )
        with _download_progress(
            self.name, blobs, self.stored(names), fetch, within
        ) as counted:
            path = Path(_fetch(self.name, self.revision, sorted(names), counted, blobs))
        if self.default_branch:
            _record_default_branch(self.name, self.revision)
        return {name: path / name for name in names}

    def _update(self, names, reserve):
        """Take each of names whose blob the Hub cache lacks from the copy
        another commit's cached snapshot holds, fetching only what changed
        (delta.update), and return (bytes, blob ID) of each still missing: a
        repository's new commit fetches its changed files whole only where
        that cannot be done. Each counts the rest still missing, and reserve,
        as the downloads that follow it."""
        from . import delta

        for name in sorted(names):
            others = [other for other in names if other != name]
            delta.update(
                self, name, sum(size for size, _ in self.missing(others)) + reserve
            )
        return self.missing(names)

    def identity(self):
        return {"repo": self.name, "revision": self.revision}


def loop_adapter_folder(adapter, *, cached=False):
    """The local folder --loop-adapter names: a local one as it is; a Hub
    repository's (serve_options.HubLoopAdapter) once its files are in the Hub
    cache, the commit the default branch names asked for and fetched unless
    HF_HUB_OFFLINE is set (Repository.resolve). With cached, the files the
    Hub cache holds at the commit it records for that branch are taken
    without a request: `install/models.py prepare --loop-adapter` fetches an
    adapter once, ahead of the offline starts that serve it. Where the Hub
    does not answer and the snapshot that stands in lacks the folder, as
    that of another adapter of the repository, the refusal is the Hub's, by
    its kind; a download that fails is worded by its kind, as a model's
    (as_model_errors)."""
    if not isinstance(adapter, serve_options.HubLoopAdapter):
        return adapter
    with as_model_errors(f"cannot fetch {adapter}"):
        if cached:
            for commit in _cached_commits(adapter.repo, None, None):
                path = snapshot(adapter.repo, commit) / adapter.folder
                if all(
                    (path / name).is_file() for name in serve_options.LOOP_ADAPTER_FILES
                ):
                    return path
        names = [
            f"{adapter.folder}/{name}" for name in serve_options.LOOP_ADAPTER_FILES
        ]
        repository = Repository.resolve(adapter.repo)
        return repository.download(names)[names[0]].parent


def _paths(directory):
    """Each file under directory, by its name relative to it, -> its path."""
    return {
        p.relative_to(directory).as_posix(): p
        for p in directory.rglob("*")
        if p.is_file()
    }


def _cached_commits(name, revision, installation):
    """The commits of name whose cached snapshots may stand in for revision
    without the Hub, most specific first: revision itself when it is a
    commit; the commit installation recorded, then the ones it pinned
    (refs/splash); then the cache's record of the branch or tag (refs/main,
    _record_default_branch). Other installations' pins are not among them: a
    pin does not say which revision it was installed for (only a GGUF
    variant the recorded snapshot lacks is looked for in every snapshot,
    upstream._cached_holding). The record is read as it is, so a damaged
    installation can be rebuilt."""
    if models.is_hex_digest(revision, 40):
        return [revision.lower()]
    commits = []
    if installation is not None:
        try:
            sources = models.read_json(installation / "model.json").get("sources")
        except models.ModelError:
            sources = None
        if isinstance(sources, dict):
            commits += [
                source.get("revision")
                for source in sources.values()
                if isinstance(source, dict) and source.get("repo") == name
            ]
        refs = [
            ref
            for owner in pin_owners(installation)
            if (pins := folder(name) / "refs" / "splash" / owner).is_dir()
            for ref in pins.iterdir()
        ]
        refs.sort(key=lambda ref: ref.stat().st_mtime_ns, reverse=True)
        commits += [ref.name for ref in refs]
    try:
        commits.append(
            (folder(name) / "refs" / (revision or "main")).read_text().strip()
        )
    except OSError:
        pass
    return list(dict.fromkeys(c for c in commits if models.is_hex_digest(c, 40)))


def _record_default_branch(name, commit):
    """Record commit as name's default branch in the Hub cache, refs/main, as
    huggingface_hub does when it downloads the branch (Splash downloads by
    commit, which records no branch), so a new selection of it installs without
    the Hub (_cached_commits). It is recorded only where the cache holds the
    commit's files, so no record names what the cache lacks: once a download
    of them ends (Repository.download), or when the Hub names the commit a
    verified installation records and its snapshot is here (resolve). A
    snapshot folder alone is no sign: a download that failed leaves the files
    read before it, such as a draft's config.json (upstream.draft_files),
    whose commit would then stand in for the older one the cache holds
    whole. It is written only when it changes, so a read-only cache is left
    alone."""
    if not snapshot(name, commit).is_dir():
        return
    ref = folder(name) / "refs" / "main"
    try:
        if not ref.is_file() or ref.read_text().strip() != commit:
            _publish(ref, commit)
    except OSError:
        # A cache this process cannot write keeps no record; the resolve
        # stands, and only a new selection of the branch needs the Hub then.
        pass


def _publish(path, content):
    """Write content to path by rename, which file systems without hard links
    (exFAT) support too, so a reader sees all of it or none."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            # Readable by every account, as huggingface_hub writes its refs:
            # a cache may be shared.
            os.fchmod(temporary.fileno(), 0o644)
            temporary.write(content.encode())
            temporary.flush()
            os.fsync(temporary.fileno())
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)


def room():
    """The bytes that the Hub cache's volume has for a download: with those of the
    partial files that one removes first (remove_abandoned_downloads), as much as they
    take on the disk."""
    from huggingface_hub import constants

    cache = Path(constants.HF_HUB_CACHE)
    taken = 0
    for partial in cache.glob("models--*/blobs/*.*.incomplete"):
        with suppress(OSError):
            taken += partial.stat().st_blocks * 512
    return _available_bytes(_there(cache)) + taken


def _there(folder):
    """folder, or the nearest one over it that is there."""
    return next(p for p in (folder, *folder.parents) if p.exists())


def _require_room(blobs, needed):
    """Refuse a download of needed bytes into the blobs folder that its volume
    has no room for, before it fills the disk: the Hub cache can be on
    another volume (HF_HOME, HF_HUB_CACHE) than the home folder. The refusal
    is of kind "disk", with the bytes needed and available, which the app
    words; its message, with the cache's path, is for the log."""
    available = _available_bytes(_there(blobs))
    if needed > available:
        raise models.ModelError(
            f"not enough disk space: the installation needs "
            f"{needed / 1e9:.2f} GB and {available / 1e9:.2f} GB is available "
            f"in {blobs.parent.parent}",
            kind="disk",
            details={"needed": needed, "available": available},
        )


def _available_bytes(path):
    """The bytes the volume of path takes for a download the user asked for,
    as Finder counts them: with the purgeable space macOS frees as it is
    needed, which statvfs leaves out (6.6 GB of 53 GB on one Mac). That count
    reads 0 off volumes Finder does not show (mounted nobrowse), so the larger
    of it and statvfs's free bytes decides."""
    import ctypes
    import shutil

    def number(cf, value):
        cf.CFNumberGetValue.restype = ctypes.c_bool
        cf.CFNumberGetValue.argtypes = (
            ctypes.c_void_p,
            ctypes.c_long,
            ctypes.POINTER(ctypes.c_int64),
        )
        important = ctypes.c_int64()
        sint64 = 4  # kCFNumberSInt64Type
        cf.CFNumberGetValue(value, sint64, ctypes.byref(important))
        return important.value

    key = "kCFURLVolumeAvailableCapacityForImportantUsageKey"
    important = _volume_property(path, key, number) or 0
    return max(important, shutil.disk_usage(path).free)


def _volume_property(path, key, read):
    """read(cf, value) of the value Core Foundation (cf) gives of key, the
    name of a kCFURLVolume…Key, for the volume of path, which must be there;
    None where it gives none."""
    import ctypes

    cf = ctypes.CDLL(
        "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    )
    cf.CFURLCreateFromFileSystemRepresentation.restype = ctypes.c_void_p
    cf.CFURLCreateFromFileSystemRepresentation.argtypes = (
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_bool,
    )
    cf.CFURLCopyResourcePropertyForKey.restype = ctypes.c_bool
    cf.CFURLCopyResourcePropertyForKey.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    )
    cf.CFRelease.argtypes = (ctypes.c_void_p,)
    name = os.fsencode(path)
    url = cf.CFURLCreateFromFileSystemRepresentation(None, name, len(name), True)
    if not url:
        return None
    value = ctypes.c_void_p()
    found = cf.CFURLCopyResourcePropertyForKey(
        url, ctypes.c_void_p.in_dll(cf, key), ctypes.byref(value), None
    )
    cf.CFRelease(url)
    if not (found and value):
        return None
    result = read(cf, value)
    cf.CFRelease(value)
    return result


def remove_abandoned_downloads():
    """Remove the partial files killed downloads left in every repository the
    Hub cache holds (_remove_partial_files), not only in one about to
    download again: the app's Cancel and Quit kill a download, whose partial
    files no download reuses, of a model that may never download again. The
    files it finished stay, for its next download to go on from. A folder
    that cannot be swept is a warning (models.freeing)."""
    from huggingface_hub import constants

    for blobs in sorted(Path(constants.HF_HUB_CACHE).glob("models--*/blobs")):
        with models.freeing():
            _remove_partial_files(blobs)


def _remove_partial_files(blobs):
    """Remove the partial files in the blobs folder that no live download
    writes. huggingface_hub writes a blob to <blob>.<random>.incomplete, a
    name no later download reuses, and holds <Hub cache>/.locks/<repository
    folder>/<blob>.lock until it renames or removes that file, so a killed
    download leaves it behind. A blob's partial files are removed only while
    that lock is taken here without waiting, as huggingface_hub takes it, so
    a live download of any process keeps its own and none starts
    meanwhile."""
    from filelock import FileLock, Timeout

    locks = blobs.parent.parent / ".locks" / blobs.parent.name
    partial = {}
    for path in blobs.glob("*.*.incomplete"):
        partial.setdefault(path.name.split(".", 1)[0], []).append(path)
    for blob, paths in partial.items():
        try:
            # Created group-writable when missing, as huggingface_hub does.
            with FileLock(locks / f"{blob}.lock", mode=0o664, blocking=False):
                for path in paths:
                    path.unlink(missing_ok=True)
        except Timeout:
            pass  # a live download holds it


def _fetch(repo_id, revision, names, counted, blobs):
    """snapshot_download of names into the blobs folder, counted by the tqdm
    class counted: under Xet one file at a time, as hf_xet fetches each file
    over many connections of its own, and four files at once can make
    Hugging Face's storage refuse every request with 429 Too Many Requests;
    over HTTPS four at a time. A Xet download that fails, which hf_xet raises
    as a RuntimeError, starts again over HTTPS, which huggingface_hub retries
    on 429, from the files it finished, and the rest of the process downloads
    over HTTPS too (HF_HUB_DISABLE_XET). Each file has a call of its own: of
    several in one, huggingface_hub has begun the next, of 27 GB perhaps, by
    the time it sees that one failed, and raises that once the next is whole.
    Over HTTPS the up to three that are under way are waited for all the same."""
    from huggingface_hub import constants, snapshot_download

    def download(workers):
        over = threading.Event()  # a file failed, or the download was stopped

        def one(name):
            if over.is_set():
                return None
            try:
                return snapshot_download(
                    repo_id,
                    revision=revision,
                    allow_patterns=[name],
                    max_workers=1,
                    tqdm_class=counted,
                )
            except BaseException:
                over.set()
                raise

        def every():
            with ThreadPoolExecutor(workers) as pool:
                return list(pool.map(one, names))[0]

        try:
            return _interruptible(every)
        finally:
            over.set()

    if constants.HF_HUB_DISABLE_XET or not importlib.util.find_spec("hf_xet"):
        return download(4)
    try:
        return download(1)
    except RuntimeError as error:
        print(
            f"Xet download from {repo_id} failed ({reason(error)}); "
            "downloading over HTTPS.",
            flush=True,
        )
    constants.HF_HUB_DISABLE_XET = True
    _remove_partial_files(blobs)
    counted.received = 0
    return download(4)


def read_range(repo_id, revision, name, start, length):
    """length bytes of name at revision of repo_id from start, read from the
    Hub by one range request, as huggingface_hub reads a file's range
    (HfFileSystem), retried where the connection drops; a ModelError where
    the Hub serves other bytes than those asked for."""
    import httpx
    from huggingface_hub import constants, hf_hub_url
    from huggingface_hub.utils import (
        build_hf_headers,
        hf_raise_for_status,
        http_stream_backoff,
    )

    headers = {
        **build_hf_headers(),
        "Range": f"bytes={start}-{start + length - 1}",
        # Compression would answer a range with the whole file.
        "Accept-Encoding": "identity",
    }
    url = hf_hub_url(repo_id, name, revision=revision)
    for attempt in range(3):
        try:
            with http_stream_backoff(
                "GET", url, headers=headers, timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT
            ) as response:
                hf_raise_for_status(response)
                if response.status_code != 206:
                    raise models.ModelError(f"the Hub did not serve a range of {name}")
                data = bytearray()
                for chunk in response.iter_bytes():
                    data += chunk
                    if len(data) > length:
                        break
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException):
            if attempt == 2:
                raise
            continue
        if len(data) != length:
            raise models.ModelError(f"the Hub served a range of {name} of another size")
        return bytes(data)


def _interruptible(call, *args, **kwargs):
    """call(*args, **kwargs) on a thread of its own: its result returned
    here, or its exception raised. This thread joins it every
    INTERRUPT_INTERVAL, so Ctrl+C raises KeyboardInterrupt here at once;
    interrupted in its own thread, snapshot_download would first let each
    pool thread finish its file, tens of seconds. The interrupted call goes
    on, and install/models.py ends the installer without the exit-time join
    of its pool (concurrent.futures joins every pool thread at exit, daemon
    or not)."""
    outcome = {}

    def run():
        try:
            outcome["result"] = call(*args, **kwargs)
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive():
        thread.join(INTERRUPT_INTERVAL)
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


@contextmanager
def _awake():
    """Keep the Mac from going to sleep by itself while a download runs, for hours
    perhaps, whoever asked for it; caffeinate ends with this process at the latest."""
    command = ["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]
    with subprocess.Popen(command, stdin=subprocess.DEVNULL) as awake:
        try:
            yield
        finally:
            awake.terminate()


@contextmanager
def _download_progress(repo_id, blobs, files, fetch, within=None):
    """Report the download in the block of files, (bytes, blob ID) pairs in
    the blobs folder, of which it fetches those in fetch, in bytes: as JSON
    lines with json_progress, else on the console
    (_ConsoleProgress); and yield the tqdm class the block's
    snapshot_download counts with, whose bars draw nothing: huggingface_hub's
    own counts files, 0 of 2 for minutes. Done first the bytes of the files
    the folder has whole, so that a download started again goes on from what
    the one before finished, then, measured every PROGRESS_INTERVAL, whenever
    it grew, those and the bytes received, and done == total once the block
    succeeds. Received is what the network has brought or what the folder
    holds of fetch, whichever is more, and at most the total: under Xet a
    file is written in order from chunks that arrive out of order and wait in
    memory, so the folder alone can stay at 0 for minutes, then jump. within
    reports the block as a part of a larger download (Repository.download)."""
    counted = _network_counter()
    if not fetch:
        yield counted
        return
    total = sum(size for size, _ in files)
    had = total - sum(size for size, _ in fetch)
    repo_id, before, whole = within or (repo_id, 0, total)
    report = _report_progress if json_progress else _ConsoleProgress()
    stop = threading.Event()

    def measure():
        done = had
        while not stop.wait(PROGRESS_INTERVAL):
            written = _written(blobs, fetch)
            now = had + min(max(written, counted.received), total - had)
            # A partial file renamed to its blob between the listing and its
            # size goes uncounted once, so only growth is reported.
            if now > done:
                done = now
                try:
                    report(repo_id, before + done, whole)
                except BrokenPipeError:
                    # The reader has gone, which ends the download as a stop
                    # does (models.take_stop_signals).
                    os.kill(os.getpid(), signal.SIGTERM)
                    return

    report(repo_id, before + had, whole)
    thread = threading.Thread(target=measure)
    thread.start()
    succeeded = False
    try:
        with _awake():
            yield counted
        succeeded = True
    finally:
        stop.set()
        thread.join()
        if succeeded:
            report(repo_id, before + total, whole)
        if isinstance(report, _ConsoleProgress):
            report.close()


class _ConsoleProgress:
    """A download's bytes on stdout, beside its Fetching line: on a terminal
    one line rewritten at each report, ended with the download, whether it
    succeeds or not (close); in a log, as `splash serve` relays the
    installer's output, a line at each tenth of the total and whenever
    LOG_PROGRESS_SECONDS pass without one, so that a log of an 8 GB download
    holds about a dozen lines, and one of 65 GB at 10 MB/s a line every 30 s
    rather than every eleven minutes."""

    def __init__(self):
        self.terminal = sys.stdout.isatty()
        self.tenths = -1
        self.written = 0.0
        self.open = False

    def __call__(self, repo_id, done, total):
        line = (
            f"Downloading {repo_id}: {done / 1e9:.2f} of {total / 1e9:.2f} GB "
            f"({100 * done // max(total, 1)}%)"
        )
        tenths = 10 * done // max(total, 1)
        now = time.monotonic()
        if self.terminal:
            self.open = done != total
            sys.stdout.write(f"\r{line}\033[K{'' if self.open else chr(10)}")
        elif tenths > self.tenths or now - self.written >= LOG_PROGRESS_SECONDS:
            self.tenths, self.written = tenths, now
            sys.stdout.write(line + "\n")
        sys.stdout.flush()

    def close(self):
        """End the terminal's line, which a download that failed, or one of
        several parts, left open."""
        if self.open:
            self.open = False
            sys.stdout.write("\n")
            sys.stdout.flush()


# The progress bar snapshot_download counts the bytes from the network on, as
# huggingface_hub names it.
NETWORK_BAR = "huggingface_hub.snapshot_download.transfer"


def _network_counter():
    """A tqdm class for snapshot_download that counts in `received` the bytes
    its network bar is told have arrived, and draws none of its bars."""
    from huggingface_hub.utils import tqdm

    lock = threading.Lock()

    class Counted(tqdm):
        monitor_interval = 0  # no thread to redraw what is not drawn
        received = 0

        def __init__(self, *args, **kwargs):
            self.network = kwargs.get("name") == NETWORK_BAR
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if self.network and n:
                with lock:
                    Counted.received += n
            return super().update(n)

    return Counted


def size_of(path):
    """The bytes of the file at path; None where none is there, or none that this
    user may read, as a cache made with sudo has them."""
    try:
        return path.stat().st_size
    except OSError:
        return None


def _written(blobs, fetch):
    """The bytes the blobs folder holds of fetch, (bytes, blob ID) pairs, in
    whole or partial files (_blob_bytes)."""
    held = _blob_bytes(blobs)
    return sum(min(size, held.get(blob, 0)) for size, blob in fetch)


def _blob_bytes(blobs):
    """Each blob in the blobs folder -> the most bytes a file of it holds,
    <blob> itself or a partial <blob>.<random>.incomplete; none before the
    folder exists."""
    try:
        entries = list(os.scandir(blobs))
    except FileNotFoundError:
        return {}
    held = {}
    for entry in entries:
        try:
            size = entry.stat().st_size
        except FileNotFoundError:
            continue  # renamed to its blob or removed since the listing
        blob = entry.name.partition(".")[0]
        held[blob] = max(held.get(blob, 0), size)
    return held


def _report_progress(repo_id, done, total):
    # One write per line, newline included, then a flush, so a front end
    # reading stdout, or the log it shares with stderr, sees whole lines.
    output = json_output or sys.stdout
    event = {"event": "download", "repo": repo_id, "done": done, "total": total}
    output.write(json.dumps(event) + "\n")
    output.flush()

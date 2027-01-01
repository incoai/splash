"""The Hugging Face Hub and its cache. huggingface_hub is imported where it is used, as
the launcher imports the installer before its environment exists."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path

from server import serve_options

from . import families, models
from .clients import LOOPBACK_HOSTS, PROXY_VARIABLES
from .paths import PIN_OWNERS

# Where macOS mounts disks, each under its name, or another while that is taken.
VOLUMES = Path("/Volumes")
# Seconds the Hub may take to resolve a revision before the installed
# assembly starts without it.
HUB_TIMEOUT = 5
# What a page in place of the Hub's JSON raises, the latter where it is not UTF-8 either.
NO_JSON = (json.JSONDecodeError, UnicodeDecodeError)


def take_proxies(environment=os.environ):
    """Have environment, from which alone httpx and hf-xet take their proxies, name the
    macOS system's where it names none, and exempt only hosts httpx can read."""
    if not any(
        value and name.lower() in PROXY_VARIABLES for name, value in environment.items()
    ):
        _take_system_proxy(environment)
    for name in [name for name in environment if name.lower() == "no_proxy"]:
        entries = filter(None, map(_no_proxy_entry, environment[name].split(",")))
        environment[name] = ",".join(dict.fromkeys(entries))


def _take_system_proxy(environment):
    """Name the macOS system proxy in environment; loopback and what the system exempts
    stay direct."""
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
    environment["no_proxy"] = ",".join((inherited, *LOOPBACK_HOSTS, *exceptions))


def _no_proxy_entry(entry):
    """entry as httpx reads it in no_proxy, or None where it cannot: one it cannot
    parse, as an IPv6 network, fails every client it builds."""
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


# What Splash reads of a snapshot without linking it, a borrowed tokenizer's own among
# it (upstream.borrowed_tokenizer), and what Finder leaves there (_holds_others).
UNLINKED_FILES = {
    "manifest.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    ".DS_Store",
    *(
        name
        for family in families.FAMILIES
        if family.tokenizer_release
        for name, _ in family.tokenizer_release.files
    ),
}
# Seconds between two measurements of a download's progress.
PROGRESS_INTERVAL = 0.25
# Seconds after which a log gets a download's progress line even short of
# its next tenth (_ConsoleProgress).
LOG_PROGRESS_SECONDS = 30
# Seconds a download's caller waits on it at a time, the longest Ctrl+C
# takes to reach that caller (_interruptible).
INTERRUPT_INTERVAL = 0.1
# Xet is left for HTTPS where XET_SLOTS slots of XET_SLOT seconds in a row each bring
# under XET_CRAWL bytes a second, and under XET_KEPT bytes of the file came (_XetWatch).
XET_SLOTS = 4
XET_SLOT = 15
XET_CRAWL = 50_000
XET_KEPT = 256_000_000

# Whether Repository.download reports its progress as JSON lines on stdout,
# for a front end (report_json_progress).
json_progress = False

# Whether this process left Xet for HTTPS (_leave_xet).
left_xet = False


def report_json_progress():
    """Have every download report its progress as JSON lines on stdout, and
    huggingface_hub draw no bars, which would run into them."""
    global json_progress
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    json_progress = True


def token():
    """The token Hub requests carry: HF_TOKEN, else the saved `hf auth login`."""
    from huggingface_hub import get_token

    return os.environ.get("HF_TOKEN") or get_token()


def reason(error) -> str:
    """The Hub's reason for error on one line, with the configured token
    redacted and, for denied access, how to authenticate."""
    from huggingface_hub.errors import HfHubHTTPError

    if isinstance(error, NO_JSON):
        return "what came is no JSON, as where a network's sign-in page answers"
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
        )
    return message


def failure_kind(error) -> str | None:
    """What the app words a failure by, None for one it shows by its message. A
    GatedRepoError is a RepositoryNotFoundError too: test it first."""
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
        return "auth"
    if isinstance(error, RepositoryNotFoundError):
        return "not_found"
    if status in (401, 403):
        return "auth"
    if isinstance(
        error, (httpx.ConnectError, httpx.TimeoutException, SOCKSError, *NO_JSON)
    ):
        return "offline"
    if isinstance(error, (httpx.NetworkError, httpx.RemoteProtocolError)):
        return "interrupted"
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "disk"
    return None


def network_errors():
    """What a Hub request raises where the Hub, the network, the cache or a proxy fails:
    socksio's errors as they are, httpx's InvalidURL or a ValueError for a proxy, address
    or token it cannot read, and json's ValueErrors for a page that is no JSON."""
    import httpx
    from socksio.exceptions import SOCKSError

    return (OSError, ValueError, httpx.HTTPError, httpx.InvalidURL, SOCKSError)


@contextmanager
def as_model_errors(context: str):
    """Report a Hub, network or cache failure in the block as a ModelError, "context:
    reason", with the kind the app words it by."""
    try:
        yield
    except network_errors() as error:
        raise models.ModelError(
            f"{context}: {reason(error)}", kind=failure_kind(error)
        ) from error


def folder_name(repo_id: str) -> str:
    """The folder of a model repository in any Hub cache."""
    return "models--" + repo_id.replace("/", "--")


def folder(repo_id: str, cache=None) -> Path:
    """Where the Hub cache, or cache, keeps repo_id."""
    from huggingface_hub import constants

    return Path(cache or constants.HF_HUB_CACHE) / folder_name(repo_id)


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
    """Whether path is a snapshot folder of a Hub cache or lies in one, told from its
    parts alone, there or not."""
    for candidate in (path, *path.parents):
        repo_id = _repository_id(candidate.parent.parent.name)
        try:
            snapshot_commit(candidate, models.validate_repo_id(repo_id))
        except models.ModelError:
            continue
        return True
    return False


def pin_owner(installation: Path) -> str:
    """The refs/splash folder of the pins of a selection link, or of a replaced assembly
    a server holds: a digest of its path, the same however the path is spelled."""
    return hashlib.sha256(os.fsencode(_owner_link(installation))).hexdigest()


def _owner_link(installation: Path) -> Path:
    """The path pin_owner names installation's pins by."""
    owner = Path("/")
    for part in (_kernel_path(installation.parent) / installation.name).parts[1:]:
        owner /= _listed(owner, part)
    return owner


def _kernel_path(folder: Path) -> Path:
    """The kernel's path of folder, there yet or not, by the nearest parent it can open:
    resolve does not know the firmlinks that join /System/Volumes/Data to /."""
    folder = folder.resolve()
    for there in (folder, *folder.parents):
        with suppress(OSError):
            descriptor = os.open(there, os.O_RDONLY | os.O_DIRECTORY)
            try:
                path = fcntl.fcntl(descriptor, fcntl.F_GETPATH, bytes(1024))
            finally:
                os.close(descriptor)
            return Path(os.fsdecode(path.rstrip(b"\0"))) / folder.relative_to(there)
    return folder


def pin_owners(installation: Path) -> set[str]:
    """pin_owner's, the one an earlier release gave installation where the models root
    was named in another case, and those of its links while its disk was mounted under
    another name."""
    earlier = installation.parent.resolve() / installation.name
    owners = {pin_owner(installation), hashlib.sha256(os.fsencode(earlier)).hexdigest()}
    link = _owner_link(installation)
    if link.is_relative_to(VOLUMES):
        with suppress(OSError):
            volume = _volume(link.parent)
            owners |= {
                owner
                for owner, former, recorded in _owner_records()
                if recorded == volume and _on_volume(former, volume) == link
            }
    return owners


def _listed(folder: Path, name: str) -> str:
    """name as folder lists it, or itself where it is not listed: F_GETPATH keeps the
    spelling that a rename over the entry gave."""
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
    # A pin's content is its own name, so writers never disagree.
    _publish(ref, commit)
    return ref


def unpin(ref: Path):
    """Remove a pin (pinned), and its owner's folder once that is empty."""
    ref.unlink(missing_ok=True)
    with suppress(OSError):
        ref.parent.rmdir()


def record_owner(installation: Path):
    """Record in PIN_OWNERS whose installation's pins are, or remove the record while
    its link is not there; called before pinning and after publishing."""
    link = _owner_link(installation)
    record = PIN_OWNERS / hashlib.sha256(os.fsencode(link)).hexdigest()
    with suppress(OSError):
        volume = _volume(link.parent) if os.path.lexists(link) else None
        if volume is None:
            record.unlink(missing_ok=True)
            return
        _publish(record, json.dumps({"link": str(link), "volume": volume}))


def _owner_records() -> list[tuple[str, Path, str]]:
    """The owner, link and volume of each record of record_owner's."""
    try:
        paths = list(PIN_OWNERS.iterdir())
    except FileNotFoundError:
        return []
    records = []
    for path in paths:
        # One being written, or none, names no link.
        with suppress(models.ModelError, KeyError, TypeError):
            record = models.read_json(path)
            records.append((path.name, Path(record["link"]), record["volume"]))
    return records


def _pin_scope(snapshot: Path, ref: Path) -> Path | None:
    """The folder this pin keeps: a component's own, else the whole snapshot. None once
    its owner is gone (_on_volume)."""
    from . import components

    owner = ref.parent.name
    try:
        record = models.read_json(PIN_OWNERS / owner)
        link = Path(record["link"])
        volume = record["volume"]
        if (
            hashlib.sha256(os.fsencode(link)).hexdigest() != owner
            or not volume
            or not stat.S_ISREG(ref.lstat().st_mode)
            or ref.read_bytes() != snapshot.name.encode()
        ):
            return snapshot
        if (link := _on_volume(link, volume)) is None:
            return snapshot
        try:
            status = link.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return None
        if (
            stat.S_ISDIR(status.st_mode)
            and (root := snapshot.resolve()) in link.parents
            and link.resolve() == link
            and components.pinned_adapter(root, link)
        ):
            return link
    except (models.ModelError, OSError, KeyError, TypeError, ValueError):
        pass
    return snapshot


def known_models_roots() -> list[Path] | None:
    """The other models roots of this account whose installations may link Hub files, but
    for those on a disk not mounted, whose pins keep theirs (_pin_scope); None where one
    cannot be told gone."""
    # Derived from PIN_OWNERS so a test that moves those reads no real models root.
    roots, seen = {PIN_OWNERS.parent / "models"}, set()
    try:
        records = _owner_records()
    except OSError:
        return None
    for _, link, volume in records:
        root = link.parent.parent
        if not isinstance(volume, str) or _in_snapshot(link) or (root, volume) in seen:
            continue
        seen.add((root, volume))
        try:
            if not os.path.lexists(root) and not (root := _on_volume(root, volume)):
                continue
            root.lstat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            return None
        roots.add(root)
    return sorted(roots)


def _on_volume(path: Path, volume: str) -> Path | None:
    """path, there or not, on the disk of UUID volume by the name it has now; None while
    that is not mounted. Off VOLUMES path itself: a new Mac's disk has another UUID."""
    if not path.is_relative_to(VOLUMES) or _volume(path) == volume:
        return path
    for disk in VOLUMES.glob("*"):
        if _volume(disk) == volume:
            return disk.joinpath(*path.relative_to(VOLUMES).parts[1:])
    return None


def _volume(path: Path) -> str | None:
    """The UUID of the volume that holds path or its nearest folder that is there, None
    without one: a device number names the disk attached last."""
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
    """Remove entries no file of kept names, their blobs and what empties, and return
    the bytes freed; a snapshot pinned elsewhere, or shared with keep_shared, stays."""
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
    """Folders other owners pin; pins of owners that went are removed, or hf cache prune
    would keep their snapshots."""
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
    """Whether another tool has downloaded into snapshot: it holds a file no assembly
    links, beyond those of UNLINKED_FILES."""
    files = (
        path
        for path in snapshot.rglob("*")
        if path.name not in UNLINKED_FILES
        and not (path.is_dir() and not path.is_symlink())
    )
    return bool(_identities(files, os.lstat) - _identities(entries, os.lstat) - kept)


def _remove_references(folder, commit):
    """Remove the references to commit, whose snapshot went: the Hub's cache scan
    refuses a repository with one to a missing commit."""
    for ref in (folder / "refs").rglob("*"):
        if ref.is_file() and ref.read_bytes().strip() == commit.encode():
            ref.unlink()


def _remove_repository(folder):
    """Remove the folders the Hub cache keeps of a repository, then its own,
    unless something else, a user's file or another tool's, lies in it."""
    for name in ("snapshots", "blobs", "refs", "trees", ".no_exist"):
        if (folder / name).exists():
            shutil.rmtree(folder / name)
    with suppress(OSError):
        folder.rmdir()


def _identities(paths, status):
    """The (device, inode) of each of paths that names something, by os.lstat or
    os.stat."""
    identities = set()
    for path in paths:
        try:
            identities.add(_file(path, status))
        except (FileNotFoundError, NotADirectoryError):
            continue
    return identities


def _unlink(path) -> int:
    """Remove the file or link at path, and return the bytes this frees: a file's, once
    its last link goes."""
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
    """Remove the installation's pins beside pins, in their repositories and in those of
    replaced; only once the installation they pin is published."""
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
    """The device and inode of the entry at path, however it is spelled; a symbolic
    link's own, unless status is os.stat."""
    result = status(path)
    return result.st_dev, result.st_ino


def repair_pins(installation: Path, snapshots):
    """Pin a verified installation's (snapshot, repository ID) pairs again and retire
    its older pins; a read-only cache is a warning."""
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
    retire_other_pins(pins, [r for p, _ in snapshots for r in pins_of(p, installation)])


class Repository:
    """One source at one commit: listed by the Hub (paths None), read from a cached
    snapshot, or local files (revision None)."""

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
        default_branch=False,
    ):
        self.name, self.revision, self.files = name, revision, files
        # Whether revision is the commit the Hub named for the default
        # branch, which a download records (_record_default_branch).
        self.default_branch = default_branch
        # Where downloads go, None for the Hub cache.
        self.cache = None
        # Each file's local path, for a cached snapshot or local files.
        self.paths = paths
        # Hub filename -> (bytes, blob ID), to report what a download fetches.
        self.sizes = sizes or {}
        # Why the Hub did not resolve this source and a cached snapshot stands in.
        self.unreachable_reason = unreachable_reason
        self.unreachable_kind = unreachable_kind

    @property
    def listed(self):
        """Whether the Hub listed this source at this start."""
        return self.paths is None and bool(self.files)

    @property
    def blobs(self):
        return folder(self.name, self.cache) / "blobs"

    @classmethod
    def local_directory(cls, path):
        path = Path(path)
        if not path.is_dir():
            raise models.ModelError(f"local draft directory not found: {path}")
        return cls.local_files(str(path), _paths(path))

    @classmethod
    def local_draft(cls, path):
        """A local draft: a DFlash2 draft's directory, or a DSpark draft's
        GGUF file, the one file of its source."""
        path = Path(path)
        if path.suffix == ".gguf" and path.is_file():
            return cls.local_files(str(path), {path.name: path})
        return cls.local_directory(path)

    @classmethod
    def local_files(cls, name, paths):
        """name, the local files paths maps each file name to, wherever each
        lies."""
        return cls(name, None, set(paths), dict(paths))

    @classmethod
    def cached(
        cls, name, commit, path=None, *, unreachable_reason=None, unreachable_kind=None
    ):
        """name at commit from its snapshot folder path, by default HF_HUB_CACHE's,
        without the Hub."""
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
    ):
        """name at the commit revision names now, asked for unless installed answers it.
        Without the Hub installed or a cached snapshot of that revision stands in."""
        from huggingface_hub import constants

        if Path(name).is_absolute():
            return cls.local_draft(name)
        models.validate_repo_id(name)
        if installed and (
            constants.HF_HUB_OFFLINE or models.is_hex_digest(revision, 40)
        ):
            return cls(name, installed, frozenset())
        if constants.HF_HUB_OFFLINE:
            # Not a network failure: the reason, which the app shows as it
            # is, names the setting.
            why, kind = "HF_HUB_OFFLINE is set", None
        elif unreachable:
            why, kind = unreachable, unreachable_kind
        else:
            # Imported only here: an offline or pinned start does without httpx.
            take_proxies()
            from huggingface_hub import HfApi

            try:
                info = HfApi().model_info(
                    name, revision=revision, files_metadata=True, timeout=HUB_TIMEOUT
                )
            except network_errors() as error:
                why, kind = reason(error), failure_kind(error)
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
            )
        commits = _cached_commits(name, revision, installation)
        for commit in commits:
            if snapshot(name, commit).is_dir():
                return cls.cached(
                    name, commit, unreachable_reason=why, unreachable_kind=kind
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
        raise models.ModelError(f"cannot resolve {name}: {why}; {cache}", kind=kind)

    def _require(self, name):
        if name not in self.files:
            raise models.ModelError(f"missing {name} in {self.name}")
        if not models.is_safe_path(name):
            raise models.ModelError(f"unsupported file name in {self.name}: {name}")

    def file(self, name):
        self._require(name)
        if self.paths is not None:
            return self.paths[name]
        from huggingface_hub import constants, hf_hub_download

        try:
            return Path(hf_hub_download(self.name, name, revision=self.revision))
        except (RuntimeError, ConnectionError) as error:  # hf_xet's, as in _fetch
            if constants.HF_HUB_DISABLE_XET:
                raise
            _leave_xet(f"from {self.name} failed ({reason(error)})")
        return self.file(name)

    def open(self, name, *, block_size=8 << 20):
        """A binary stream of one file, read on demand by range requests."""
        self._require(name)
        if self.paths is not None:
            return self.paths[name].open("rb")
        from huggingface_hub import HfFileSystem, try_to_load_from_cache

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
        """(bytes, blob ID) of each of names whose blob the Hub cache lacks:
        what a download of names fetches."""
        return [
            (size, blob)
            for size, blob in self.stored(names)
            if not (blob and (self.blobs / blob).exists())
        ]

    def download(self, names, *, reserve=0):
        """Each of names -> its local path, downloading what the cache lacks. reserve:
        the bytes of the downloads that follow, for the room check."""
        for name in names:
            self._require(name)
        if self.paths is not None:
            return {name: self.paths[name] for name in names}
        blobs = self.blobs
        fetch = self.missing(names)
        if fetch:
            _remove_partial_files(blobs)
            fetch = self._update(names, reserve)
        total = sum(size for size, _ in fetch)
        if fetch:
            _require_room(blobs, total + reserve)
            print(
                f"Fetching {len(fetch)} file(s), {total / 1e9:.2f} GB, "
                f"from {self.name}@{self.revision[:12]}; cached files are reused.",
                flush=True,
            )
        with _download_progress(self.name, blobs, self.stored(names), fetch) as counted:
            path = Path(_fetch(self, sorted(names), counted))
        if self.default_branch:
            _record_default_branch(self.name, self.revision)
        return {name: path / name for name in names}

    def _update(self, names, reserve):
        """Take each of names the cache lacks from another commit's copy, fetching only
        what changed (delta.update); return (bytes, blob ID) of those still missing."""
        from . import delta

        for name in sorted(names):
            others = [other for other in names if other != name]
            delta.update(
                self, name, sum(size for size, _ in self.missing(others)) + reserve
            )
        return self.missing(names)

    def located(self, names):
        """The local path of each of names, there or not yet downloaded."""
        if self.paths is not None:
            return {self.paths[name] for name in names}
        return {snapshot(self.name, self.revision) / name for name in names}

    def identity(self):
        return {"repo": self.name, "revision": self.revision}


def loop_adapter_folder(adapter, *, cached=False):
    """The local folder --loop-adapter names, a Hub repository's once its files are
    cached; with cached, without a request."""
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
        if repository.unreachable_reason and not repository.files.issuperset(names):
            raise models.ModelError(
                f"cannot fetch {adapter}: could not reach the Hub "
                f"({repository.unreachable_reason}), and the Hub cache lacks it",
                kind=repository.unreachable_kind,
            )
        return repository.download(names)[names[0]].parent


def _paths(directory):
    """Each file under directory, by its name relative to it, -> its path."""
    return {
        p.relative_to(directory).as_posix(): p
        for p in directory.rglob("*")
        if p.is_file()
    }


def _cached_commits(name, revision, installation):
    """The commits of name whose snapshots may stand in for revision without the Hub,
    most specific first. A pin of another installation does not say its revision."""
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
                if isinstance(source, dict)
                and str(source.get("repo")).lower() == name.lower()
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
    except (OSError, UnicodeDecodeError):
        pass
    return list(dict.fromkeys(c for c in commits if models.is_hex_digest(c, 40)))


def _record_default_branch(name, commit):
    """Record commit as refs/main, for installs without the Hub: only once the cache
    holds its files, as a download that failed leaves a snapshot too."""
    if not snapshot(name, commit).is_dir():
        return
    # A cache this process cannot write keeps no record; the resolve stands,
    # and only a new selection of the branch needs the Hub then.
    with suppress(OSError):
        _publish(folder(name) / "refs" / "main", commit)


def _publish(path, content):
    """Write content to path, unless it holds just that, by rename, which file systems
    without hard links (exFAT) support too, so a reader sees all of it or none."""
    with suppress(FileNotFoundError):
        if path.read_bytes() == content.encode():
            return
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


def _require_room(blobs, needed):
    """Refuse a download of needed bytes, with kind "disk", that the volume of the blobs
    folder has no room for."""
    existing = next(p for p in (blobs, *blobs.parents) if p.exists())
    available = _available_bytes(existing)
    if needed > available:
        raise models.ModelError(
            f"not enough disk space: the installation needs "
            f"{needed / 1e9:.2f} GB and {available / 1e9:.2f} GB is available "
            f"in {blobs.parent.parent}",
            kind="disk",
            details={"needed": needed, "available": available},
        )


def _available_bytes(path):
    """The bytes the volume of path takes, with the purgeable space, which statvfs
    leaves out; that count reads 0 off volumes Finder does not show."""
    import ctypes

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
    """read(cf, value) of Core Foundation's value of key for the volume of path; None
    where it gives none."""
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
    """Remove the partial files killed downloads left in every repository of the Hub
    cache: no later download reuses them."""
    from huggingface_hub import constants

    for blobs in sorted(Path(constants.HF_HUB_CACHE).glob("models--*/blobs")):
        with models.freeing():
            _remove_partial_files(blobs)


def _remove_partial_files(blobs):
    """Remove the partial files in the blobs folder that no live download writes: each
    under huggingface_hub's own lock on its blob, taken without waiting."""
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


def _leave_xet(why=None):
    """Have the rest of the process download over HTTPS, telling why where given, and end
    hf_xet's session: one that got no token fails each later file."""
    global left_xet
    from huggingface_hub import constants
    from huggingface_hub.utils._xet import abort_xet_session

    left_xet = constants.HF_HUB_DISABLE_XET = True
    abort_xet_session()
    if why:
        print(f"Xet download {why}; downloading over HTTPS.", flush=True)


class _XetWatch:
    """Ends a Xet transfer that crawls while little of its file came, as HTTPS starts it
    again. A slot that brings nothing is a line that is down: hf_xet waits and retries."""

    def __init__(self, counted):
        self.counted = counted
        self.ended = False
        self.begun = self.first = self.came = self.slots = 0
        self.since = 0.0

    def __call__(self):
        network = self.counted.network
        if network is None or self.ended:
            return
        now, came = time.monotonic(), self.counted.received
        if network.total != self.begun:  # the next file began
            self.begun, self.first, self.slots = network.total, came, 0
        elif now - self.since < XET_SLOT:
            return
        elif 0 < came - self.came < XET_CRAWL * (now - self.since):
            self.slots += 1
        else:
            self.slots = 0
        self.since, self.came = now, came
        if self.slots >= XET_SLOTS and came - self.first < XET_KEPT:
            self.ended = True
            _leave_xet()


def _fetch(repo, names, counted):
    """snapshot_download of repo's names: under Xet one file at a time, as four can make
    the Hub answer 429; over HTTPS once Xet failed, but for files over 50 GB."""
    from huggingface_hub import constants, snapshot_download

    def only_xet():
        return any(
            size > constants.MAX_HTTP_DOWNLOAD_SIZE for size, _ in repo.missing(names)
        )

    if left_xet:
        constants.HF_HUB_DISABLE_XET = not only_xet()

    def download(workers, watch=None):
        return _interruptible(
            snapshot_download,
            repo.name,
            revision=repo.revision,
            cache_dir=repo.cache,
            allow_patterns=names,
            max_workers=workers,
            tqdm_class=counted,
            poll=watch,
        )

    if constants.HF_HUB_DISABLE_XET or not importlib.util.find_spec("hf_xet"):
        if only_xet():
            raise models.ModelError(
                f"cannot download {repo.name} without Xet, which alone brings files over "
                "50 GB: unset HF_HUB_DISABLE_XET"
            )
        return download(4)
    watch = _XetWatch(counted) if counted and not only_xet() else None
    try:
        return download(1, watch)
    except (RuntimeError, ConnectionError) as error:
        # hf_xet raises the latter where it gets no token, the former at a full disk too.
        _remove_partial_files(repo.blobs)
        _require_room(repo.blobs, sum(size for size, _ in repo.missing(names)))
        if only_xet():
            raise models.ModelError(
                f"Xet download from {repo.name} failed ({reason(error)}), and HTTPS "
                "brings no file over 50 GB: try again"
            ) from error
        why = "is very slow" if watch and watch.ended else f"failed ({reason(error)})"
    _leave_xet(f"from {repo.name} {why}")
    if counted is not None:
        counted.received = 0
    return download(4)


def read_range(repo_id, revision, name, start, length):
    """length bytes of a file at revision from start, by one range request, retried
    where the connection drops."""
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
        data, dropped = bytearray(), None
        try:
            with http_stream_backoff(
                "GET", url, headers=headers, timeout=constants.HF_HUB_DOWNLOAD_TIMEOUT
            ) as response:
                hf_raise_for_status(response)
                if response.status_code != 206:
                    raise models.ModelError(f"the Hub did not serve a range of {name}")
                # Raised in here, a drop would have the backoff ask again, for nobody.
                try:
                    for chunk in response.iter_bytes():
                        data += chunk
                        if len(data) > length:
                            break
                except httpx.HTTPError as error:
                    dropped = error
            if dropped:
                raise dropped
        except (httpx.NetworkError, httpx.RemoteProtocolError, httpx.TimeoutException):
            if attempt == 2:
                raise
            continue
        if len(data) != length:
            raise models.ModelError(f"the Hub served a range of {name} of another size")
        return bytes(data)


def _interruptible(call, *args, poll=None, **kwargs):
    """call(*args, **kwargs) on a thread of its own, so that Ctrl+C raises here at once:
    snapshot_download would first let each pool thread finish its file. poll, where given,
    is called while it runs."""
    outcome = {}

    def run():
        try:
            outcome["result"] = call(*args, **kwargs)
        except KeyboardInterrupt as error:
            # hf_xet's own, of a session ended between two steps: Ctrl+C raises below.
            outcome["error"] = RuntimeError(str(error))
        except BaseException as error:
            outcome["error"] = error

    thread = threading.Thread(target=run)
    thread.start()
    while thread.is_alive():
        thread.join(INTERRUPT_INTERVAL)
        if poll and thread.is_alive():
            poll()
    if "error" in outcome:
        raise outcome["error"]
    return outcome["result"]


@contextmanager
def _download_progress(repo_id, blobs, files, fetch):
    """Report the download in the block, and yield the tqdm class it counts with. Under
    Xet the folder can stay at 0 for minutes: the network's bytes count too."""
    if not fetch:
        yield None
        return
    total = sum(size for size, _ in files)
    had = total - sum(size for size, _ in fetch)
    report = _report_progress if json_progress else _ConsoleProgress()
    counted = _network_counter()
    stop = threading.Event()

    def measure():
        done, unsent = had, 0
        while not stop.wait(PROGRESS_INTERVAL):
            held = _blob_bytes(blobs)
            written = sum(min(size, held.get(blob, 0)) for size, blob in fetch)
            whole = sum(size for size, blob in fetch if held.get(blob, 0) >= size)
            # Of whole files: Xet compresses them, and _fetch counts anew.
            unsent = max(unsent, whole - counted.received)
            now = had + min(max(written, counted.received + unsent), total - had)
            # A partial file renamed to its blob between the listing and its
            # size goes uncounted once, so only growth is reported.
            if now > done:
                done = now
                report(repo_id, done, total)

    report(repo_id, had, total)
    thread = threading.Thread(target=measure)
    thread.start()
    succeeded = False
    try:
        yield counted
        succeeded = True
    finally:
        stop.set()
        thread.join()
        if not succeeded and isinstance(report, _ConsoleProgress):
            report.close()
    report(repo_id, total, total)


class _ConsoleProgress:
    """A download's bytes on stdout: on a terminal one line rewritten, in a log one at
    each tenth and every LOG_PROGRESS_SECONDS."""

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
        """End the terminal's line a download that failed left open."""
        if self.open:
            self.open = False
            sys.stdout.write("\n")
            sys.stdout.flush()


# The progress bar snapshot_download counts the bytes from the network on, as
# huggingface_hub names it.
NETWORK_BAR = "huggingface_hub.snapshot_download.transfer"


def _network_counter():
    """A tqdm class for snapshot_download that counts in `received` the bytes
    its bar `network` is told have arrived, and draws none of its bars."""
    from huggingface_hub.utils import tqdm

    lock = threading.Lock()

    class Counted(tqdm):
        received = 0
        network = None  # its total is the bytes of the files begun

        def __init__(self, *args, **kwargs):
            network = kwargs.get("name") == NETWORK_BAR
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
            if network:
                Counted.network = self

        def update(self, n=1):
            if self is Counted.network and n:
                with lock:
                    Counted.received += n
            return super().update(n)

    return Counted


def _blob_bytes(blobs):
    """Each blob in the blobs folder -> the most bytes a file of it holds, whole or
    partial."""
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
    event = {"event": "download", "repo": repo_id, "done": done, "total": total}
    sys.stdout.write(json.dumps(event) + "\n")
    sys.stdout.flush()

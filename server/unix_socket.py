"""A server's UNIX socket; a lock on PATH.lock tells a live one from a leftover.
Standard library only: the launcher claims the path before .venv exists."""

import contextlib
import errno
import fcntl
import os
import socket
from pathlib import Path

PREFIX = "unix:"


def path(host):
    """The socket path of a --host of unix:PATH, else None."""
    if host.startswith(PREFIX):
        return host[len(PREFIX) :]
    return None


class Claim:
    """`path` held for one listener by its lock. The lock file stays when the
    claim closes: a server that opened it before could still lock it."""

    def __init__(self, path):
        self.path = path
        self._bound = False
        # A link in a directory others write to could name any file.
        self._lock = open(
            f"{path}.lock",
            "a",
            opener=lambda lock, flags: os.open(lock, flags | os.O_NOFOLLOW, 0o666),
        )
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._lock.close()
            raise OSError(errno.EADDRINUSE, os.strerror(errno.EADDRINUSE)) from None

    def bind(self, listener):
        """Bind `listener` at the path, in place of a leftover socket. A symbolic link,
        which bind would follow, is refused before and after it."""
        self._refuse_link()
        if Path(self.path).is_socket():
            # EPERM: in a sandbox that lets no server connect to it.
            with socket.socket(socket.AF_UNIX) as probe:
                if probe.connect_ex(self.path) in (errno.ECONNREFUSED, errno.EPERM):
                    os.unlink(self.path)
        listener.bind(self.path)
        self._refuse_link()
        self._bound = True

    def _refuse_link(self):
        if os.path.islink(self.path):
            raise OSError(
                errno.ELOOP, "the socket's path is a symbolic link", self.path
            )

    def close(self):
        """Remove the socket this claim bound, then give the path up."""
        if self._bound:
            self._bound = False
            with contextlib.suppress(FileNotFoundError):
                os.unlink(self.path)
        self._lock.close()

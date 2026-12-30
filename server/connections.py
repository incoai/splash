"""HTTP ingress bounds: connections, their threads, requests and body bytes."""

import queue
import re
import select
import socket
import threading
import time
import weakref

from . import json_codec
from .errors import APIError

# With no request path read, no API dialect is known: a generic server error.
_CONNECTION_OVERLOADED_PAYLOAD = (
    b'{"error":{"type":"server_error","code":"frontend_overloaded",'
    b'"message":"HTTP connection capacity is exhausted"}}'
)
CONNECTION_OVERLOADED_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json\r\nConnection: close\r\nRetry-After: 1\r\n"
    b"Content-Length: %d\r\n\r\n%s"
    % (len(_CONNECTION_OVERLOADED_PAYLOAD), _CONNECTION_OVERLOADED_PAYLOAD)
)
# A UNIX socket's client can block with 6 KiB unread: a thread reads a longer head.
HEAD_WAIT_BYTES = 4 * 1024
# BaseHTTPRequestHandler reads header lines only after a version below 2.0.
_HEADER_VERSION = re.compile(r"HTTP/([0-9]{1,10})\.([0-9]{1,10})")


class HttpAdmission:
    """Nonwaiting capacity gate, in request counts or input bytes."""

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("HTTP admission capacity must be a positive integer")
        self.capacity = capacity
        self.active = 0
        # Input finalizers can run during a stats snapshot on this thread.
        self.lock = threading.RLock()

    def acquire(self, amount=1):
        with self.lock:
            if self.active + amount > self.capacity:
                return False
            self.active += amount
            return True

    def release(self, amount=1):
        with self.lock:
            if amount > self.active:
                raise RuntimeError("HTTP admission slot released without acquisition")
            self.active -= amount

    def stats(self):
        with self.lock:
            return {"active": self.active, "capacity": self.capacity}


def _ready(connection):
    """What a peek makes of a connection: SERVING with a whole request head or a closed
    client, READING where a thread must read on, None while it waits."""
    try:
        sent = connection.recv(HEAD_WAIT_BYTES, socket.MSG_PEEK | socket.MSG_DONTWAIT)
    except BlockingIOError:
        return None
    except OSError:
        # Reset, or closed once it gave its slot away.
        return ConnectionSlots.SERVING
    if not sent or b"\n\n" in sent or b"\n\r\n" in sent:
        return ConnectionSlots.SERVING
    if len(sent) == HEAD_WAIT_BYTES:
        return ConnectionSlots.READING
    line, newline, _ = sent.partition(b"\n")
    if not newline:
        return None
    words = str(line, "iso-8859-1").split()
    version = _HEADER_VERSION.fullmatch(words[-1]) if len(words) == 3 else None
    if version is None or (int(version[1]), int(version[2])) >= (2, 0):
        return ConnectionSlots.READING
    return None


def _drain(connection):
    """Drop what the client has sent; False once it has closed."""
    while True:
        try:
            if not connection.recv(65536, socket.MSG_DONTWAIT):
                return False
        except BlockingIOError:
            return True
        except OSError:
            return False


def _close_at_once(connection):
    """Drains first: closing with input unread would reset the connection."""
    _drain(connection)
    connection.close()


def _watch(events, descriptor, change):
    try:
        events.control([select.kevent(descriptor, select.KQ_FILTER_READ, change)], 0)
    except OSError:
        # Closed once it gave its slot away.
        pass


class Workers:
    """All start with the server: starting threads in a burst stalls the accepts."""

    def __init__(self, capacity, serve):
        self.serve = serve
        self.queue = queue.SimpleQueue()
        self.threads = [
            threading.Thread(target=self._run, name="connection worker", daemon=True)
            for _ in range(capacity)
        ]
        for thread in self.threads:
            thread.start()

    def put(self, connection, address):
        self.queue.put((connection, address))

    def stop(self):
        """End each worker once the connections handed over are served."""
        for _ in self.threads:
            self.queue.put(None)

    def _run(self):
        while (item := self.queue.get()) is not None:
            self.serve(*item)


class WaitingConnections:
    """One thread holds connections awaiting a request head and answered ones, which
    linger: closing with input unread resets them and can destroy the answer."""

    EVENTS = 64

    def __init__(self, slots, dispatch, capacity, linger):
        self.slots = slots
        self.dispatch = dispatch
        self.capacity = capacity
        self.linger = linger
        self.lock = threading.Lock()
        # (connection, address, deadline) given a slot, (connection, deadline) answered.
        self.given = []
        self.answered = []
        self.stopped = False
        # A byte on the second end wakes the thread.
        self.wakeup = socket.socketpair()
        for end in self.wakeup:
            end.setblocking(False)
        self.thread = threading.Thread(
            target=self._run, name="waiting connections", daemon=True
        )
        self.thread.start()

    def wait(self, connection, address, deadline):
        """`deadline` is when the request's head is due."""
        with self.lock:
            stopped = self.stopped
            if not stopped:
                wake = self._queue(self.given, (connection, address, deadline))
        if stopped:
            self.slots.release(connection)
            _close_at_once(connection)
        elif wake:
            self._wake()

    def close(self, connection):
        """Half-close `connection`, answered, and let it linger."""
        try:
            # With a timeout, a socket waits before each read, MSG_DONTWAIT or not.
            connection.settimeout(None)
            connection.shutdown(socket.SHUT_WR)
        except OSError:
            pass
        deadline = time.monotonic() + self.linger
        with self.lock:
            linger = not self.stopped and len(self.answered) < self.capacity
            if linger:
                wake = self._queue(self.answered, (connection, deadline))
        if not linger:
            _close_at_once(connection)
        elif wake:
            self._wake()

    def stop(self):
        """Close every connection held, freeing the slots of those that wait."""
        with self.lock:
            self.stopped = True
        self._wake()
        self.thread.join()
        for end in self.wakeup:
            end.close()

    def _queue(self, items, item):
        # Under the lock. Only the first item since the thread last took them wakes it.
        wake = not (self.given or self.answered)
        items.append(item)
        return wake

    def _wake(self):
        try:
            self.wakeup[1].send(b"\0")
        except OSError:
            # The wakeup buffer is full, or the thread has stopped.
            pass

    def _run(self):
        events = select.kqueue()
        _watch(events, self.wakeup[0].fileno(), select.KQ_EV_ADD)
        # By descriptor. One that gave its slot away may be closed by another thread and
        # its descriptor reused: `slots` drops it, at the latest by its deadline.
        waiting, lingering = {}, {}
        watch = select.KQ_EV_ADD | select.KQ_EV_CLEAR
        while True:
            with self.lock:
                given, self.given = self.given, []
                answered, self.answered = self.answered, []
                stopped = self.stopped
            if stopped:
                for connection, *_ in (*waiting.values(), *given):
                    if self.slots.release(connection):
                        _close_at_once(connection)
                for connection, _ in (*lingering.values(), *answered):
                    _close_at_once(connection)
                events.close()
                return
            for connection, address, deadline in given:
                descriptor = connection.fileno()
                if state := _ready(connection):
                    self._serve(events, connection, address, state)
                else:
                    waiting[descriptor] = [connection, address, deadline]
                    _watch(events, descriptor, watch)
            for connection, deadline in answered:
                descriptor = connection.fileno()
                # It gave its slot away from there, or one closed before did.
                waiting.pop(descriptor, None)
                _watch(events, descriptor, watch)
                if not _drain(connection):
                    _close_at_once(connection)
                    continue
                if len(lingering) == self.capacity:
                    # Lingering in the order answered, the longest first.
                    _close_at_once(lingering.pop(next(iter(lingering)))[0])
                lingering[descriptor] = [connection, deadline]
            deadlines = [
                entry[-1] for entry in (*waiting.values(), *lingering.values())
            ]
            timeout = None
            if deadlines:
                timeout = max(0.0, min(deadlines) - time.monotonic())
            for event in events.control(None, self.EVENTS, timeout):
                descriptor = event.ident
                if descriptor == self.wakeup[0].fileno():
                    try:
                        self.wakeup[0].recv(4096)
                    except BlockingIOError:
                        pass
                elif descriptor in waiting:
                    connection, address, _ = waiting[descriptor]
                    state = _ready(connection)
                    if event.flags & select.KQ_EV_EOF:
                        state = ConnectionSlots.SERVING
                    if state:
                        del waiting[descriptor]
                        self._serve(events, connection, address, state, descriptor)
                elif descriptor in lingering:
                    connection, _ = lingering[descriptor]
                    if not _drain(connection):
                        del lingering[descriptor]
                        _close_at_once(connection)
            now = time.monotonic()
            for descriptor, (connection, _, deadline) in list(waiting.items()):
                if deadline <= now:
                    del waiting[descriptor]
                    if self.slots.release(connection):
                        _close_at_once(connection)
            for descriptor, (connection, deadline) in list(lingering.items()):
                if deadline <= now:
                    del lingering[descriptor]
                    _close_at_once(connection)

    def _serve(self, events, connection, address, state, watched=None):
        """Dispatch a ready connection unless it has given its slot away."""
        if not self.slots.arrived(connection, state):
            return
        if watched is not None:
            _watch(events, watched, select.KQ_EV_DELETE)
        self.dispatch(connection, address)


class ConnectionSlots:
    """At most `capacity` connections, each served once its request's head arrives; the
    longest whose head is not whole or that drains a refused upload gives way to a new one."""

    WAITING = "waiting for its request"
    # A thread reads the rest of its request's head.
    READING = "reading its request"
    SERVING = "serving"
    DRAINING = "draining"

    def __init__(self, capacity, serve, answered_capacity, linger):
        self.capacity = capacity
        # Connection to state; those waiting on their client in the order they began.
        self.holders = {}
        self.lock = threading.Lock()
        self.idle = threading.Event()
        self.idle.set()
        self.workers = Workers(capacity, serve)
        self.waiting = WaitingConnections(
            self, self.workers.put, answered_capacity, linger
        )

    def admit(self, connection, address, deadline):
        """False when every slot has a request whose head has arrived."""
        with self.lock:
            if len(self.holders) >= self.capacity:
                # One whose head has arrived, not yet looked at, keeps its slot.
                giving_way = next(
                    (
                        held
                        for held, state in self.holders.items()
                        if state in (self.READING, self.DRAINING)
                        or (state == self.WAITING and _ready(held) != self.SERVING)
                    ),
                    None,
                )
                if giving_way is None:
                    return False
                state = self.holders.pop(giving_way)
                if state == self.WAITING:
                    self.refuse(giving_way)
                else:
                    # Release takes the lock before a close: still its descriptor.
                    try:
                        if state == self.READING:
                            giving_way.send(
                                CONNECTION_OVERLOADED_RESPONSE, socket.MSG_DONTWAIT
                            )
                        giving_way.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
            self.holders[connection] = self.WAITING
            self.idle.clear()
        self.waiting.wait(connection, address, deadline)
        return True

    def refuse(self, connection):
        """Never waits: as the first response, the answer fits in the send buffer."""
        try:
            connection.send(CONNECTION_OVERLOADED_RESPONSE, socket.MSG_DONTWAIT)
        except OSError:
            pass
        self.waiting.close(connection)

    def arrived(self, connection, state=SERVING):
        """Keep the slot, until release once SERVING; False once it has been given away."""
        with self.lock:
            if connection not in self.holders:
                return False
            self.holders[connection] = state
            return True

    def draining(self, connection):
        """It drains a refused upload, so it waits on its client again, last in line."""
        with self.lock:
            if self.holders.pop(connection, None) is not None:
                self.holders[connection] = self.DRAINING

    def release(self, connection):
        """Free the slot, before the connection is closed; False once it was given away."""
        with self.lock:
            held = self.holders.pop(connection, None) is not None
            if not self.holders:
                self.idle.set()
            return held

    def close(self, connection):
        self.release(connection)
        self.waiting.close(connection)

    def stop(self):
        """Workers end once the connections handed to them are served."""
        self.waiting.stop()
        self.workers.stop()

    def stats(self):
        with self.lock:
            return {"active": len(self.holders), "capacity": self.capacity}


class RequestBodyReservation:
    """Account input bytes until preparation and any retained input are released."""

    def __init__(self, admission, size):
        self.admission = admission
        self.size = 0
        self.grow(size)

    def release(self):
        self.admission.release(self.size)
        self.size = 0

    def grow(self, size):
        if not self.admission.acquire(size):
            raise APIError(
                503,
                "request body capacity is exhausted; retry shortly",
                "frontend_overloaded",
            )
        self.size += size

    def _release_retained(self, provider_ref, shared):
        # A decode can outlive a cancelled job: a live provider takes the charge.
        if (owner := provider_ref()) is not None:
            self.size -= shared
            weakref.finalize(owner, self.admission.release, shared)
        self.release()

    def share_images(self, size, providers):
        """A batch of jobs can share the same image strings. A pixel read
        can outlive the HTTP request that cancelled it, so transfer their
        one charge to the providers until the last read is over."""
        if not providers:
            return
        remaining = len(providers)
        admission = self.admission

        def finished():
            nonlocal remaining
            with admission.lock:
                remaining -= 1
                if not remaining:
                    admission.release(size)

        if size > self.size:
            raise RuntimeError("image sources were not reserved")
        self.size -= size
        for provider in providers:
            weakref.finalize(provider, finished)

    def retain_for(self, job):
        # Only the original image URLs are shared with the provider.
        policy = job.tool_policy
        retained = (
            job.retained_input,
            job.response_format,
            policy.schemas if policy else None,
            policy.responses_tools if policy else None,
            job.stop_sequences,
        )
        retained = [value for value in retained if value]
        size = json_codec.encoded_size(retained) if retained else 0
        provider = job.pixel_provider
        # Both are zero without a provider.
        shared = job.retained_image_bytes
        sources = job.image_source_bytes - shared
        if size + sources > self.size:
            self.grow(size + sources - self.size)
        else:
            self.admission.release(self.size - size - sources)
        self.size = size
        if sources:
            weakref.finalize(provider, self.admission.release, sources)
        if shared:
            weakref.finalize(job, self._release_retained, weakref.ref(provider), shared)
        elif size:
            weakref.finalize(job, self.release)

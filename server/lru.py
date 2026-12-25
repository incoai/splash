"""A least recently used cache within a byte budget."""

from collections import OrderedDict


class LRUCache:
    """Holds no lock of its own: its owner holds one around every use."""

    def __init__(self, budget_bytes, capacity=None):
        self.budget_bytes = budget_bytes
        self.capacity = capacity
        self.bytes = 0
        self.evictions = 0
        self._entries = OrderedDict()

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        """The keys, the least recently used first."""
        return iter(self._entries)

    def items(self):
        """In LRU order, without touching their recency."""
        return ((key, value) for key, (value, _) in self._entries.items())

    def get(self, key):
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry[0]

    def put(self, key, value, size):
        """False, keeping nothing, when `value` alone outgrows the budget."""
        if size > self.budget_bytes:
            return False
        self.pop(key)
        self._entries[key] = value, size
        self.bytes += size
        while self.bytes > self.budget_bytes or (
            self.capacity is not None and len(self._entries) > self.capacity
        ):
            _, (_, evicted) = self._entries.popitem(last=False)
            self.bytes -= evicted
            self.evictions += 1
        return True

    def pop(self, key):
        entry = self._entries.pop(key, None)
        if entry is None:
            return None
        self.bytes -= entry[1]
        return entry[0]


def memoized(cache, lock, key, compute):
    """compute() returns (value, size), outside `lock`, so misses may repeat it."""
    with lock:
        value = cache.get(key)
    if value is not None:
        return value
    value, size = compute()
    with lock:
        kept = cache.get(key)
        if kept is not None:
            return kept
        cache.put(key, value, size)
    return value

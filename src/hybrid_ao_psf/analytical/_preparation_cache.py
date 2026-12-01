"""Retain reusable physical calculations selected before prediction."""

from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Iterable

_RECENT_KEYS = 128


class _PreparationCache[T]:
    """Admit repeated keys during preparation and serve read-only lookups."""

    def __init__(self, capacity: int):
        self._capacity = capacity
        self._entries: OrderedDict[float, tuple[T, int]] = OrderedDict()
        self._recent: OrderedDict[float, None] = OrderedDict()

    def get(self, key: float) -> T | None:
        entry = self._entries.get(key)
        return entry[0] if entry is not None else None

    def prepare(
        self,
        keys: Iterable[float],
        build: Callable[[float], T],
        *,
        size: Callable[[float], int] | None = None,
    ) -> None:
        """Retain repeated keys within capacity, measured in entries or array bytes."""
        requested = Counter(keys)
        evictable = deque(key for key in self._entries if key not in requested)
        used = sum(cost for _, cost in self._entries.values())
        protected = 0
        for key in requested:
            if key in self._entries:
                protected += self._entries[key][1]
                self._entries.move_to_end(key)

        for key, count in requested.most_common():
            if key in self._entries or (count == 1 and key not in self._recent):
                continue
            cost = 1 if size is None else size(key)
            if protected + cost > self._capacity:
                continue
            while used + cost > self._capacity:
                used -= self._entries.pop(evictable.popleft())[1]

            self._entries[key] = (build(key), cost)
            protected += cost
            used += cost

        for key in requested:
            self._recent[key] = None
            self._recent.move_to_end(key)
            if len(self._recent) > _RECENT_KEYS:
                self._recent.popitem(last=False)

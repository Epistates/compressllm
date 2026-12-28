"""Offline warning index. A source can dismiss a false alarm, never supply a target."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b

from .alias_memory import tokens, windows


WIDTH = {"small": 3, "wide": 6, "packed": 6}


@lru_cache(maxsize=768)
def masks(n, mode):
    width = WIDTH[mode]
    if n < 3:
        return ((1 << (8 * width)) - 1,)
    if mode != "packed":
        return tuple(255 << (8 * i) for i in range(min(width, n)))
    # Spread the same 48 bits over up to eight interleaved parts.
    count = min(8, n)
    edges = [1 << (48 * i // count) for i in range(count + 1)]
    return tuple(b - a for a, b in zip(edges, edges[1:]))


def signature(words, mode):
    parts = masks(len(words), mode)
    result = 0
    for i, mask in enumerate(parts):
        data = " ".join(words[i::len(parts)]).encode()
        size = (mask.bit_count() + 7) // 8
        value = int.from_bytes(blake2b(data, digest_size=size).digest(), "little")
        low_bit = mask & -mask
        result |= (value * low_bit) & mask
    return result


def encode(alias, mode):
    words = tokens(alias)
    if not 1 <= len(words) <= 255:
        return bytes(WIDTH[mode] + 1)  # Missing signature, retain the source slot.
    return bytes([len(words)]) + signature(words, mode).to_bytes(WIDTH[mode], "little")


def possible(words, alias):
    phrase = tokens(alias)
    if not phrase:
        return True
    return any(sum(a != b for a, b in zip(phrase, span)) <= int(len(phrase) >= 3)
               for span in windows(words, len(phrase)))


@dataclass(frozen=True)
class Index:
    """Host binds the ordered slots to an immutable branch revision."""
    revision: tuple
    mode: str
    data: bytes

    @classmethod
    def build(cls, revision, aliases, mode):
        return cls(revision, mode, b"".join(encode(a, mode) for a in aliases))

    def plan(self, revision, count, question):
        """None means defer. Otherwise every listed slot must be ruled out."""
        stride = WIDTH[self.mode] + 1
        if self.revision != revision or len(self.data) != count * stride:
            return None
        words = tokens(question)
        fingerprints = {}
        pending = set()
        for slot in range(count):
            start = slot * stride
            n = self.data[start]
            if not n:
                pending.add(slot)
                continue
            if n not in fingerprints:
                fingerprints[n] = {signature(span, self.mode) for span in windows(words, n)}
            key = int.from_bytes(self.data[start + 1:start + stride], "little")
            if key in fingerprints[n]:
                return None
            if n < 3:
                continue
            parts = masks(n, self.mode)
            for other in fingerprints[n]:
                delta = key ^ other
                for i, mask in enumerate(parts):
                    if delta & ~mask == 0:  # Only this part differs.
                        if i + len(parts) >= n:
                            return None  # The entire part contains just one word.
                        pending.add(slot)
                        break
        return tuple(sorted(pending))


def clear(question, plan, budget, fetch):
    """Fail closed on incomplete, ineligible or over-budget source sets."""
    if plan is None or len(plan) > budget:
        return False
    words = tokens(question)
    for slot in plan:
        alias = fetch(slot)
        if alias is None or possible(words, alias):
            return False
    return True


def parity(rows):
    result = 0
    for offset in range(0, len(rows), 7):
        result ^= int.from_bytes(rows[offset:offset + 7], "little")
    return result.to_bytes(7, "little")


@dataclass(frozen=True)
class Checkpoint:
    """Trusted pre-compaction receipt. Only for accidental loss at an unchanged revision."""
    revision: tuple
    data: bytes

    @classmethod
    def capture(cls, index):
        if index.mode != "packed" or len(index.data) % 7:
            raise ValueError("expected complete packed records")
        count = len(index.data) // 7
        return cls(index.revision, count.to_bytes(4, "little") + parity(index.data))

    def can_clear(self, index, question):
        # Never issue a read from reconstructed order. One missing record
        # can be tested anonymously because warning membership ignores order.
        if index.mode != "packed" or index.revision != self.revision or len(self.data) != 11:
            return False
        expected = int.from_bytes(self.data[:4], "little")
        data = index.data
        if len(data) != 7 * (expected - 1):
            return False
        lost = parity(data + self.data[4:])
        complete = Index(self.revision, "packed", data + lost)
        return complete.plan(self.revision, expected, question) == ()

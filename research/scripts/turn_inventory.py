"""Query original user words independently of any alias extractor."""
from collections import Counter
from hashlib import blake2b
from math import log

from .alias_memory import tokens


def fingerprint(words, width):
    if not width:
        return tuple(words)
    encoded = (blake2b(w.encode(), digest_size=width).digest() for w in words)
    return b"".join(encoded) if width == 1 else tuple(encoded)


def ranges(n, span, radius, point):
    if span is None:
        if point is not None and not 0 <= point < n:
            raise ValueError("invalid reference point")
        for a in range(n if point is None else point + 1):
            for b in range(a + 1 if point is None else point + 1, n + 1):
                yield a, b
    else:
        start, end = span
        if not 0 <= start < end <= n or radius < 0 or point is not None:
            raise ValueError("invalid reference span")
        for a in range(max(0, start - radius), min(n, start + radius + 1)):
            for b in range(max(a + 1, end - radius), min(n, end + radius) + 1):
                yield a, b


class Inventory:
    """Experimental word fingerprints per eligible occurrence. No alias labels."""
    def __init__(self, rows, width):
        self.width = width
        self.rows = rows
        counts = Counter(w for row in rows.values() for w in set(row))
        self.weights = {w: log((1 + len(rows)) / freq) for w, freq in counts.items()}

    @staticmethod
    def capture(turns, width):
        """Length-prefixed rows in host occurrence order. Retain no strings."""
        if width not in (1, 2):
            raise ValueError("expected one or two bytes per word")
        data = bytearray()
        for text in turns:
            words = tokens(text)
            data.extend(len(words).to_bytes(2, "little"))
            data.extend(fingerprint(words, 1) if width == 1 else b"".join(fingerprint(words, 2)))
        return bytes(data)

    @classmethod
    def restore(cls, data, width, slots, eligible):
        if width not in (1, 2) or not eligible <= set(slots):
            raise ValueError("invalid inventory scope")
        rows = {}
        offset = 0
        for slot in slots:
            if offset + 2 > len(data):
                raise ValueError("missing occurrence")
            n = int.from_bytes(data[offset:offset+2], "little")
            offset += 2
            end = offset + n * width
            if end > len(data):
                raise ValueError("truncated occurrence")
            if slot in eligible:
                rows[slot] = (data[offset:end] if width == 1 else
                              tuple(data[i:i+width] for i in range(offset, end, width)))
            offset = end
        if offset != len(data):
            raise ValueError("unclaimed inventory bytes")
        return cls(rows, width)

    def size(self):
        return sum(2 + self.width * len(row) for row in self.rows.values())

    def search(self, question, span=None, radius=0, *, point=None, weighted=False):
        """Prefer more matched words, then fewer differences, then newer turns."""
        query = fingerprint(tokens(question), self.width)
        keys = {}
        for a, b in ranges(len(query), span, radius, point):
            phrase = query[a:b]
            # At least one endpoint survives a single substitution.
            keys.setdefault(phrase[0], set()).add((phrase, 0))
            if len(phrase) >= 3:
                keys.setdefault(phrase[-1], set()).add((phrase, len(phrase) - 1))
        scores = {}
        for slot, row in self.rows.items():
            for i, word in enumerate(row):
                for phrase, offset in keys.get(word, ()):
                    start = i - offset
                    end = start + len(phrase)
                    if start < 0 or end > len(row) or (offset and row[start] == phrase[0]):
                        continue
                    diff = sum(a != b for a, b in zip(row[start:end], phrase))
                    if diff <= int(len(phrase) >= 3):
                        strength = len(phrase) - diff
                        if weighted:
                            strength = sum(self.weights[a] for a, b in zip(row[start:end], phrase) if a == b)
                        score = (strength, -diff, slot)
                        scores[slot] = max(scores.get(slot, ()), score)
        return sorted(scores, key=scores.get, reverse=True)

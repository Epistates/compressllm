"""One-sided memory of previously used names. No address is stored or selected."""
import re
from hashlib import blake2b
from struct import unpack


def tokens(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def windows(words, n):
    for i in range(len(words) - n + 1):
        yield words[i:i + n]


def bindings(request):
    """Uncompressed control for the normalized token matching contract."""
    words = tokens(request.question)
    for read in request.history:
        if read.alias:
            phrase = tokens(read.alias)
            if not phrase or phrase in windows(words, len(phrase)):
                yield read.address.rule


class AliasMemory:
    """One byte for probe count, matching mode and lengths 1–6, then a Bloom filter."""

    @classmethod
    def empty(cls, size, probes, *, masked=False):
        if probes not in (4, 11):
            raise ValueError("expected four or eleven probes")
        if not 2 <= size <= 8193:
            raise ValueError("expected a header and 1 to 8192 filter bytes")
        header = (0x80 if probes == 11 else 0) | (0x40 if masked else 0)
        return cls(bytes([header]) + bytes(size - 1))

    def __init__(self, data):
        if not 2 <= len(data) <= 8193:
            raise ValueError("expected a length mask and 1 to 8192 filter bytes")
        self.data = bytearray(data)
        self.probes = 11 if data[0] & 0x80 else 4

    def keys(self, phrase):
        # Mask the same position in storage and lookup. '*' cannot be a
        # token, so position and length are part of the matching key.
        if self.data[0] & 0x40 and len(phrase) >= 3:
            for i in range(len(phrase)):
                yield phrase[:i] + ("*",) + phrase[i + 1:]
        else:
            yield phrase

    def bits(self, phrase):
        digest = blake2b(" ".join(phrase).encode(), digest_size=self.probes * 2).digest()
        for h in unpack(f"<{self.probes}H", digest):
            byte, bit = divmod(h % (8 * (len(self.data) - 1)), 8)
            yield 1 + byte, 1 << bit

    def add(self, alias):
        if not alias:
            return
        # Long aliases share their first six tokens. Punctuation alone
        # has no searchable key, so the conservative fallback is universal.
        phrase = tokens(alias)[:6]
        if not phrase:
            self.data[0] |= 0x3f
            self.data[1:] = b"\xff" * (len(self.data) - 1)
            return
        self.data[0] |= 1 << (len(phrase) - 1)
        for key in self.keys(phrase):
            for byte, mask in self.bits(key):
                self.data[byte] |= mask

    def matches(self, question):
        words = tokens(question)
        if not words:
            return bool(self.data[0] & 0x3f)
        for k in range(6):
            if self.data[0] & (1 << k):
                for phrase in windows(words, k + 1):
                    for key in self.keys(phrase):
                        if all(self.data[byte] & mask for byte, mask in self.bits(key)):
                            return True
        return False

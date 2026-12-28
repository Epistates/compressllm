"""Keep ordered events verbatim until the complete handoff exceeds the memory budget."""
from dataclasses import dataclass

from .futures import BUDGET, encode, parse_memory, writer


@dataclass(frozen=True)
class Buffer:
    memory: str
    events: tuple = ()

    def append(self, turn):
        return Buffer(self.memory, (*self.events, turn))

    def context(self):
        if not self.events:
            return self.memory
        if len(self.events) == 1:
            return dict(prior=self.memory, event=self.events[0])
        return dict(prior=self.memory, events=self.events)

    def size(self, tokens):
        return tokens(encode(self.context()) if self.events else self.memory)

    def fits(self, tokens):
        return self.size(tokens) <= BUDGET

    def flush(self, respond, tokens):
        """One atomic rewrite consumes every pending turn, including the overflow."""
        reply = respond(writer(self.memory, self.events))
        memory = parse_memory(reply, tokens)
        if memory is None:
            raise ValueError("invalid buffer rewrite")
        return Buffer(memory)

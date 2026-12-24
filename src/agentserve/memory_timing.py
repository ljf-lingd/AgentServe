"""Task-local observation. The existing terminal event owns persistence."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic


@dataclass
class MemoryTiming:
    applicable: bool = True
    phases: dict = field(default_factory=dict)
    storage: list = field(default_factory=list)
    input_guards: list = field(default_factory=list)
    pack: dict | None = None
    skipped: str | None = None

    def payload(self):
        if self.pack:
            status = "reused" if self.pack["reused"] else "prepared"
        elif self.storage:
            status = "observed_without_pack"
        elif not self.applicable or self.skipped:
            status = "not_applicable"
        else:
            status = "unknown"
        return {
            "version": 1,
            "status": status,
            "skip_reason": self.skipped or ("no_session" if not self.applicable else None),
            "phases": self.phases,
            "storage": self.storage,
            "input_guards": self.input_guards,
            "pack": self.pack,
        }


current = ContextVar[MemoryTiming | None]("task_memory_timing", default=None)


@contextmanager
def measure(phases, name):
    if phases is None:
        yield
        return
    sample = phases.setdefault(name, {"seconds": 0.0, "calls": 0, "incomplete": 0})
    sample["calls"] += 1
    started = monotonic()
    completed = False
    try:
        yield
        completed = True
    finally:
        sample["seconds"] += monotonic() - started
        sample["incomplete"] += not completed


def phase(name):
    timing = current.get()
    return measure(timing.phases if timing else None, name)


@contextmanager
def storage_operation(kind, purpose):
    timing = current.get()
    if timing is None:
        yield None
        return
    operation = {"kind": kind, "purpose": purpose, "phases": {}}
    timing.storage.append(operation)
    with measure(operation["phases"], "total"):
        yield operation


def pack_ready(pack, path, *, reused=False):
    timing = current.get()
    if timing is not None:
        timing.pack = {
            "path": path,
            "reused": reused,
            "selected_entries": len(pack.selected),
            "source_count": len(pack.source_ids),
            "cutoff_turn": pack.cutoff_turn,
            "counted_pack_tokens": pack.token_count if pack.text else None,
        }

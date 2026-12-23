"""Optional frontend timing boundaries, independent of resource adapters."""
import os
import time
from typing import Callable, Optional

_TRACE_FACTORY: Optional[Callable[[], object]] = None


def register_dispatch_trace_factory(factory: Optional[Callable[[], object]]) -> None:
    """Install an optional external tokenizer-dispatch trace hook."""
    global _TRACE_FACTORY
    if factory is not None and not callable(factory):
        raise TypeError("dispatch trace factory must be callable or None")
    _TRACE_FACTORY = factory


class TokenizerDispatchTrace:
    @classmethod
    def start(cls):
        if _TRACE_FACTORY is not None:
            return _TRACE_FACTORY()
        if (
            os.environ.get("SGLANG_TOKENIZER_DISPATCH_TRACE") == "1"
            or os.environ.get("OMNI_FLOW_SGLANG_TTFT_DIAGNOSTICS") == "1"
        ):
            return cls()
        return None

    def __init__(self):
        self.started = time.perf_counter()

    def normalized(self):
        self.normalized_at = time.perf_counter()

    def tokenize_started(self):
        self.tokenize_started_at = time.perf_counter()

    def tokenized(self):
        self.tokenized_at = time.perf_counter()

    def dispatched(self, rid, logger):
        sent = time.perf_counter()
        logger.info(
            "[ttft.tokenizer.dispatch] rid=%s normalize_ms=%.3f wait_ms=%.3f "
            "tokenize_ms=%.3f send_ms=%.3f begin_mono=%.9f sent_mono=%.9f",
            rid,
            (self.normalized_at - self.started) * 1000,
            (self.tokenize_started_at - self.normalized_at) * 1000,
            (self.tokenized_at - self.tokenize_started_at) * 1000,
            (sent - self.tokenized_at) * 1000,
            self.started, sent,
        )

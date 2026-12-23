"""Ownership guards for multiprocessing launch stages."""
import atexit
from functools import wraps


class ProcessCleanupOwner:
    """One ordered owner for implicitly owned startup process ledgers.

    A successful step retires its ledger; a failed step leaves that ledger and
    all dependent ledgers pending. Callers can retry ``close`` through the
    cleanup error's ``cleanup_owner``. A retained atexit callback makes one final
    attempt, never a retry loop or a process-global process registry.
    """

    def __init__(self, cls, steps, ledgers):
        self.pending = {name: ledgers[name] for name, _ in steps}
        self._cleanup = {name: getattr(cls, method) for name, method in steps}
        self._exit_callback = None

    def close(self):
        for name in tuple(self.pending):
            self._cleanup[name](self.pending[name])
            del self.pending[name]
        if self._exit_callback is not None:
            atexit.unregister(self._exit_callback)
            self._exit_callback = None

    def retain_for_exit(self):
        if self._exit_callback is None:
            self._exit_callback = self._retry_at_exit
            atexit.register(self._exit_callback)

    def _retry_at_exit(self):
        # Clear the registration first. Failure surfaces normally and does not
        # re-register another attempt while the interpreter is shutting down.
        self._exit_callback = None
        self.close()


def cleanup_processes_on_error(
    processes_arg, *, cleanup_method="_terminate_owned_processes", cleanup_after=()
):
    """Reap startup ledgers in declared dependency order after launch failure.

    ``cleanup_after`` contains (ledger argument, cleanup method) pairs that may
    be reaped only after the preceding steps physically complete. The ordered
    ledgers must all be supplied by one caller, or all be implicit. Supplied
    ledgers stay entirely caller-owned, including on startup failure, so that
    caller can drain its RPC/frontends before physical teardown.

    A failed implicit cleanup retains the same owner, preserves both errors and
    exposes retry explicitly; dependent process owners are never reaped early.
    """
    steps = ((processes_arg, cleanup_method), *cleanup_after)
    if len({name for name, _ in steps}) != len(steps):
        raise ValueError("ordered process ledger arguments must be unique")

    def decorate(launch):
        @wraps(launch)
        def guarded(cls, *args, **kwargs):
            supplied = [kwargs.get(name) is not None for name, _ in steps]
            if any(supplied) and not all(supplied):
                raise TypeError("ordered process ledgers must be supplied together")
            owner = None
            if not any(supplied):
                for name, _ in steps:
                    kwargs[name] = []
                owner = ProcessCleanupOwner(cls, steps, kwargs)
            try:
                return launch(cls, *args, **kwargs)
            except BaseException as startup_error:
                if owner is not None:
                    try:
                        owner.close()
                    except BaseException as cleanup_error:
                        owner.retain_for_exit()
                        error = BaseExceptionGroup(
                            "startup failed and owned process cleanup is unconfirmed",
                            [startup_error, cleanup_error],
                        )
                        error.cleanup_owner = owner
                        raise error from None
                raise

        return guarded

    return decorate

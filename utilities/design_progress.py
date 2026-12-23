"""Bounded, request-owned progress transport; no jobs or results are stored.

Only the numerical function runs on a worker thread. Its arguments must already
be detached from the web request. Rendering and response serialization remain
on the request thread. A disconnected reader cooperatively stops the worker at
the next progress callback; a numerical fit already in flight can finish first.
"""

from threading import Condition, Thread
from time import monotonic


PROGRESS_MIMETYPE = 'application/x-ndjson'


class CalculationCancelled(Exception):
    """A request observer stopped reading; not a numerical fitting failure."""


class CalculationProgress:
    """Coalesce snapshots in one slot, independently of calculation speed."""

    def __init__(self, calculate, *, interval=.25, heartbeat=10.):
        self.calculate = calculate
        self.interval = interval
        self.heartbeat = heartbeat
        self.condition = Condition()
        self.latest = None
        self.done = False
        self.cancelled = False
        self.result = self.error = None
        self.thread = None

    def report(self, event):
        with self.condition:
            if self.cancelled:
                raise CalculationCancelled()
            self.latest = dict(event)
            self.condition.notify_all()

    def _work(self):
        try:
            result = self.calculate(self.report)
            with self.condition:
                if not self.cancelled:
                    self.result = result
        except CalculationCancelled:
            pass
        except Exception as error:
            with self.condition:
                if not self.cancelled:
                    self.error = error
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def events(self):
        """Yield (kind, value) until a terminal result/error, then release state."""
        if self.thread is not None:
            raise RuntimeError('A progress stream can only be read once.')
        self.thread = Thread(target=self._work, name='combined-calculation', daemon=True)
        self.thread.start()
        last_sent = monotonic()
        try:
            yield 'progress', dict(stage='preparing', completed=0, total=None)
            while True:
                with self.condition:
                    while True:
                        elapsed = monotonic() - last_sent
                        if self.latest is not None and (self.done or elapsed >= self.interval):
                            kind, value = 'progress', self.latest
                            self.latest = None
                            break
                        if self.done:
                            kind, value = ('error', self.error) if self.error is not None else ('result', self.result)
                            break
                        if elapsed >= self.heartbeat:
                            kind, value = 'heartbeat', None
                            break
                        delay = self.interval - elapsed if self.latest is not None else self.heartbeat - elapsed
                        self.condition.wait(timeout=max(.001, delay))
                last_sent = monotonic()
                yield kind, value
                if kind in ('result', 'error'):
                    return
        finally:
            with self.condition:
                self.cancelled = True
                self.latest = self.result = self.error = None
                self.condition.notify_all()

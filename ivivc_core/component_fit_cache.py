"""Bounded reuse of deterministic Approach 2 fits within one calculation.

The context owns all retained observations/results and clears them on exit.
There is no process-wide fit store. Hits return independent ProfileFit objects;
failed fitting attempts are never retained across assessments.
"""

from collections import OrderedDict
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields, is_dataclass, replace
from numbers import Integral
import struct
import sys

import numpy as np

from .fitting import _resolved_config
from .registry import get_model_spec
from .types import ProfileFit


_ACTIVE = ContextVar('ivivc_component_fit_cache', default=None)


class _Uncacheable(Exception):
    pass


class _Identity:
    """Retain a callable so an id cannot be recycled while its entry exists."""
    __slots__ = ('value',)
    def __init__(self, value):
        self.value = value

    def __hash__(self):
        return id(self.value)

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value


def _freeze(value):
    """Exact values, dtype, row order and metadata; no rounding or hash digest."""
    if value is None or type(value) in (bool, int, str, bytes):
        return type(value), value
    if type(value) is float:
        return float, struct.pack('!d', value)
    if isinstance(value, np.generic):
        if value.dtype.hasobject or value.dtype.names is not None:
            raise _Uncacheable()
        return np.generic, value.dtype.str, value.tobytes()
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.names is not None:
            raise _Uncacheable()
        return np.ndarray, value.dtype.str, value.shape, value.tobytes(order='C')
    if isinstance(value, Mapping):
        return Mapping, tuple((_freeze(key), _freeze(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return type(value), tuple(_freeze(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return _Identity(type(value)), tuple((field.name, _freeze(getattr(value, field.name)))
                                            for field in fields(value))
    # Mutable RNGs, opaque configuration objects and unknown types bypass reuse.
    raise _Uncacheable()


def _size(value, seen=None):
    """Estimate retained key/result bytes without following callable globals."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, Mapping):
        size += sum(_size(key, seen) + _size(item, seen) for key, item in value.items())
    elif isinstance(value, (tuple, list)):
        size += sum(_size(item, seen) for item in value)
    elif is_dataclass(value) and not isinstance(value, type):
        size += sum(_size(getattr(value, field.name), seen) for field in fields(value))
    return size


def _copy_fit(fit):
    copied = deepcopy(fit)
    if copied.observation_uncertainty is not None:
        # ndarray deepcopy does not retain the uncertainty arrays' read-only
        # flags. Reconstruct the validated immutable uncertainty record.
        copied.observation_uncertainty = replace(copied.observation_uncertainty)
    return copied


def _key(fitter, environment, profile, options):
    config = _resolved_config(options.get('analysis_config'), options.get('config_defaults'))
    if config.get('grid_search_random_state') in (None, ''):
        raise _Uncacheable()
    if (config.get('cv_scheme') == 'shuffle_split'
            and config.get('cv_random_state') in (None, '')):
        raise _Uncacheable()
    spec = get_model_spec(options['model_name'])
    registry = (
        _Identity(spec.model_function), _Identity(spec.fit_function), _Identity(spec.initial_guess),
        spec.parameter_names, _freeze(spec.fit_kwargs), _freeze(spec.parameter_bounds),
        _Identity(spec.parameter_validator), spec.supports_tau,
        _freeze(getattr(spec.model_function, 'supports_tau', True)),
    )
    return (_Identity(fitter), environment, registry, _freeze(options), _freeze(config),
            _freeze(profile.time), _freeze(profile.value), _freeze(profile.observation_uncertainty))


class _ComponentFitCache:
    def __init__(self, *, max_entries=4096, max_bytes=32 * 1024**2):
        for value in (max_entries, max_bytes):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
                raise ValueError('Cache limits must be nonnegative integers.')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.entries = OrderedDict()
        self.bytes_used = 0
        self.hits = self.misses = self.bypasses = self.evictions = 0

    def fit(self, fitter, environment, profile, options):
        key = None
        if self.max_entries and self.max_bytes:
            try:
                key = _key(fitter, environment, profile, options)
            except (_Uncacheable, TypeError, ValueError, RecursionError):
                pass
        if key is None:
            self.bypasses += 1
        else:
            if key in self.entries:
                self.hits += 1
                fit, _ = self.entries[key]
                self.entries.move_to_end(key)
                return _copy_fit(fit)
            self.misses += 1
        fit = fitter(profile.time, profile.value, **options)
        if key is not None and type(fit) is ProfileFit and fit.model_name == options['model_name']:
            if _size((key, fit)) <= self.max_bytes:
                snapshot = _copy_fit(fit)
                size = _size((key, snapshot))
                if size <= self.max_bytes:
                    while self.entries and (len(self.entries) >= self.max_entries
                                            or self.bytes_used + size > self.max_bytes):
                        _, (_, removed_size) = self.entries.popitem(last=False)
                        self.bytes_used -= removed_size
                        self.evictions += 1
                    self.entries[key] = snapshot, size
                    self.bytes_used += size
        return fit

    def clear(self):
        self.entries.clear()
        self.bytes_used = 0


@contextmanager
def reuse_component_fits(*, enabled=True, max_entries=4096, max_bytes=32 * 1024**2):
    """Own a fresh, thread-local reuse scope, including for nested comparisons."""
    if not isinstance(enabled, (bool, np.bool_)):
        raise TypeError('enabled must be a boolean.')
    cache = _ComponentFitCache(max_entries=max_entries, max_bytes=max_bytes) if enabled else None
    token = _ACTIVE.set(cache)
    try:
        yield cache
    finally:
        _ACTIVE.reset(token)
        if cache is not None:
            cache.clear()


def fit_component(fitter, environment, profile, **options):
    cache = _ACTIVE.get()
    if cache is None:
        return fitter(profile.time, profile.value, **options)
    return cache.fit(fitter, environment, profile, options)

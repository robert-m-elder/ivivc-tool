"""Lossless, data-only captures for local initializer comparisons (no pickle)."""

import base64
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from ivivc_core import Approach2ModelPair, ResolvedObservationUncertainty, TimeCourse


SCHEMA = 'ivivc-initialization-cases-v1'


def identifier(prefix):
    return prefix + '-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid4().hex[:8]


def encode(value):
    if value is None or type(value) in (bool, int, float, str):
        if isinstance(value, float) and not np.isfinite(value):
            raise ValueError('Nonfinite scalar option cannot be captured.')
        return value
    if isinstance(value, np.generic):
        return {'kind': 'scalar', 'array': encode(np.asarray(value))}
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in 'biuf' or value.ndim > 2:
            raise ValueError('Only numeric arrays of up to two dimensions can be captured.')
        return {'kind': 'array', 'dtype': value.dtype.str, 'shape': list(value.shape),
                'data': base64.b64encode(value.tobytes(order='C')).decode('ascii')}
    if isinstance(value, TimeCourse):
        return {'kind': 'course', 'time': encode(value.time), 'value': encode(value.value),
                'label': value.label, 'uncertainty': encode(value.observation_uncertainty)}
    if isinstance(value, ResolvedObservationUncertainty):
        return {'kind': 'uncertainty', 'sigma': encode(value.sigma),
                'response_kind': value.response_kind, 'input_form': value.input_form,
                'replicate_counts': encode(value.replicate_counts),
                'source': value.source, 'response_units': value.response_units}
    if isinstance(value, Approach2ModelPair):
        return {'kind': 'pair', 'in_vitro': value.in_vitro_model, 'in_vivo': value.in_vivo_model}
    if isinstance(value, np.random.Generator):
        return {'kind': 'generator', 'bit_generator': type(value.bit_generator).__name__,
                'state': encode(value.bit_generator.state)}
    if isinstance(value, np.random.RandomState):
        return {'kind': 'randomstate', 'state': encode(value.get_state())}
    if isinstance(value, tuple):
        return {'kind': 'tuple', 'values': [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict) and all(isinstance(key, str) for key in value):
        return {'kind': 'mapping', 'values': {key: encode(item) for key, item in value.items()}}
    raise ValueError(f'Unsupported capture type: {type(value).__name__}.')


def decode(value):
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        raise ValueError('Invalid capture value.')
    kind = value.get('kind')
    if kind == 'scalar':
        array = decode(value['array'])
        if not isinstance(array, np.ndarray) or array.ndim:
            raise ValueError('Invalid scalar capture.')
        return array[()]
    if kind == 'array':
        dtype, shape = np.dtype(value['dtype']), value['shape']
        if (dtype.kind not in 'biuf' or dtype.itemsize > 16 or len(shape) > 2
                or any(type(n) is not int or not 0 <= n <= 1_000_000 for n in shape)):
            raise ValueError('Invalid capture array type or shape.')
        expected = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
        if expected > 16 * 1024**2:
            raise ValueError('Capture array exceeds 16 MiB.')
        data = base64.b64decode(value['data'], validate=True)
        if len(data) != expected:
            raise ValueError('Capture array byte count does not match its shape.')
        return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if kind == 'course':
        return TimeCourse(decode(value['time']), decode(value['value']), label=value['label'],
                          observation_uncertainty=decode(value['uncertainty']))
    if kind == 'uncertainty':
        return ResolvedObservationUncertainty(decode(value['sigma']),
            response_kind=value['response_kind'], input_form=value['input_form'],
            replicate_counts=decode(value['replicate_counts']), source=value['source'],
            response_units=value['response_units'])
    if kind == 'pair':
        return Approach2ModelPair(value['in_vitro'], value['in_vivo'])
    if kind == 'generator':
        allowed = ('PCG64', 'PCG64DXSM', 'MT19937', 'Philox', 'SFC64')
        name = value['bit_generator']
        if name not in allowed or not hasattr(np.random, name):
            raise ValueError('Unsupported bit generator in capture.')
        bit_generator = getattr(np.random, name)(0)
        bit_generator.state = decode(value['state'])
        return np.random.Generator(bit_generator)
    if kind == 'randomstate':
        state = np.random.RandomState(0)
        state.set_state(decode(value['state']))
        return state
    if kind == 'tuple':
        return tuple(decode(item) for item in value['values'])
    if kind == 'mapping':
        return {key: decode(item) for key, item in value['values'].items()}
    raise ValueError(f'Unknown capture record: {kind!r}.')


def select_evenly(items, limit):
    if len(items) <= limit:
        return list(items)
    return [items[int(index)] for index in np.linspace(0, len(items)-1, limit, dtype=int)]


def capture_result(result, directory, *, limit=12, label=''):
    if result.comparison is None or result.request is None or result.request.ivivc_options is None:
        return None
    pool, missing = [], 0
    for candidate, comparison in enumerate(result.comparison.results.values(), 1):
        ivivc = comparison.ivivc
        if ivivc is None:
            continue
        for index, (vitro, vivo) in enumerate(zip(ivivc.in_vitro_data, ivivc.in_vivo_data)):
            if not isinstance(vitro, TimeCourse) or not isinstance(vivo, TimeCourse):
                missing += 1
                continue
            pool.append(dict(case_id=f'C{candidate:03d}-S{index+1:03d}',
                candidate=candidate, study=index+1, in_vitro=vitro, in_vivo=vivo,
                truth={name: values[index].copy() for name, values in ivivc.truth.items()}))
    # Sample the replayable pool, without filtering on fit/interval success.
    selected = select_evenly(pool, limit)
    if not selected:
        return None
    options = deepcopy(dict(result.request.ivivc_options))
    payload = dict(schema=SCHEMA, label=label, replayable_studies=len(pool),
                   missing_input_studies=missing, selected_cases=len(selected),
                   options=encode(options), cases=encode(selected))
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (identifier('capture') + '.json')
    path.write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return path


def load_capture(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError('Capture exceeds 64 MiB.')
    payload = json.loads(path.read_text(encoding='utf-8'))
    if payload.get('schema') != SCHEMA:
        raise ValueError('Unsupported initialization capture schema.')
    options, cases = decode(payload['options']), decode(payload['cases'])
    if not isinstance(options, dict) or not isinstance(cases, list) or not 1 <= len(cases) <= 10000:
        raise ValueError('Invalid capture options or case list.')
    for case in cases:
        if not isinstance(case, dict) or any(not isinstance(case.get(side), TimeCourse)
                                           for side in ('in_vitro', 'in_vivo')):
            raise ValueError('Every captured case must contain both input time courses.')
    return payload, options, cases

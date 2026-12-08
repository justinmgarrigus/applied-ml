"""Standalone transformer and graph-neural-network occupation wavefunctions.

Both models read the same input as the occupation MLP, a 0/1 vector over the
lowest-Landau-level orbitals a=0..N_phi, and return two real channels: log
magnitude and phase.  Each orbital is a token/node with features
[n_a, m_a/Q, (m_a/Q)^2] plus a learned per-orbital embedding, where
m_a/Q runs from -1 to 1 across the sphere.  Neither model contains the MLP,
a Laughlin factor, L=0 projection, or ED data.

transformer: `layers` pre-norm residual blocks of multi-head self-attention
    (HEADS heads, width `width`) and a tanh feed-forward layer (2*width).
gnn: `layers` residual message-passing rounds on the complete orbital graph.
    Edge features are fixed geometric functions of the orbital separation, so
    messages are weighted by a learned edge filter, not by attention scores.

Both pool node states separately over occupied and empty orbitals, then apply
one linear readout.  The readout starts small, as in the MLP, so the initial
state is close to uniform.  Parameter names carry a model prefix ('tf_' or
'gnn_'), which identifies the variant from a parameter dictionary alone.
"""
from __future__ import annotations

from numbers import Integral

import jax
import jax.numpy as jnp
import numpy as np

HEADS = 4
NODE_FEATURES = 3
EDGE_FEATURES = 4
PREFIX = {'transformer': 'tf_', 'gnn': 'gnn_'}


def variant(params):
    for kind, prefix in PREFIX.items():
        if any(name.startswith(prefix) for name in params):
            return kind
    return None


def _check_positive(**values):
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f'{name} must be a positive integer')


def _dense(key, fan_in, fan_out, scale=1.0):
    return scale / np.sqrt(fan_in) * jax.random.normal(key, (fan_in, fan_out), dtype=jnp.float64)


def initialize(norb, width=32, layers=2, kind='transformer', seed=1729):
    _check_positive(norb=norb, width=width, layers=layers)
    if kind not in PREFIX:
        raise ValueError(f'Unknown standalone architecture {kind!r}')
    if kind == 'transformer' and width % HEADS:
        raise ValueError(f'transformer width must be divisible by {HEADS} heads')
    p = PREFIX[kind]
    key = jax.random.PRNGKey(seed)
    keys = iter(jax.random.split(key, 4 + 8 * layers))
    params = {
        p + 'embed_W': _dense(next(keys), NODE_FEATURES, width),
        p + 'embed_b': jnp.zeros((width,), dtype=jnp.float64),
        p + 'pos': .1 * jax.random.normal(next(keys), (norb, width), dtype=jnp.float64),
        p + 'head_W': _dense(next(keys), 2 * width, 2, scale=.02),
        p + 'head_b': jnp.zeros((2,), dtype=jnp.float64),
    }
    ones, zeros = jnp.ones((width,), dtype=jnp.float64), jnp.zeros((width,), dtype=jnp.float64)
    for layer in range(layers):
        q = f'{p}{layer}_'
        if kind == 'transformer':
            params.update({
                q + 'norm1_scale': ones, q + 'norm1_bias': zeros,
                q + 'qkv_W': _dense(next(keys), width, 3 * width),
                q + 'qkv_b': jnp.zeros((3 * width,), dtype=jnp.float64),
                q + 'mix_W': _dense(next(keys), width, width, scale=.5),
                q + 'mix_b': zeros,
                q + 'norm2_scale': ones, q + 'norm2_bias': zeros,
                q + 'ff1_W': _dense(next(keys), width, 2 * width),
                q + 'ff1_b': jnp.zeros((2 * width,), dtype=jnp.float64),
                q + 'ff2_W': _dense(next(keys), 2 * width, width, scale=.5),
                q + 'ff2_b': zeros,
            })
        else:
            params.update({
                q + 'edge_W': _dense(next(keys), EDGE_FEATURES, width),
                q + 'edge_b': zeros,
                q + 'msg_W': _dense(next(keys), width, width),
                q + 'msg_b': zeros,
                q + 'upd_W': _dense(next(keys), 2 * width, width, scale=.5),
                q + 'upd_b': zeros,
                q + 'norm_scale': ones, q + 'norm_bias': zeros,
            })
    architecture(params)
    return params


def _layers(params, prefix):
    count = 0
    while any(name.startswith(f'{prefix}{count}_') for name in params):
        count += 1
    return count


def architecture(params):
    kind = variant(params)
    if kind is None:
        raise ValueError('Not a standalone transformer/GNN parameter set')
    p = PREFIX[kind]
    if any(not name.startswith(p) for name in params):
        raise ValueError('Mixed parameter schemas in a standalone architecture')
    norb, width = params[p + 'pos'].shape
    count = int(sum(np.size(value) for value in params.values()))
    return dict(variant=kind, readout='final', orbitals=int(norb), base_width=int(width),
                base_layers=_layers(params, p), heads=HEADS if kind == 'transformer' else None,
                total_parameter_count=count, parameter_count=count,
                correction_parameter_count=0, residual_blocks=_layers(params, p))


def _norm(hidden, scale, bias):
    return hidden * jax.lax.rsqrt(jnp.mean(hidden**2, axis=-1, keepdims=True) + 1e-6) * scale + bias


def _node_inputs(params, prefix, occupation):
    norb = occupation.shape[0]
    coordinate = jnp.linspace(-1.0, 1.0, norb, dtype=jnp.float64)
    features = jnp.stack((2.0 * occupation - 1.0, coordinate, coordinate**2), axis=-1)
    hidden = jnp.tanh(features @ params[prefix + 'embed_W'] + params[prefix + 'embed_b'] + params[prefix + 'pos'])
    return hidden, coordinate


def _readout(params, prefix, hidden, occupation):
    occupied = jnp.sum(occupation[:, None] * hidden, axis=0) / jnp.maximum(jnp.sum(occupation), 1.0)
    empty = jnp.sum((1.0 - occupation[:, None]) * hidden, axis=0) / jnp.maximum(jnp.sum(1.0 - occupation), 1.0)
    output = jnp.concatenate((occupied, empty)) @ params[prefix + 'head_W'] + params[prefix + 'head_b']
    return output[0] + 1j * output[1]


def _transformer(params, occupation):
    p = 'tf_'
    hidden, _ = _node_inputs(params, p, occupation)
    norb, width = hidden.shape
    head_width = width // HEADS
    for layer in range(_layers(params, p)):
        q = f'{p}{layer}_'
        normalized = _norm(hidden, params[q + 'norm1_scale'], params[q + 'norm1_bias'])
        qkv = (normalized @ params[q + 'qkv_W'] + params[q + 'qkv_b']).reshape((norb, 3, HEADS, head_width))
        query, key, value = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        logits = jnp.einsum('ahd,bhd->hab', query, key) / jnp.sqrt(float(head_width))
        weights = jax.nn.softmax(logits, axis=-1)
        attended = jnp.einsum('hab,bhd->ahd', weights, value).reshape((norb, width))
        hidden = hidden + attended @ params[q + 'mix_W'] + params[q + 'mix_b']
        normalized = _norm(hidden, params[q + 'norm2_scale'], params[q + 'norm2_bias'])
        hidden = hidden + jnp.tanh(normalized @ params[q + 'ff1_W'] + params[q + 'ff1_b']) @ params[q + 'ff2_W'] + params[q + 'ff2_b']
    return _readout(params, p, hidden, occupation)


def _gnn(params, occupation):
    p = 'gnn_'
    hidden, coordinate = _node_inputs(params, p, occupation)
    difference = coordinate[:, None] - coordinate[None, :]
    edges = jnp.stack((difference, jnp.abs(difference), difference**2,
                       coordinate[:, None] * coordinate[None, :]), axis=-1)
    norb = hidden.shape[0]
    mask = 1.0 - jnp.eye(norb, dtype=jnp.float64)
    for layer in range(_layers(params, p)):
        q = f'{p}{layer}_'
        normalized = _norm(hidden, params[q + 'norm_scale'], params[q + 'norm_bias'])
        filters = jnp.tanh(edges @ params[q + 'edge_W'] + params[q + 'edge_b'])          # (a, b, width)
        sources = jnp.tanh(normalized @ params[q + 'msg_W'] + params[q + 'msg_b'])        # (b, width)
        messages = jnp.einsum('ab,abw,bw->aw', mask, filters, sources) / (norb - 1)
        update = jnp.concatenate((normalized, messages), axis=-1)
        hidden = hidden + jnp.tanh(update @ params[q + 'upd_W'] + params[q + 'upd_b'])
    return _readout(params, p, hidden, occupation)


def log_psi(params, occupation):
    """Complex log coefficient of one canonical LLL Slater determinant."""
    occupation = jnp.asarray(occupation, dtype=jnp.float64)
    return _transformer(params, occupation) if variant(params) == 'transformer' else _gnn(params, occupation)

"""JAX execution of the pinned 9B text decoder. The token embedding table stays on the host."""
from functools import partial
import json
from pathlib import Path
import struct

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np
from ml_dtypes import bfloat16


BF = jnp.bfloat16
F = jnp.float32


def weights():
    """Map unmodified safetensors, copying only decoder weights onto the accelerator."""
    tensors = {}
    for path in Path('base').glob('*.safetensors'):
        with path.open('rb') as f:
            size, = struct.unpack('<Q', f.read(8))
            header = json.loads(f.read(size))
        for name, item in header.items():
            if not name.startswith(('model.language_model.', 'lm_head.')):
                continue
            dt = {'BF16': bfloat16, 'F32': np.float32}[item['dtype']]
            offset, end = item['data_offsets']
            x = np.memmap(path, mode='r', dtype=dt, offset=8 + size + offset, shape=tuple(item['shape']))
            assert x.nbytes == end - offset
            tensors[name.removeprefix('model.language_model.')] = x
    return tensors


def rms(x, w, plus_one=True):
    x = x.astype(F)
    unit = x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    if plus_one:
        return (unit * (1 + w.astype(F))).astype(BF)
    return unit.astype(BF) * w


def projection(x, w, name, adapter=None):
    y = x @ w[name + '.weight'].T
    if adapter is not None:
        a = adapter[name + '.lora_A.default.weight']
        b = adapter[name + '.lora_B.default.weight']
        delta = (x.astype(F) @ a.T) @ b.T
        y = (y.astype(F) + 2 * delta).astype(BF)
    return y


def ff(x, w, adapter=None):
    h = rms(x, w['post_attention_layernorm.weight'])
    gate = jax.nn.silu(projection(h, w, 'mlp.gate_proj', adapter))
    u = projection(h, w, 'mlp.up_proj', adapter)
    return x + projection(gate * u, w, 'mlp.down_proj', adapter)


def delta_step(memory, inputs):
    q, k, v, beta, decay = inputs
    memory = memory * decay[:, None, None]
    error = v - jnp.sum(memory * k[:, :, None], axis=1)
    memory = memory + k[:, :, None] * (error * beta[:, None])[:, None, :]
    return memory, jnp.sum(memory * q[:, :, None], axis=1).astype(BF)


def linear_block(x, w, cache):
    history, memory = cache
    h = rms(x, w['input_layernorm.weight'])
    mixed = projection(h, w, 'linear_attn.in_proj_qkv')
    stream = jnp.concatenate((history, mixed), axis=0)
    conv = w['linear_attn.conv1d.weight']
    y = sum(stream[i:i+len(x)].astype(F) * conv[i].astype(F) for i in range(4))
    q, k, v = jnp.split(jax.nn.silu(y.astype(BF)), [2048, 4096], axis=-1)

    def normalize(t):
        heads = t.reshape(len(t), 16, 128)
        norm = lax.rsqrt(jnp.sum(heads * heads, axis=-1, keepdims=True) + 1e-6)
        return jnp.repeat(heads * norm, 2, axis=1).astype(F)

    a = projection(h, w, 'linear_attn.in_proj_a').astype(F)
    b = projection(h, w, 'linear_attn.in_proj_b')
    g = -jnp.exp(w['linear_attn.A_log']) * jax.nn.softplus(a + w['linear_attn.dt_bias'])
    args = (normalize(q) * (128 ** -0.5), normalize(k), v.reshape(len(x), 32, 128).astype(F),
            jax.nn.sigmoid(b).astype(F), jnp.exp(g))
    memory, out = lax.scan(delta_step, memory, args)
    z = projection(h, w, 'linear_attn.in_proj_z').reshape(out.shape)
    gated = rms(out, w['linear_attn.norm.weight'], False) * jax.nn.silu(z.astype(F))
    result = x + projection(gated.astype(BF).reshape(x.shape), w, 'linear_attn.out_proj')
    return ff(result, w), (stream[-3:], memory)


def rotary(t, angles):
    a, b = t[..., :32], t[..., 32:64]
    c, s = jnp.cos(angles).astype(BF), jnp.sin(angles).astype(BF)
    return jnp.concatenate((a * c - b * s, b * c + a * s, t[..., 64:]), axis=-1)


def attention(x, w, kv, pos, adapter):
    n = len(x)
    h = rms(x, w['input_layernorm.weight'])
    qg = projection(h, w, 'self_attn.q_proj', adapter).reshape(n, 16, 512)
    q, gate = jnp.split(qg, 2, axis=-1)
    k = projection(h, w, 'self_attn.k_proj', adapter).reshape(n, 4, 256)
    v = projection(h, w, 'self_attn.v_proj', adapter)
    # A text-only input has identical positions on all three M-RoPE axes.
    positions = pos + jnp.arange(n)
    theta = 1.0 / (10000000.0 ** (jnp.arange(32, dtype=F) / 32))
    angles = positions[:, None, None].astype(F) * theta
    q = rotary(rms(q, w['self_attn.q_norm.weight']), angles)
    k = rotary(rms(k, w['self_attn.k_norm.weight']), angles)
    keys = lax.dynamic_update_slice(kv[0], k.reshape(n, 1024), (pos, 0))
    values = lax.dynamic_update_slice(kv[1], v, (pos, 0))
    logits = jnp.einsum('thgd,shd->thgs', q.reshape(n, 4, 4, 256), keys.reshape(-1, 4, 256),
                        preferred_element_type=F) * (256 ** -0.5)
    mask = jnp.arange(len(keys)) <= positions[:, None, None, None]
    probs = jax.nn.softmax(jnp.where(mask, logits, -jnp.inf), axis=-1).astype(BF)
    out = jnp.einsum('thgs,shd->thgd', probs, values.reshape(-1, 4, 256)).reshape(n, 4096)
    out = out * jax.nn.sigmoid(gate.reshape(n, 4096))
    y = x + projection(out, w, 'self_attn.o_proj', adapter)
    return ff(y, w, adapter), (keys, values)


@partial(jax.jit, donate_argnums=(1,))
def group(layers, states, x, pos, adapter):
    new = []
    for i in range(3):
        x, cache = linear_block(x, layers[i], states[i])
        new.append(cache)
    x, kv = attention(x, layers[-1], states[-1], pos, adapter)
    return x, (*new, kv)


@jax.jit
def last_hidden(x, norm):
    return rms(x[-1:], norm)


@jax.jit
def head(x, matrix):
    return (x @ matrix.T)[0]


@partial(jax.jit, donate_argnums=(0,), static_argnums=(1,))
def extend(x, amount):
    return jnp.pad(x, ((0, amount), (0, 0)))


class Decoder:
    def __init__(self, info):
        self.device, = jax.devices('tpu')
        self.params = weights()
        self.embed = self.params['embed_tokens.weight']
        self.norm = jax.device_put(self.params['norm.weight'])
        assert self.embed.shape == self.params['lm_head.weight'].shape == (248320, 4096)
        self.layers = []
        for index in range(32):
            prefix = f'layers.{index}.'
            tensors = {}
            for name, t in self.params.items():
                if name.startswith(prefix):
                    if name.endswith('conv1d.weight'):
                        t = t[:, 0, :].T.copy()
                    tensors[name.removeprefix(prefix)] = jax.device_put(t)
            self.layers.append(tensors)
        self.adapter = {k: jax.device_put(v) for k, v in np.load('prepared761/lora.npz').items()}
        assert info['lora']['layer'] == 23 and info['lora']['scale'] == 2 and len(self.adapter) == 14
        jax.block_until_ready(self.layers)
        self.accel_head = None
        self.host_head = None
        self.states = []
        self.pos = 0
        self.capacity = 0

    def stats(self):
        return {k: int(v) for k, v in self.device.memory_stats().items()
                if k in ('bytes_limit', 'bytes_in_use', 'peak_bytes_in_use')}

    def reset(self, trained):
        self.states.clear()
        self.pos = 0
        self.trained = trained
        self.capacity = 8192
        for _ in range(8):
            recurrent = [(jnp.zeros((3, 8192), BF), jnp.zeros((32, 128, 128), F)) for _ in range(3)]
            kv = tuple(jnp.zeros((self.capacity, 1024), BF) for _ in range(2))
            self.states.append((*recurrent, kv))
        jax.block_until_ready(self.states)

    def project(self, x):
        # The untied vocabulary projection can run on the host as the live cache grows.
        # Always evaluate the entire vocabulary, even for masked inputs.
        if self.accel_head is None and self.host_head is None:
            st = self.stats()
            matrix = self.params['lm_head.weight']
            if st['bytes_limit'] - st['bytes_in_use'] > matrix.nbytes + 320 * 2**20:
                self.accel_head = jax.device_put(matrix)
            else:
                self.host_head = matrix.astype(np.float32)
        if self.accel_head is not None:
            return np.asarray(head(x, self.accel_head), dtype=np.float32)
        logits = self.host_head @ np.asarray(x[0], dtype=np.float32)
        return logits.astype(bfloat16).astype(np.float32)

    def forward(self, embeddings):
        if self.pos + len(embeddings) > self.capacity:
            if self.accel_head is not None:
                self.accel_head.delete()
                self.accel_head = None
            self.capacity += 8192
            for i, (*rec, kv) in enumerate(self.states):
                self.states[i] = (*rec, tuple(extend(v, 8192) for v in kv))
                jax.block_until_ready(self.states[i])
        x = jax.device_put(embeddings)
        for i in range(8):
            lora = self.adapter if self.trained and i == 5 else None
            x, self.states[i] = group(self.layers[4*i:4*i+4], self.states[i], x, self.pos, lora)
        self.pos += len(embeddings)
        return last_hidden(x, self.norm)

    def prefill(self, embeddings):
        # Fixed-size chunks avoid recompiling the entire model for every prompt length.
        i = 0
        while i < len(embeddings):
            count = 128 if len(embeddings) - i >= 128 else 1
            x = self.forward(embeddings[i:i+count])
            i += count
        return self.project(x)

    def decode(self, token):
        return self.project(self.forward(self.embed[token:token+1]))

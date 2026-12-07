"""Group-32 asymmetric KV storage for Transformers 4.57.6 (batch-preserving inference)."""

from dataclasses import dataclass

import torch
from transformers.cache_utils import Cache, DynamicCache, DynamicLayer


@dataclass
class Packed:
    codes: torch.Tensor
    minimum: torch.Tensor
    scale: torch.Tensor
    bits: int

    @classmethod
    def encode(cls, x, bits):
        groups = x.float().unflatten(-1, (-1, 32))
        lo = groups.amin(-1, keepdim=True)
        scale = (groups.amax(-1, keepdim=True) - lo) / ((1 << bits) - 1)
        code = ((groups - lo) / torch.where(scale > 0, scale, 1)).round().clamp(0, (1 << bits) - 1).int()
        octets = code.reshape(*groups.shape[:-1], 4, 8)
        shifts = torch.arange(8, device=x.device, dtype=torch.int64) * bits
        word = (octets.to(torch.int64) << shifts).sum(-1)
        byte_shifts = torch.arange(bits, device=x.device) * 8
        packed = ((word[..., None] >> byte_shifts) & 255).to(torch.uint8)
        return cls(packed, lo, scale, bits)

    def append(self, page, axis):
        return Packed(
            torch.cat((self.codes, page.codes), axis),
            torch.cat((self.minimum, page.minimum), axis),
            torch.cat((self.scale, page.scale), axis),
            self.bits,
        )

    def decode(self, dtype):
        shifts = torch.arange(self.bits, device=self.codes.device) * 8
        word = (self.codes.long() << shifts).sum(-1)
        shifts = torch.arange(8, device=word.device) * self.bits
        codes = ((word[..., None] >> shifts) & ((1 << self.bits) - 1)).flatten(-2)
        return (codes * self.scale + self.minimum).flatten(-2).to(dtype)


class KiviLayer(DynamicLayer):
    def __init__(self, bits, residual, bypass):
        super().__init__()
        self.bits, self.residual, self.bypass = bits, residual, bypass
        self.pk = self.pv = None
        self.packed_length = 0

    def get_seq_length(self):
        return self.packed_length + super().get_seq_length()

    def update(self, key_states, value_states, cache_kwargs=None):
        prefill = not self.is_initialized
        if not self.bypass and not prefill and key_states.shape[-2] > 1:
            raise ValueError("stream incremental KIVI updates one token at a time")
        k, v = super().update(key_states, value_states, cache_kwargs)
        if self.bypass:
            return k, v
        # Native prefill attention sees the original BF16 prompt. Seal the cache
        # only after constructing the states for the current attention operation.
        fullk = k if self.pk is None else torch.cat((self.pk.decode(k.dtype).transpose(-2, -1), k), -2)
        fullv = v if self.pv is None else torch.cat((self.pv.decode(v.dtype), v), -2)
        if prefill:
            nk = (k.shape[-2] // 32) * 32
        else:
            nk = self.residual if k.shape[-2] == self.residual else 0
        nv = max(0, v.shape[-2] - self.residual)
        if nk:
            page = Packed.encode(k[..., :nk, :].transpose(-2, -1), self.bits)
            self.pk = page if self.pk is None else self.pk.append(page, 3)
            self.keys = k[..., nk:, :].clone(memory_format=torch.contiguous_format)
            self.packed_length += nk
        if nv:
            page = Packed.encode(v[..., :nv, :], self.bits)
            self.pv = page if self.pv is None else self.pv.append(page, 2)
            self.values = v[..., nv:, :].clone(memory_format=torch.contiguous_format)
        return fullk, fullv


class KiviCache(DynamicCache):
    def __init__(self, config, bits, residual=128, bypass=False):
        if bits not in (3, 4) or residual < 32 or residual % 32:
            raise ValueError("expected 3/4 bits and positive group-aligned residual")
        self.residual, self.bypass = residual, bypass
        Cache.__init__(
            self, layers=[KiviLayer(bits, residual, bypass) for _ in range(config.num_hidden_layers)]
        )

    def coverage(self):
        layer = self.layers[0]
        length = layer.get_seq_length()
        nk = layer.packed_length
        nv = length - layer.values.shape[-2]
        return dict(
            tokens=length,
            packed_keys=nk,
            packed_values=nv,
            packed_key_fraction=nk / length,
            packed_value_fraction=nv / length,
        )

    def snapshot(self):
        return [(l.pk, l.pv, l.packed_length, l.keys, l.values, l.is_initialized) for l in self.layers]

    def restore(self, snapshot):
        for l, state in zip(self.layers, snapshot):
            l.pk, l.pv, l.packed_length, l.keys, l.values, l.is_initialized = state

    def crop(self, max_length):
        if self.get_seq_length() != max_length:
            raise ValueError("restore the pre-proposal snapshot and replay the accepted prefix")


def cache_chunks(cache, ids):
    while ids.shape[-1]:
        take = ids.shape[-1]
        if isinstance(cache, KiviCache) and not cache.bypass and cache.get_seq_length():
            take = 1
        yield ids[:, :take]
        ids = ids[:, take:]

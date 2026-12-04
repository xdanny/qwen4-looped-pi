"""Fold parallel input projections along output rows, preserving packed affine weights."""

import copy
from functools import partial

import mlx.core as mx
import mlx.nn as nn


@partial(mx.compile, shapeless=True)
def _add_lora(y, x, a, b):
    delta = (x.astype(mx.float32) @ a.T) @ b.T
    return (y.astype(mx.float32) + delta).astype(y.dtype)


class AdditiveLinear(nn.Module):
    def __init__(self, base, a, b):
        super().__init__()
        input_width = (base.scales.shape[-1] * base.group_size
                       if isinstance(base, nn.QuantizedLinear) else base.weight.shape[-1])
        if (a.ndim != 2 or b.ndim != 2 or a.shape != (b.shape[1], input_width)
                or b.shape[0] != base.weight.shape[0]):
            raise ValueError("Folded LoRA factors disagree with the projection dimensions")
        self.base = base
        self.a, self.b = a.astype(mx.float32), b.astype(mx.float32)

    def __call__(self, x):
        return _add_lora(self.base(x), x, self.a, self.b)


def _layout(linear):
    return (type(linear), getattr(linear, "bits", None), getattr(linear, "group_size", None),
            getattr(linear, "mode", None),
            tuple(sorted((k, v.dtype, v.shape[1:]) for k, v in linear.items())))


def _pack_rows(linears, cuts):
    packed = copy.copy(linears[0])
    for field in packed:
        packed[field] = mx.concatenate([linear[field] for linear in linears], axis=0)
    mx.eval(packed.parameters())
    # Other visits and the original base can still call individual projections.
    # Their row views share the single packed allocation for this physical layer.
    for field, joined in packed.items():
        for linear, view in zip(linears, mx.split(joined, cuts, axis=0), strict=True):
            linear[field] = view
    return packed


@mx.compile
def _add_slices(x, outputs, a, rank_cuts, bs):
    low = mx.split(x.astype(mx.float32) @ a.T, list(rank_cuts), axis=-1)
    return [(y.astype(mx.float32) + z @ b.T).astype(y.dtype)
            for y, z, b in zip(outputs, low, bs, strict=True)]


def _cuts(widths):
    total, cuts = 0, []
    for width in widths[:-1]:
        total += width
        cuts.append(total)
    return tuple(cuts)


class _ProjectionGroup(nn.Module):
    def __init__(self, names, base, sites, cuts):
        super().__init__()
        self.names, self.base, self.cuts = names, base, cuts
        self.a = None
        if isinstance(sites[0], AdditiveLinear):
            self.a = mx.concatenate([s.a for s in sites])
            self.bs = [s.b for s in sites]
            self.rank_cuts = _cuts([s.a.shape[0] for s in sites])
            mx.eval(self.a)
            for site, view in zip(sites, mx.split(self.a, list(self.rank_cuts)), strict=True):
                site.a = view

    def __call__(self, x):
        outputs = mx.split(self.base(x), list(self.cuts), axis=-1)
        if self.a is None:
            return outputs
        return _add_slices(x, outputs, self.a, self.rank_cuts, self.bs)


class _FusedInputs(nn.Module):
    def __init__(self, native, groups):
        super().__init__()
        self.native, self.groups = native, groups

    def __call__(self, x, *args, **kwargs):
        # The pinned native QSA/GDN implementations call these leaves with x.
        # Bind only this invocation's results. Their masks, kernels and caches stay native.
        layer = copy.copy(self.native)
        for group in self.groups:
            for name, value in zip(group.names, group(x), strict=True):
                layer[name] = lambda _, output=value: output
        return layer(x, *args, **kwargs)


def fuse_inputs(layer, packed_bases):
    if "self_attn" in layer:
        member, sets = "self_attn", (("q_proj", "k_proj", "v_proj"),)
    else:
        member, sets = "linear_attn", (("in_proj_qkv", "in_proj_z"), ("in_proj_b", "in_proj_a"))
    native = layer[member]
    groups = []
    for names in sets:
        sites = [native[name] for name in names]
        adapted = [isinstance(site, AdditiveLinear) for site in sites]
        linears = [site.base if enabled else site for site, enabled in zip(sites, adapted)]
        if (len(set(adapted)) != 1 or type(linears[0]) not in (nn.Linear, nn.QuantizedLinear)
                or any(_layout(lin) != _layout(linears[0]) for lin in linears[1:])):
            continue
        key = tuple(id(lin) for lin in linears)
        cuts = _cuts([lin.weight.shape[0] for lin in linears])
        if key not in packed_bases:
            packed_bases[key] = _pack_rows(linears, cuts)
        groups.append(_ProjectionGroup(names, packed_bases[key], sites, cuts))
    if groups:
        layer = copy.copy(layer)
        layer[member] = _FusedInputs(native, groups)
    return layer

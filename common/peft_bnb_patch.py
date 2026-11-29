import functools
from types import SimpleNamespace
import torch
from bitsandbytes.nn import Linear4bit
from peft.tuners.lokr.layer import Linear as LoKrLinear, LoKrLayer
from peft.tuners.loha.layer import LoHaLayer
from common.torchao_nf4 import NF4Conv1x1


def _factored_lokr_linear(x, w1, w2, scaling, w2_a=None, w2_b=None):
    """Computes F.linear(x, kron(w1, w2) * scaling) without materializing the dense Kronecker matrix.

    Uses the Kronecker-vector identity: for w1 of shape (p, q) and w2 of shape (r, s),
    x @ kron(w1, w2).T reshaped to (..., p, r) equals w1 @ (x.reshape(..., q, s) @ w2.T).
    """
    p, q = w1.shape
    if w2 is not None:
        r, s = w2.shape
    else:
        r = w2_a.shape[0]
        s = w2_b.shape[1]

    orig_shape = x.shape[:-1]
    x_view = x.reshape(-1, q, s)
    if w2 is not None:
        t = torch.matmul(x_view, w2.t())
    else:
        t = torch.matmul(torch.matmul(x_view, w2_b.t()), w2_a.t())
    # (p, q) @ (N, q, r) -> (N, p, r)
    out = torch.matmul(w1, t)
    if scaling != 1.0:
        out = out * scaling
    return out.reshape(*orig_shape, p * r)


def _patch_lokr_factored_forward():
    """Avoids materializing the full (out_features, in_features) delta weight in LoKr Linear layers."""
    original = LoKrLinear._get_delta_activations
    if getattr(original, '_factored_patched', False):
        return

    @functools.wraps(original)
    def _get_delta_activations(self, adapter_name, input, *args, **kwargs):
        apply_rank_dropout = self.training and bool(self.rank_dropout[adapter_name])
        if apply_rank_dropout or adapter_name in self.lokr_t2:
            return original(self, adapter_name, input, *args, **kwargs)

        # Compute in the input's reduced precision (e.g. bf16) when active while keeping master
        # adapter weights and gradients in their original dtype (e.g. fp32).
        compute_dtype = input.dtype if input.dtype in (torch.bfloat16, torch.float16) else None

        if adapter_name in self.lokr_w1:
            w1 = self.lokr_w1[adapter_name]
            if compute_dtype is not None and w1.dtype != compute_dtype:
                w1 = w1.to(compute_dtype)
        else:
            w1_a = self.lokr_w1_a[adapter_name]
            w1_b = self.lokr_w1_b[adapter_name]
            if compute_dtype is not None:
                if w1_a.dtype != compute_dtype:
                    w1_a = w1_a.to(compute_dtype)
                if w1_b.dtype != compute_dtype:
                    w1_b = w1_b.to(compute_dtype)
            w1 = w1_a @ w1_b

        if adapter_name in self.lokr_w2:
            w2 = self.lokr_w2[adapter_name]
            if compute_dtype is not None and w2.dtype != compute_dtype:
                w2 = w2.to(compute_dtype)
            w2_a = w2_b = None
        else:
            w2 = None
            w2_a = self.lokr_w2_a[adapter_name]
            w2_b = self.lokr_w2_b[adapter_name]
            if compute_dtype is not None:
                if w2_a.dtype != compute_dtype:
                    w2_a = w2_a.to(compute_dtype)
                if w2_b.dtype != compute_dtype:
                    w2_b = w2_b.to(compute_dtype)

        x = self._cast_input_dtype(input, w1.dtype)
        return _factored_lokr_linear(x, w1, w2, self.scaling[adapter_name], w2_a=w2_a, w2_b=w2_b)

    _get_delta_activations._factored_patched = True
    LoKrLinear._get_delta_activations = _get_delta_activations


def _patch_get_delta_weight(layer_cls):
    original = layer_cls.get_delta_weight
    if getattr(original, '_bnb_patched', False):
        return

    @functools.wraps(original)
    def get_delta_weight(self, *args, **kwargs):
        base_layer = self.get_base_layer()
        if isinstance(base_layer, Linear4bit):
            # a bnb 4bit weight is stored packed (numel // 2, 1), but the delta is built at the dequantized
            # (out_features, in_features) size. The original only reads base_layer.weight.shape, so hand it
            # a meta tensor of the right shape instead of the packed one.
            shape = (base_layer.out_features, base_layer.in_features)
        elif isinstance(base_layer, NF4Conv1x1):
            # the torchao NF4 weight of a 1x1 conv is stored as an (out, in) matrix, since NF4Tensor
            # has no 4D views, but the conv adapter needs its delta at the (out, in, 1, 1) size
            shape = (base_layer.out_channels, base_layer.in_channels, 1, 1)
        else:
            return original(self, *args, **kwargs)
        shim = SimpleNamespace(weight=torch.empty(*shape, device='meta'))
        self.get_base_layer = lambda: shim
        try:
            return original(self, *args, **kwargs)
        finally:
            del self.get_base_layer

    get_delta_weight._bnb_patched = True
    layer_cls.get_delta_weight = get_delta_weight


def patch_lycoris_for_bnb_4bit():
    """peft's LoKr and LoHa reshape their delta to the shape of the stored weight of a bnb 4bit layer or of an
    NF4 1x1 conv, which is not the shape of the dequantized weight, so that fails."""
    _patch_get_delta_weight(LoKrLayer)
    _patch_get_delta_weight(LoHaLayer)
    _patch_lokr_factored_forward()

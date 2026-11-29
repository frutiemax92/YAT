import contextlib
import math

import torch


def _is_block_list(module):
    # the attention output projection is a ModuleList too, so only keep lists of real blocks
    return isinstance(module, torch.nn.ModuleList) and len(module) > 0 and all(
        sum(p.numel() for p in child.parameters()) > 1_000_000 for child in module)


# the norm weights and the like: streaming them saves nothing, and an unquantized one is saved by the autograd
# graph for the backward, which finds it back on the cpu when the hook of the block has already offloaded it
MIN_OFFLOADED_NUMEL = 1_000_000


def _frozen_tensors(block):
    for tensor in list(block.parameters()) + list(block.buffers()):
        if not tensor.requires_grad and tensor.numel() >= MIN_OFFLOADED_NUMEL:
            yield tensor


class BlockOffload:
    """Keeps the frozen weights of a share of the transformer blocks in pinned CPU memory.

    An offloaded block is copied to `device` right before its forward and released right after.
    Gradient checkpointing re-runs the forward during the backward, which fires the hooks again,
    so the memory is only freed if checkpointing is enabled. Trainable tensors (the adapter) never
    move, otherwise their grads would end up on the cpu next to the optimizer states. The blocks
    that are not offloaded and everything outside the blocks (embedders, norms, ...) sit on the
    device for good.
    """

    def __init__(self, model, device, percentage=100.0):
        self.device = device
        self.active = True
        self.offloaded = []

        block_params = set()
        blocks = []
        for module in model.modules():
            if _is_block_list(module):
                for block in module:
                    blocks.append(block)
                    block_params.update(id(p) for p in block.parameters())

        if len(blocks) == 0:
            raise ValueError('offload_to_cpu: no transformer block list found in the model')

        # spread the offloaded blocks evenly over the depth, so the resident ones are not all at one end
        fraction = max(0.0, min(100.0, float(percentage))) / 100.0
        offloaded = [math.floor((i + 1) * fraction + 1e-9) > math.floor(i * fraction + 1e-9)
                     for i in range(len(blocks))]

        # trainable tensors and everything outside the offloaded blocks live on the device
        offloaded_params = set()
        for block, is_offloaded in zip(blocks, offloaded):
            if is_offloaded:
                offloaded_params.update(id(t) for t in _frozen_tensors(block))
        for _, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if id(tensor) not in offloaded_params:
                tensor.data = tensor.data.to(device)

        # resident is a set shared by the hooks. Non reentrant checkpointing stops the recomputation
        # early, before the forward hook of the block runs, so a block can stay on the device after
        # its backward. Only one block is allowed to be resident: onloading the next one releases
        # the previous one
        self.resident = set()
        self.copy_stream = torch.cuda.Stream(device=self.device) if torch.cuda.is_available() else None
        self._block_index = {}
        self._last_index = None
        self._prefetched = None  # (block, ready_event, {id(tensor): gpu_tensor})
        for block, is_offloaded in zip(blocks, offloaded):
            if not is_offloaded:
                continue
            for tensor in _frozen_tensors(block):
                tensor.data = tensor.data.to('cpu').pin_memory()
            # keep the pinned copy around: moving back is then free instead of a device to host copy
            block._cpu_copies = {id(t): t.data for t in _frozen_tensors(block)}
            block._frozen_list = list(_frozen_tensors(block))
            block.register_forward_pre_hook(self._onload)
            block.register_forward_hook(self._offload)
            self._block_index[block] = len(self.offloaded)
            self.offloaded.append(block)

        torch.cuda.empty_cache()
        print(f'offload_to_cpu: {len(self.offloaded)} of {len(blocks)} blocks stream their frozen '
              f'weights from the cpu')

    def _release(self, block):
        for tensor in block._frozen_list:
            tensor.data = block._cpu_copies[id(tensor)]
        self.resident.discard(block)

    def _start_prefetch(self, next_idx):
        if self.copy_stream is None or not (0 <= next_idx < len(self.offloaded)):
            return
        next_block = self.offloaded[next_idx]
        if next_block in self.resident:
            return
        gpu_copies = {}
        with torch.cuda.stream(self.copy_stream):
            for tensor in next_block._frozen_list:
                gpu_copies[id(tensor)] = next_block._cpu_copies[id(tensor)].to(self.device, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(self.copy_stream)
        self._prefetched = (next_block, ready, gpu_copies)

    def _onload(self, block, args, kwargs=None):
        if not self.active:
            return
        for other in list(self.resident):
            if other is not block:
                self._release(other)
        self.resident.add(block)

        idx = self._block_index[block]
        current_stream = torch.cuda.current_stream(self.device) if self.copy_stream is not None else None

        if self._prefetched is not None and self._prefetched[0] is block:
            _, ready, gpu_copies = self._prefetched
            self._prefetched = None
            current_stream.wait_event(ready)
            for tensor in block._frozen_list:
                gpu_t = gpu_copies[id(tensor)]
                gpu_t.record_stream(current_stream)
                tensor.data = gpu_t
        else:
            # Direction changed or first block: drop any stale prefetch and load directly
            self._prefetched = None
            for tensor in block._frozen_list:
                tensor.data = block._cpu_copies[id(tensor)].to(self.device, non_blocking=True)

        # Predict next block: backward traverses in reverse order (idx == last - 1), forward goes +1
        direction = -1 if (self._last_index is not None and idx == self._last_index - 1) else 1
        self._last_index = idx
        self._start_prefetch(idx + direction)

    def _offload(self, block, args, output, kwargs=None):
        if self.active:
            self._release(block)

    @contextlib.contextmanager
    def on_device(self):
        """Put every offloaded block on the device for good, e.g. for the validation images.

        The pinned copies are kept, so leaving the context just drops the device tensors.
        """
        self.active = False
        self._prefetched = None
        self._last_index = None
        for block in self.offloaded:
            for tensor in block._frozen_list:
                tensor.data = block._cpu_copies[id(tensor)].to(self.device, non_blocking=True)
        try:
            yield
        finally:
            for block in self.offloaded:
                self._release(block)
            self.active = True
            torch.cuda.empty_cache()


def offload_frozen_blocks(model, device, percentage=100.0):
    return BlockOffload(model, device, percentage)


_PINNED_POOL = {}
_PINNED_POOL_COUNT = 0
_PINNED_POOL_MAX = 64


def _acquire_pinned(size, dtype, layout):
    global _PINNED_POOL_COUNT
    key = (tuple(size), dtype, layout)
    bucket = _PINNED_POOL.get(key)
    if bucket:
        for i, (buf, event) in enumerate(bucket):
            if event is None or event.query():
                bucket.pop(i)
                _PINNED_POOL_COUNT -= 1
                return buf
    return torch.empty(size, dtype=dtype, layout=layout, pin_memory=True)


def _release_pinned(buf, event):
    global _PINNED_POOL_COUNT
    if _PINNED_POOL_COUNT >= _PINNED_POOL_MAX:
        return
    key = (tuple(buf.size()), buf.dtype, buf.layout)
    _PINNED_POOL.setdefault(key, []).append((buf, event))
    _PINNED_POOL_COUNT += 1


def offload_activations(min_bytes=1024 * 1024, pin_memory=True):
    """Offload large autograd saved tensors (e.g. checkpointed block inputs) to pooled pinned CPU memory.

    Only moves plain CUDA activation tensors at least `min_bytes` in size, leaving parameters,
    quantized tensor subclasses, and small tensors (biases, norms, timestep embeddings) on GPU.
    """
    use_pin = pin_memory and torch.cuda.is_available()

    def pack(tensor):
        if (not tensor.is_cuda
                or type(tensor) is not torch.Tensor
                or tensor.is_sparse
                or tensor.numel() * tensor.element_size() < min_bytes):
            return (None, tensor)
        if use_pin:
            packed = _acquire_pinned(tensor.size(), tensor.dtype, tensor.layout)
            packed.copy_(tensor, non_blocking=True)
        else:
            packed = torch.empty(tensor.size(), dtype=tensor.dtype, layout=tensor.layout)
            packed.copy_(tensor)
        return (tensor.device, packed)

    def unpack(packed):
        device, tensor = packed
        if device is None:
            return tensor
        restored = tensor.to(device, non_blocking=use_pin)
        if use_pin:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(device))
            _release_pinned(tensor, ev)
        return restored

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

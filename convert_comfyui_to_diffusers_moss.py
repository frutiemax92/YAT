import argparse
import glob
import json
import os
import shutil
import sys

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file


def _resolve_base_transformer_dir(base_repo):
    if os.path.isdir(base_repo):
        sub = os.path.join(base_repo, 'transformer')
        return sub if os.path.isdir(sub) else base_repo
    snap = snapshot_download(
        base_repo,
        allow_patterns=['transformer/config.json', 'transformer/*.safetensors', 'transformer/*.index.json'],
    )
    return os.path.join(snap, 'transformer')


def _load_rope_bands(base_transformer_dir):
    index_path = os.path.join(base_transformer_dir, 'diffusion_pytorch_model.safetensors.index.json')
    if os.path.isfile(index_path):
        with open(index_path) as f:
            weight_map = json.load(f).get('weight_map', {})
        shard = weight_map.get('rope.bands')
        if shard is not None:
            with safe_open(os.path.join(base_transformer_dir, shard), framework='pt') as sf:
                return sf.get_tensor('rope.bands')
    for path in sorted(glob.glob(os.path.join(base_transformer_dir, '*.safetensors'))):
        with safe_open(path, framework='pt') as sf:
            if 'rope.bands' in sf.keys():
                return sf.get_tensor('rope.bands')
    return None


def _import_comfy_int8_layout(comfyui_dir):
    if comfyui_dir and comfyui_dir not in sys.path:
        sys.path.insert(0, comfyui_dir)
    from comfy.quant_ops import TensorWiseINT8Layout
    return TensorWiseINT8Layout


def _strip_prefix(key):
    for prefix in ('model.diffusion_model.', 'diffusion_model.'):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def convert_comfyui_to_diffusers_moss(
    comfyui_model_path,
    output_dir,
    base_repo='OpenMOSS-Team/MOSS-Image-Base',
    comfyui_dir='/home/lucas/Documents/ComfyUI',
    dtype=torch.bfloat16,
    max_shard_size_bytes=5 * 1024 ** 3,
    device=None,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    base_transformer_dir = _resolve_base_transformer_dir(base_repo)
    os.makedirs(output_dir, exist_ok=True)

    with safe_open(comfyui_model_path, framework='pt') as sf:
        all_keys = set(sf.keys())
        has_comfy_quant = any(k.endswith('.comfy_quant') for k in all_keys)
        int8_layout = _import_comfy_int8_layout(comfyui_dir) if has_comfy_quant else None

        state_dict = {}
        dequant_count = 0
        split_qkv_count = 0

        for key in sorted(all_keys):
            if key.endswith('.comfy_quant') or key.endswith('.weight_scale') or key.endswith('.comfy_attention.config'):
                continue

            base_key = key[:-len('.weight')] if key.endswith('.weight') else None
            quant_key = f'{base_key}.comfy_quant' if base_key is not None else None

            if quant_key is not None and quant_key in all_keys:
                layer_conf = json.loads(bytes(sf.get_tensor(quant_key).tolist()).decode('utf-8'))
                fmt = layer_conf.get('format')
                if fmt != 'int8_tensorwise':
                    raise ValueError(f'Unsupported comfy_quant format {fmt!r} on {key}')
                w_q = sf.get_tensor(key).to(device)
                w_scale = sf.get_tensor(f'{base_key}.weight_scale').to(device)
                params_conf = layer_conf.get('params', {})
                if not isinstance(params_conf, dict):
                    params_conf = {}
                convrot = bool(layer_conf.get('convrot', params_conf.get('convrot', False)))
                convrot_groupsize = int(layer_conf.get('convrot_groupsize', params_conf.get('convrot_groupsize', 256)))
                params = int8_layout.Params(
                    scale=w_scale,
                    orig_dtype=dtype,
                    orig_shape=tuple(w_q.shape),
                    convrot=convrot,
                    convrot_groupsize=convrot_groupsize,
                )
                tensor = int8_layout.dequantize(w_q, params).to(device='cpu', dtype=dtype).contiguous()
                del w_q, w_scale
                dequant_count += 1
            else:
                tensor = sf.get_tensor(key)
                if tensor.is_floating_point():
                    tensor = tensor.to(dtype=dtype)
                tensor = tensor.contiguous()

            diffusers_key = _strip_prefix(key)
            if diffusers_key.endswith('.proj.qkv.weight'):
                prefix = diffusers_key[:-len('qkv.weight')]
                q, k, v = tensor.chunk(3, dim=0)
                state_dict[f'{prefix}q.weight'] = q.contiguous()
                state_dict[f'{prefix}k.weight'] = k.contiguous()
                state_dict[f'{prefix}v.weight'] = v.contiguous()
                split_qkv_count += 1
            else:
                state_dict[diffusers_key] = tensor

    if 'rope.bands' not in state_dict:
        rope_bands = _load_rope_bands(base_transformer_dir)
        if rope_bands is not None:
            state_dict['rope.bands'] = rope_bands.contiguous()

    expected = ('shared_block_modulation.weight', 'layers.0.proj.ffn_up_gate.weight', 'layers.0.proj.q.weight', 'video_embedder.weight')
    missing = [k for k in expected if k not in state_dict]
    assert not missing, f'Converted state dict does not look like a diffusers MOSS-Image transformer, missing: {missing}'

    shutil.copy2(os.path.join(base_transformer_dir, 'config.json'), os.path.join(output_dir, 'config.json'))

    # Shard weights into <= max_shard_size_bytes files so diffusers/bnb can load them with low peak RAM
    shards = []
    current_shard = {}
    current_size = 0
    total_size = 0
    for key, tensor in state_dict.items():
        nbytes = tensor.numel() * tensor.element_size()
        total_size += nbytes
        if current_shard and current_size + nbytes > max_shard_size_bytes:
            shards.append(current_shard)
            current_shard = {}
            current_size = 0
        current_shard[key] = tensor
        current_size += nbytes
    if current_shard:
        shards.append(current_shard)

    if len(shards) == 1:
        save_file(shards[0], os.path.join(output_dir, 'diffusion_pytorch_model.safetensors'))
    else:
        weight_map = {}
        num_shards = len(shards)
        for idx, shard in enumerate(shards, start=1):
            filename = f'diffusion_pytorch_model-{idx:05d}-of-{num_shards:05d}.safetensors'
            save_file(shard, os.path.join(output_dir, filename))
            for key in shard:
                weight_map[key] = filename
        index = {
            'metadata': {'total_size': total_size},
            'weight_map': weight_map,
        }
        with open(os.path.join(output_dir, 'diffusion_pytorch_model.safetensors.index.json'), 'w') as f:
            json.dump(index, f, indent=2, sort_keys=True)

    print(
        f'Converted {comfyui_model_path} -> {output_dir} '
        f'({len(state_dict)} tensors, {dequant_count} dequantized, {split_qkv_count} fused qkv split, '
        f'{len(shards)} shard(s), {total_size / (1024 ** 3):.2f} GiB)'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Convert a ComfyUI MOSS-Image safetensors checkpoint (including CONVROT8 INT8) to diffusers format.')
    parser.add_argument('--comfyui_model_path', required=True, type=str)
    parser.add_argument('--output_dir', required=True, type=str)
    parser.add_argument('--base_repo', type=str, default='OpenMOSS-Team/MOSS-Image-Base')
    parser.add_argument('--comfyui_dir', type=str, default='/home/lucas/Documents/ComfyUI')
    args = parser.parse_args()

    convert_comfyui_to_diffusers_moss(
        comfyui_model_path=args.comfyui_model_path,
        output_dir=args.output_dir,
        base_repo=args.base_repo,
        comfyui_dir=args.comfyui_dir,
    )

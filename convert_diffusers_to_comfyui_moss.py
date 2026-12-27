import argparse
import glob
import os
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from peft import PeftConfig
from peft.utils.other import get_pattern_key
from safetensors.torch import load_file, save_file

# Unlike Krea 2, comfyui's MOSSImage model keeps the exact module names of the diffusers MOSSImageTransformer
# (layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}, text_embedder.*, shared_block_modulation, ...), so nothing is
# renamed: the transformer is only merged into a single file, and the adapters get the `diffusion_model.` prefix.
# comfyui also drops `rope.bands` (a non persistent buffer it recomputes) when loading, so it is kept as is.

# peft LoKrLayer parameters, which comfyui's lokr weight adapter reads under the same names.
LOKR_SUFFIXES = ('lokr_w1', 'lokr_w2', 'lokr_w1_a', 'lokr_w1_b', 'lokr_w2_a', 'lokr_w2_b', 'lokr_t2')

# peft MonarchLayer parameters, loaded by ComfyUI_ExtraAdapters' MonarchAdapter.
MONARCH_SUFFIXES = ('monarch_l1', 'monarch_l2')


def peft_module_path_to_comfyui(module_path):
    """`base_model.model.layers.0.proj.q` -> `diffusion_model.layers.0.proj.q`"""
    if module_path.startswith('base_model.model.'):
        module_path = module_path[len('base_model.model.'):]
    return f'diffusion_model.{module_path}'


def load_diffusers_transformer(path):
    """`path` is a single safetensors file, or a diffusers transformer directory with sharded safetensors."""
    if os.path.isfile(path):
        return load_file(path)
    shards = sorted(glob.glob(os.path.join(path, '*.safetensors')))
    if not shards:
        raise FileNotFoundError(f'no .safetensors file in {path}')
    state_dict = {}
    for shard in shards:
        state_dict.update(load_file(shard))
    return state_dict


def convert_diffusers_to_comfyui_moss(diffusers_sd):
    expected = ('shared_block_modulation.weight', 'layers.0.proj.ffn_up_gate.weight', 'video_embedder.weight')
    missing = [k for k in expected if k not in diffusers_sd]
    assert not missing, f'not a diffusers MOSS-Image transformer, missing keys: {missing}'
    return dict(diffusers_sd)


def convert_peft_lora_to_comfyui_moss(lora_sd, alpha):
    # comfyui's "generic" lora format: diffusion_model.{base model key, no .weight}.{lora_down,lora_up}.weight (+ .alpha)
    # a dora adapter is the same thing plus a per-output-channel magnitude, stored as .dora_scale.
    out = {}
    seen_modules = set()

    for key, value in lora_sd.items():
        if key.endswith('.lora_A.weight'):
            module_path, suffix = key[:-len('.lora_A.weight')], 'lora_down'
        elif key.endswith('.lora_B.weight'):
            module_path, suffix = key[:-len('.lora_B.weight')], 'lora_up'
        elif key.endswith('.lora_magnitude_vector') or key.endswith('.lora_magnitude_vector.weight'):
            # peft <0.20 stored the magnitude in an nn.Linear-like module (.weight suffix), newer versions
            # store it as a bare ParameterDict entry. peft stores it as (out_features,); comfyui broadcasts
            # it against (out_features, in_features).
            module_path = key[:key.rindex('.lora_magnitude_vector')]
            suffix = 'dora_scale'
            value = value.reshape(-1, 1)
        else:
            raise ValueError(f'unexpected peft lora key: {key}')

        comfy_key = peft_module_path_to_comfyui(module_path)
        if suffix == 'dora_scale':
            out[f'{comfy_key}.dora_scale'] = value
        else:
            out[f'{comfy_key}.{suffix}.weight'] = value

        if comfy_key not in seen_modules:
            seen_modules.add(comfy_key)
            out[f'{comfy_key}.alpha'] = torch.tensor(alpha)

    return out


def convert_peft_lokr_to_comfyui_moss(lokr_sd, config):
    # comfyui's lokr format: diffusion_model.{base model key, no .weight}.{lokr_w1,lokr_w2,...} (+ .alpha), the
    # same parameter names as peft. The scaling differs though: peft always scales the delta by alpha / r, while
    # comfyui only scales by alpha / rank when w1 or w2 is decomposed (rank read from the factor's shape), and by
    # 1 otherwise. So the alpha is passed along when there is a decomposed factor, and baked into w1 when not.
    modules = defaultdict(dict)
    for key, value in lokr_sd.items():
        module_path, suffix = key.rsplit('.', 1)
        if suffix not in LOKR_SUFFIXES:
            raise ValueError(f'unexpected peft lokr key: {key}')
        if module_path.startswith('base_model.model.'):
            module_path = module_path[len('base_model.model.'):]
        modules[module_path][suffix] = value

    out = {}
    for module_path, weights in modules.items():
        r = config.rank_pattern.get(get_pattern_key(config.rank_pattern.keys(), module_path), config.r)
        alpha = config.alpha_pattern.get(get_pattern_key(config.alpha_pattern.keys(), module_path), config.alpha)
        comfy_key = peft_module_path_to_comfyui(module_path)

        if 'lokr_w1_a' in weights or 'lokr_w2_a' in weights:
            out[f'{comfy_key}.alpha'] = torch.tensor(alpha)
        else:
            weights['lokr_w1'] = weights['lokr_w1'] * (alpha / r)

        for suffix, value in weights.items():
            out[f'{comfy_key}.{suffix}'] = value

    return out


def convert_peft_monarch_to_comfyui_moss(monarch_sd, config):
    # ComfyUI_ExtraAdapters' monarch format:
    #   diffusion_model.{base model key, no .weight}.{monarch_l1,monarch_l2,monarch_strided} (+ .alpha when alpha is set)
    # b_in, b_out, r, m_in, m_out are inferred directly from the shapes of monarch_l1 (b_in, b_out * r, m_in)
    # and monarch_l2 (b_out, m_out, b_in * r); scaling = 1.0 if alpha is None else alpha / (b_in * r).
    modules = defaultdict(dict)
    for key, value in monarch_sd.items():
        module_path, suffix = key.rsplit('.', 1)
        if suffix not in MONARCH_SUFFIXES:
            raise ValueError(f'unexpected peft monarch key: {key}')
        if module_path.startswith('base_model.model.'):
            module_path = module_path[len('base_model.model.'):]
        modules[module_path][suffix] = value

    out = {}
    strided = bool(getattr(config, 'strided', True))
    alpha = getattr(config, 'alpha', None)

    for module_path, weights in modules.items():
        if 'monarch_l1' not in weights or 'monarch_l2' not in weights:
            raise ValueError(f'incomplete monarch weights for {module_path}: {list(weights.keys())}')

        comfy_key = peft_module_path_to_comfyui(module_path)
        out[f'{comfy_key}.monarch_l1'] = weights['monarch_l1']
        out[f'{comfy_key}.monarch_l2'] = weights['monarch_l2']
        out[f'{comfy_key}.monarch_strided'] = torch.tensor(strided)
        if alpha is not None:
            out[f'{comfy_key}.alpha'] = torch.tensor(float(alpha))

    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--diffusers_model_path', type=str, help='transformer safetensors file or directory of shards; required unless --lora/--dora/--lokr/--monarch is passed')
    parser.add_argument('--comfyui_model_path', required=True, type=str)
    parser.add_argument('--lora', type=str, default=None, help='path to a peft lora adapter directory; if passed, only the lora is converted')
    parser.add_argument('--dora', type=str, default=None, help='same as --lora, but for a peft dora adapter (use_dora=True)')
    parser.add_argument('--lokr', type=str, default=None, help='same as --lora, but for a peft lokr adapter')
    parser.add_argument('--monarch', type=str, default=None, help='same as --lora, but for a peft monarch adapter')
    args = parser.parse_args()

    adapters = [a for a in (args.lora, args.dora, args.lokr, args.monarch) if a is not None]
    if len(adapters) > 1:
        parser.error('--lora, --dora, --lokr and --monarch are mutually exclusive')

    adapter = adapters[0] if adapters else None
    if adapter is not None:
        adapter_path = adapter if os.path.isdir(adapter) else snapshot_download(adapter)
        adapter_config = PeftConfig.from_pretrained(adapter_path)
        adapter_sd = load_file(os.path.join(adapter_path, 'adapter_model.safetensors'))
        if args.dora is not None and not any('.lora_magnitude_vector' in k for k in adapter_sd):
            parser.error(f'{adapter} has no dora magnitude vectors; it looks like a plain lora, use --lora')
        if args.lokr is not None:
            if adapter_config.peft_type != 'LOKR':
                parser.error(f'{adapter} is a {adapter_config.peft_type} adapter, not a lokr one')
            comfyui_sd = convert_peft_lokr_to_comfyui_moss(adapter_sd, adapter_config)
        elif args.monarch is not None:
            if adapter_config.peft_type != 'MONARCH':
                parser.error(f'{adapter} is a {adapter_config.peft_type} adapter, not a monarch one')
            comfyui_sd = convert_peft_monarch_to_comfyui_moss(adapter_sd, adapter_config)
        else:
            comfyui_sd = convert_peft_lora_to_comfyui_moss(adapter_sd, adapter_config.lora_alpha)
    else:
        if args.diffusers_model_path is None:
            parser.error('--diffusers_model_path is required unless --lora/--dora/--lokr/--monarch is passed')
        comfyui_sd = convert_diffusers_to_comfyui_moss(load_diffusers_transformer(args.diffusers_model_path))

    save_file(comfyui_sd, args.comfyui_model_path)

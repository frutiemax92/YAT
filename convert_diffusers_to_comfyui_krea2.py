import argparse
import os
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from peft import PeftConfig
from peft.utils.other import get_pattern_key
from safetensors.torch import load_file, save_file

# 1:1 renames for keys that appear once at the top level (no block index, no reshape).
TOP_LEVEL_RENAME = {
    'img_in.weight': 'first.weight',
    'img_in.bias': 'first.bias',
    'time_embed.linear_1.weight': 'tmlp.0.weight',
    'time_embed.linear_1.bias': 'tmlp.0.bias',
    'time_embed.linear_2.weight': 'tmlp.2.weight',
    'time_embed.linear_2.bias': 'tmlp.2.bias',
    'time_mod_proj.weight': 'tproj.1.weight',
    'time_mod_proj.bias': 'tproj.1.bias',
    'txt_in.norm.weight': 'txtmlp.0.scale',
    'txt_in.linear_1.weight': 'txtmlp.1.weight',
    'txt_in.linear_1.bias': 'txtmlp.1.bias',
    'txt_in.linear_2.weight': 'txtmlp.3.weight',
    'txt_in.linear_2.bias': 'txtmlp.3.bias',
    'text_fusion.projector.weight': 'txtfusion.projector.weight',
    'final_layer.norm.weight': 'last.norm.scale',
    'final_layer.linear.weight': 'last.linear.weight',
    'final_layer.linear.bias': 'last.linear.bias',
    # (2, hidden_size) in both formats, no reshape needed.
    'final_layer.scale_shift_table': 'last.modulation.lin',
}

# Krea2Attention (diffusers) -> Attention (comfyui), reused by both the text-fusion blocks and the main blocks.
ATTN_RENAME = {
    'attn.to_q.weight': 'attn.wq.weight',
    'attn.to_k.weight': 'attn.wk.weight',
    'attn.to_v.weight': 'attn.wv.weight',
    'attn.to_gate.weight': 'attn.gate.weight',
    'attn.norm_q.weight': 'attn.qknorm.qnorm.scale',
    'attn.norm_k.weight': 'attn.qknorm.knorm.scale',
    'attn.to_out.0.weight': 'attn.wo.weight',
}

# Krea2SwiGLU (diffusers, ff.*) -> SwiGLU (comfyui, mlp.*): same submodule names, just a prefix change.
FF_RENAME = {
    'ff.gate.weight': 'mlp.gate.weight',
    'ff.up.weight': 'mlp.up.weight',
    'ff.down.weight': 'mlp.down.weight',
}

# Krea2TextFusionBlock (diffusers) -> TextFusionBlock (comfyui): also used for the main transformer blocks below.
NORM_RENAME = {
    'norm1.weight': 'prenorm.scale',
    'norm2.weight': 'postnorm.scale',
}

# Module-path renames (no .weight/.bias suffix), for renaming peft lora target module names.
# Only covers modules peft can actually target (nn.Linear), so norms (not Linear) are omitted.
MODULE_RENAME = {
    'transformer_blocks': 'blocks',
    'text_fusion.layerwise_blocks': 'txtfusion.layerwise_blocks',
    'text_fusion.refiner_blocks': 'txtfusion.refiner_blocks',
    'text_fusion.projector': 'txtfusion.projector',
    'img_in': 'first',
    'time_embed.linear_1': 'tmlp.0',
    'time_embed.linear_2': 'tmlp.2',
    'time_mod_proj': 'tproj.1',
    'txt_in.linear_1': 'txtmlp.1',
    'txt_in.linear_2': 'txtmlp.3',
    'final_layer.linear': 'last.linear',
    'attn.to_q': 'attn.wq',
    'attn.to_k': 'attn.wk',
    'attn.to_v': 'attn.wv',
    'attn.to_gate': 'attn.gate',
    'attn.to_out.0': 'attn.wo',
    'ff.gate': 'mlp.gate',
    'ff.up': 'mlp.up',
    'ff.down': 'mlp.down',
}


# peft LoKrLayer parameters, which comfyui's lokr weight adapter reads under the same names.
LOKR_SUFFIXES = ('lokr_w1', 'lokr_w2', 'lokr_w1_a', 'lokr_w1_b', 'lokr_w2_a', 'lokr_w2_b', 'lokr_t2')

# peft MonarchLayer parameters, loaded by ComfyUI_ExtraAdapters' MonarchAdapter.
MONARCH_SUFFIXES = ('monarch_l1', 'monarch_l2')


def peft_module_path_to_comfyui(module_path):
    """`base_model.model.transformer_blocks.0.attn.to_q` -> `diffusion_model.blocks.0.attn.wq`"""
    if module_path.startswith('base_model.model.'):
        module_path = module_path[len('base_model.model.'):]
    for src, dst in MODULE_RENAME.items():
        module_path = module_path.replace(src, dst)
    return f'diffusion_model.{module_path}'


def group_by_block(state_dict, prefix):
    """Pop every `{prefix}.{block_index}.{rest}` key out of `state_dict`, grouped by block index."""
    grouped = defaultdict(dict)
    full_prefix = prefix + '.'
    for key in list(state_dict.keys()):
        if not key.startswith(full_prefix):
            continue
        block_index, rest = key[len(full_prefix):].split('.', 1)
        grouped[block_index][rest] = state_dict.pop(key)
    return grouped


def convert_diffusers_to_comfyui_krea2(diffusers_sd):
    state_dict = dict(diffusers_sd)
    out = {}

    for src, dst in TOP_LEVEL_RENAME.items():
        out[dst] = state_dict.pop(src)

    # transformer_blocks.{i}.* -> blocks.{i}.*
    for block_index, block in group_by_block(state_dict, 'transformer_blocks').items():
        base = f'blocks.{block_index}'
        # (6, hidden_size) -> (6 * hidden_size,): DoubleSharedModulation stores the same 6 rows flattened.
        out[f'{base}.mod.lin'] = block.pop('scale_shift_table').reshape(-1)
        for src, dst in {**NORM_RENAME, **ATTN_RENAME, **FF_RENAME}.items():
            out[f'{base}.{dst}'] = block.pop(src)
        assert len(block) == 0, f'unmapped keys in transformer_blocks.{block_index}: {list(block.keys())}'

    # text_fusion.{layerwise,refiner}_blocks.{i}.* -> txtfusion.{layerwise,refiner}_blocks.{i}.*
    for stage in ('layerwise_blocks', 'refiner_blocks'):
        for block_index, block in group_by_block(state_dict, f'text_fusion.{stage}').items():
            base = f'txtfusion.{stage}.{block_index}'
            for src, dst in {**NORM_RENAME, **ATTN_RENAME, **FF_RENAME}.items():
                out[f'{base}.{dst}'] = block.pop(src)
            assert len(block) == 0, f'unmapped keys in text_fusion.{stage}.{block_index}: {list(block.keys())}'

    assert len(state_dict) == 0, f'unmapped top-level keys: {list(state_dict.keys())}'
    return out


def convert_peft_lora_to_comfyui_krea2(lora_sd, alpha):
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


def convert_peft_lokr_to_comfyui_krea2(lokr_sd, config):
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


def convert_peft_monarch_to_comfyui_krea2(monarch_sd, config):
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
    parser.add_argument('--diffusers_model_path', type=str, help='required unless --lora/--dora/--lokr/--monarch is passed')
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
            comfyui_sd = convert_peft_lokr_to_comfyui_krea2(adapter_sd, adapter_config)
        elif args.monarch is not None:
            if adapter_config.peft_type != 'MONARCH':
                parser.error(f'{adapter} is a {adapter_config.peft_type} adapter, not a monarch one')
            comfyui_sd = convert_peft_monarch_to_comfyui_krea2(adapter_sd, adapter_config)
        else:
            comfyui_sd = convert_peft_lora_to_comfyui_krea2(adapter_sd, adapter_config.lora_alpha)
    else:
        if args.diffusers_model_path is None:
            parser.error('--diffusers_model_path is required unless --lora/--dora/--lokr/--monarch is passed')
        diffusers_sd = load_file(args.diffusers_model_path)
        comfyui_sd = convert_diffusers_to_comfyui_krea2(diffusers_sd)

    save_file(comfyui_sd, args.comfyui_model_path)

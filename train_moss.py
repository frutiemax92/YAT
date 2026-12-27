import argparse
import random
import torch
import torch.nn.functional as F
import tqdm
from torchvision.transforms import PILToTensor
from diffusers import AutoencoderKLFlux2, BitsAndBytesConfig
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig as TransformersBitsAndBytesConfig
from diffusers.training_utils import compute_density_for_timestep_sampling
from diffusers.utils.torch_utils import randn_tensor
from diffusers.utils.dynamic_modules_utils import get_class_from_dynamic_module
from common.training_parameters_reader import TrainingParameters
from common.trainer import Model
from common.precompute import precomputed_prompts_available
from common.features_extractor import FeaturesExtractor

# MOSS-Image ships its transformer, scheduler and pipeline as remote code in the model repo
CUSTOM_PIPELINE = 'pipeline_moss_image'

# The remote transformer casts the activations of the text projection to `text_embedder.proj.weight.dtype`,
# which is uint8 on a bnb 4 bit layer, so these linears stay in bf16 along with the small embedders and
# the head. Everything inside the blocks is quantized: with the cpu offload, a bf16 linear would have its
# weight sent back to the cpu by the offload hook while the autograd graph still needs it for the backward.
SKIP_4BIT_MODULES = [
    'video_embedder',
    'text_embedder.proj',
    'time_embedding',
    'shared_block_modulation',
    'video_head_modulation',
    'final_linear_video',
]


@torch.compile(dynamic=True)
def _fused_situ(hidden, gate):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


@torch.compile(dynamic=True)
def _fused_rotate(x, sin_full, cos_full):
    a, b = x.chunk(2, -1)
    return x * cos_full + torch.cat((-b, a), -1) * sin_full


@torch.compile(dynamic=True)
def _fused_adaln(normed, scale, shift, dtype: torch.dtype):
    return (normed * (1.0 + scale[:, None]) + shift[:, None]).to(dtype)


@torch.compile(dynamic=True)
def _fused_residual_gate(x, out, gate):
    return x + out * gate[:, None]


_ROPE_CACHE = {}


def _unpack_rope(rope):
    """Expand (1, S, head_dim) rope into (sin_full, cos_full) once per forward instead of 84x."""
    key = (rope.device, rope.data_ptr(), rope.shape, rope.dtype)
    cached = _ROPE_CACHE.get(rope.device)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2]
    sin, cos = rope.chunk(2, -1)
    sin_full = torch.cat((sin, sin), -1).unsqueeze(-2).contiguous()
    cos_full = torch.cat((cos, cos), -1).unsqueeze(-2).contiguous()
    # Keep a reference to `rope` so its data_ptr cannot be reused while cached
    _ROPE_CACHE[rope.device] = (key, sin_full, cos_full, rope)
    return sin_full, cos_full


def _fast_attention(q, k, v, rope, heads):
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    sin_full, cos_full = _unpack_rope(rope)
    q = _fused_rotate(q.reshape(shape), sin_full, cos_full).transpose(1, 2)
    k = _fused_rotate(k.reshape(shape), sin_full, cos_full).transpose(1, 2)
    v = v.reshape(shape).transpose(1, 2)
    return F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v).transpose(1, 2).flatten(2)


def _optimize_rmsnorm(module):
    """Replace MOSS's unfused _RMSNorm.forward with PyTorch's fused F.rms_norm kernel."""
    for sub in module.modules():
        if type(sub).__name__ == '_RMSNorm':
            def _fast_rmsnorm_forward(self, x):
                w = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
                return F.rms_norm(x, (x.shape[-1],), w, 1e-6)
            type(sub).forward = _fast_rmsnorm_forward
            break


def enable_block_checkpointing(blocks, use_reentrant, checkpoint_predicate=None):
    """Gradient checkpointing + fused ops for the main blocks of MOSSImageTransformer.

    The remote model has no gradient checkpointing support of its own, and its block cannot run with a
    quantized query projection, so the block's forward is replaced too. The call of the block is what
    gets checkpointed, `__call__` and not `forward`, so that the hooks of the cpu offload fire again
    when the backward replays the block.
    """
    base_cls = type(blocks[0])

    class FastBlock(base_cls):
        def forward(self, x, rope, modulation):
            # the original reads the dtype of the activations from the weight of the query projection,
            # which is uint8 once it is quantized: take it from the activations instead
            shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
            dtype = x.dtype
            y = _fused_adaln(self.norm1(x), scale_a, shift_a, dtype)
            q = self.q_norm(self.proj['q'](y).unflatten(-1, (self.heads, -1))).flatten(2)
            k = self.k_norm(self.proj['k'](y).unflatten(-1, (self.heads, -1))).flatten(2)
            x = _fused_residual_gate(x, self.proj['o'](_fast_attention(q, k, self.proj['v'](y), rope, self.heads)), gate_a)
            y = _fused_adaln(self.norm2(x), scale_f, shift_f, dtype)
            hidden, gate = self.proj['ffn_up_gate'](y).chunk(2, -1)
            return _fused_residual_gate(x, self.proj['ffn_down'](_fused_situ(hidden, gate)), gate_f)

    class CheckpointedBlock(FastBlock):
        def __call__(self, x, *args):
            if not torch.is_grad_enabled():
                return super().__call__(x, *args)
            # the reentrant variant needs an input that requires grad, or nothing downstream of the block
            # does either: the activations come out of frozen embedders when only an adapter trains
            if use_reentrant and not x.requires_grad:
                x.requires_grad_(True)
            return torch.utils.checkpoint.checkpoint(super().__call__, x, *args, use_reentrant=use_reentrant)

    for idx, block in enumerate(blocks):
        should_ckpt = True if checkpoint_predicate is None else checkpoint_predicate(idx)
        block.__class__ = CheckpointedBlock if should_ckpt else FastBlock


def compute_anchor_weights(sigmas, anchor_cfg):
    """Per-sample (data_weight, anchor_weight) for low-sigma base-model anchoring.

    `sigmas` is a 1D or broadcastable tensor of noise levels in [0, 1]. Below `sigma_threshold` the
    anchor weight smoothly ramps from 0 to `weight` over `transition_width` (cubic smoothstep) while
    the dataset loss weight ramps down from 1 to `data_weight_floor`. Above the ramp, `anchor_weight`
    is identically 0 so the base-model forward pass can be skipped.
    """
    sigmas_1d = sigmas.reshape(-1).float()
    threshold = anchor_cfg['sigma_threshold']
    width = anchor_cfg['transition_width']
    if width <= 0.0:
        alpha = (sigmas_1d < threshold).to(sigmas_1d.dtype)
    else:
        high = threshold + 0.5 * width
        t = ((high - sigmas_1d) / width).clamp(0.0, 1.0)
        alpha = t * t * (3.0 - 2.0 * t)
    data_weight = 1.0 - (1.0 - anchor_cfg['data_weight_floor']) * alpha
    anchor_weight = anchor_cfg['weight'] * alpha
    return data_weight, anchor_weight


class MossImageModel(Model):
    def __init__(self, params : TrainingParameters):
        super().__init__(params)

        # a previous precompute pass left every embedding the training and the validation need on
        # disk, so the Qwen3.5 text encoder is dead weight: several gigabytes never loaded at all
        self.skip_text_encoder = precomputed_prompts_available(params, self.accelerator.process_index,
                                                               self.accelerator.num_processes)
        if self.skip_text_encoder:
            print('using the precomputed prompt embeddings, the text encoder is not loaded')

        device = f"cuda:{self.accelerator.process_index}"

        # bnb 4bit for the transformer. Gated on lora_base_model_4bit, NOT use_adamw_8bit (that flag only
        # controls the optimizer choice). bnb only quantizes when the weights reach the gpu, so a 4 bit
        # transformer is loaded there (a quarter of the size). The bf16 one is loaded on the cpu when it
        # is going to be offloaded, it is too big to be put whole on the gpu anyway.
        transformer_quant_config = None
        transformer_device = device
        if params.lora_base_model_4bit:
            transformer_quant_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type='nf4', llm_int8_skip_modules=SKIP_4BIT_MODULES)
        elif params.offload_to_cpu:
            transformer_device = 'cpu'

        # DiffusionPipeline.from_pretrained refuses a component whose class comes from remote code (it tries to
        # import its module by name), so the pipeline is put together from its parts
        def remote_class(name):
            return get_class_from_dynamic_module(params.pretrained_pipe_path, f'{CUSTOM_PIPELINE}.py',
                                                 class_name=name, trust_remote_code=True)

        transformer_class = remote_class('MOSSImageTransformer')
        transformer_kwargs = dict(subfolder='transformer') if params.pretrained_model_path is None else {}
        transformer = transformer_class.from_pretrained(
            params.pretrained_model_path or params.pretrained_pipe_path,
            quantization_config=transformer_quant_config,
            torch_dtype=torch.bfloat16,
            device_map=transformer_device,
            **transformer_kwargs)

        text_encoder = tokenizer = None
        if not self.skip_text_encoder:
            tokenizer = AutoTokenizer.from_pretrained(params.pretrained_pipe_path, subfolder='tokenizer')
            text_encoder_quant_config = TransformersBitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16,
            ) if (params.lora_base_model_4bit or params.text_encoder_4bit) else None
            text_encoder = AutoModel.from_pretrained(
                params.pretrained_pipe_path,
                subfolder='text_encoder',
                quantization_config=text_encoder_quant_config,
                dtype=torch.bfloat16,
                device_map=device).eval()

        # the vae stays in float32 like the reference pipeline: its batch norm statistics are the
        # normalization of the latents and don't survive bf16
        vae = AutoencoderKLFlux2.from_pretrained(params.pretrained_pipe_path, subfolder='vae',
                                                 torch_dtype=torch.float32)

        # the scheduler takes the training timesteps of the model: 1000 evenly spaced sigmas, the
        # shift of 5 only applies when sampling
        scheduler = remote_class('MOSSImageScheduler').from_pretrained(params.pretrained_pipe_path,
                                                                       subfolder='scheduler')
        self.pipe = remote_class('MOSSImagePipeline')(
            transformer=transformer, scheduler=scheduler, text_encoder=text_encoder, tokenizer=tokenizer, vae=vae)
        self.scheduler = self.pipe.scheduler
        if self.scheduler.timesteps[0].item() != 1000 or self.scheduler.timesteps[-1].item() != 1:
            raise ValueError('the scheduler is expected to hold the 1000 unshifted training timesteps, '
                             f'got {self.scheduler.timesteps[:3].tolist()}')

        # the validation samples through this scheduler, and set_timesteps replaces its timesteps by the ones
        # of the sampling: the training keeps its own copy of the 1000 it draws from
        self.train_timesteps = self.scheduler.timesteps.clone().cpu()

        self.pipe.vae.train(False)

        # the flux 2 vae normalizes its patchified latents with the statistics of its batch norm
        vae = self.pipe.vae
        self.latents_bn_mean = vae.bn.running_mean.view(1, -1, 1, 1).float().to(device)
        self.latents_bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1).float() + vae.config.batch_norm_eps).to(device)
        if self.pipe.text_encoder != None:
            self.pipe.text_encoder.train(False)

        # the chat template of the prompt is part of the tokens, so this is a little above the caption length
        self.max_sequence_length = 4096

        # the vae downsamples 8x and the latents are patchified 2x2 into 128 channels, so the
        # transformer works on a grid 16x smaller than the image
        self.latent_patch_size = 2

        total_vram_gb = torch.cuda.get_device_properties(self.accelerator.process_index).total_memory / (1024 ** 3)
        self._use_vae_tiling = not (
            not params.offload_to_cpu
            and params.lora_base_model_4bit
            and int(params.vae_max_batch_size or 1) == 1
            and total_vram_gb >= 11.0
        )
        self._vae_tiling_configured = False

        self.model = self.pipe.transformer
        _optimize_rmsnorm(self.model)
        if params.offload_to_cpu:
            # bitsandbytes keeps the dequantization input of every 4 bit layer on the autograd context. With
            # the non reentrant checkpointing the forward builds a graph anyway, so each offloaded block's
            # copy would stay on the gpu until the backward: the whole model, streamed in for nothing. The
            # reentrant variant runs the forward without a graph and rebuilds one block at a time in the backward.
            enable_block_checkpointing(self.model.layers, use_reentrant=True)
        else:
            # Leave 1/3 of blocks uncheckpointed only when plenty of VRAM headroom exists (>=20 GB);
            # on 12 GB GPUs, checkpointing all blocks keeps peak VRAM ~6.5-7 GB with safe margin for long captions.
            if params.lora_base_model_4bit and int(params.batch_size) == 1 and total_vram_gb >= 20.0:
                predicate = lambda idx: (idx % 3) != 0
            else:
                predicate = None
            enable_block_checkpointing(self.model.layers, use_reentrant=False, checkpoint_predicate=predicate)

    def initialize(self):
        super().initialize()
        self.pipe.transformer = self.accelerator.unwrap_model(self.model)
        if self.params.base_model_anchor is not None and not hasattr(self.pipe.transformer, 'disable_adapter'):
            raise ValueError('base_model_anchor requires a PEFT adapter (with disable_adapter)')

    def format_embeddings(self, embeds):
        pass

    @staticmethod
    def patchify_latents(latents):
        # (B, 32, H, W) -> (B, 128, H/2, W/2), the inverse of what the pipeline does before decoding
        b, c, h, w = latents.shape
        latents = latents.reshape(b, c, h // 2, 2, w // 2, 2)
        return latents.permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)

    def extract_latents(self, images):
        vae = self.pipe.vae
        if vae.device != self.accelerator.device:
            vae.to(device=self.accelerator.device)

        if not self._vae_tiling_configured:
            if self._use_vae_tiling:
                # the 1024px encoder activations don't fit next to an unquantized/offloaded model on the gpu.
                # The default tile of this vae is 1024px, which never tiles a 1024px image, so use smaller ones
                vae.enable_tiling()
                vae.tile_sample_min_size = 512
                vae.tile_latent_min_size = 512 // 8
            else:
                vae.disable_tiling()
            self._vae_tiling_configured = True

        # the weights stay in float32, only the convolutions of the encoder run in bf16
        with torch.autocast('cuda', dtype=torch.bfloat16):
            latents = vae.encode(images.to(device=self.accelerator.device, dtype=vae.dtype, non_blocking=True)).latent_dist.mode()
        latents = latents.float()
        latents = self.patchify_latents(latents)
        return ((latents - self.latents_bn_mean) / self.latents_bn_std).to(torch.bfloat16)

    def extract_embeddings(self, captions):
        # move text_encoder to cuda if not already done
        self.pipe.text_encoder.to(device=self.accelerator.device)
        hidden_states, attention_mask = self.pipe.encode_prompt(captions, self.max_sequence_length)

        # only save embeddings where the mask is not zero
        return [hidden_states[idx][attention_mask[idx]] for idx in range(len(hidden_states))]

    def enable_efficient_attention(self):
        pass

    def encode_validation_prompts(self):
        # the same calls validate() makes, so the precompute pass can memoize them and free the
        # text encoder before the training starts. This matters a lot here: the Qwen3.5 text
        # encoder is several gigabytes that would otherwise sit next to the transformer.
        # when it was never loaded, these all come back from the memoized embeddings
        if self.pipe.text_encoder != None:
            self.pipe.text_encoder.to(device=self.accelerator.device)
        self.pipe.encode_prompt(prompt='')
        for prompt in self.params.validation_prompts:
            self.pipe.encode_prompt(prompt=prompt)
        return True

    def validate(self):
        params = self.params
        text_encoder = self.pipe.text_encoder
        transformer = self.pipe.transformer

        pil_to_tensor = PILToTensor()
        idx = 0
        generator = torch.Generator(device=self.accelerator.device).manual_seed(42)
        embeds = []

        text_encoder = text_encoder.to(device=self.accelerator.device)
        self.pipe.text_encoder = text_encoder
        negative_prompt_embeds, negative_prompt_embeds_mask = self.pipe.encode_prompt(prompt='')

        for prompt in tqdm.tqdm(params.validation_prompts, desc='Generating validation embeddings'):
            prompt_embeds, prompt_embeds_mask = self.pipe.encode_prompt(prompt=prompt)
            embeds.append((prompt_embeds, prompt_embeds_mask))

        self.pipe.text_encoder = None
        self.pipe.transformer = self.accelerator.unwrap_model(transformer)

        # the offloaded blocks are all put on the gpu for the sampling, the weights stream otherwise
        with self.gpu_resident():
            for embed in tqdm.tqdm(embeds, desc='Generating validation images'):
                prompt_embeds, prompt_embeds_mask = embed
                image = self.pipe(
                    prompt_embeds=prompt_embeds,
                    prompt_attention_mask=prompt_embeds_mask,
                    negative_prompt_embeds=negative_prompt_embeds,
                    negative_prompt_attention_mask=negative_prompt_embeds_mask,
                    guidance_scale=3.0,
                    uncond_skip_layers=[22],
                    num_inference_steps=28,
                    generator=generator,
                    width=512,
                    height=512,
                ).images[0]
                self.logger.add_image(f'validation/{idx}/{params.validation_prompts[idx]}', pil_to_tensor(image), self.global_step)
                idx = idx + 1

        self.pipe.text_encoder = text_encoder
        self.pipe.transformer = transformer

    def optimize(self, ratio, latents, embeddings, repa_tokens, generator: torch.Generator = None):
        params = self.params
        batch_size = params.batch_size
        device = self.accelerator.device

        # the transformer drops the padded tokens of each sample itself, so the batch is only padded to
        # its longest caption and the mask tells where the text stops
        if len(embeddings) == 1:
            emb = embeddings[0][:self.max_sequence_length]
            prompt_embeds = emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16, non_blocking=True)
            encoder_attention_mask = None
        else:
            max_sequence_length = min(self.max_sequence_length, max(emb.shape[0] for emb in embeddings))
            padded_embeds = []
            masks = []
            for emb in embeddings:
                emb = emb[:max_sequence_length]
                padded_embeds.append(torch.nn.functional.pad(emb, pad=(0, 0, 0, max_sequence_length - emb.shape[0])))
                mask = torch.zeros(max_sequence_length, dtype=torch.bool)
                mask[:emb.shape[0]] = True
                masks.append(mask)

            encoder_attention_mask = torch.stack(masks).to(device=device, non_blocking=True)
            prompt_embeds = torch.stack(padded_embeds).to(device=device, dtype=torch.bfloat16, non_blocking=True)

        # the pipeline samples its noise and integrates in float32, so the noising is done there too
        latents = latents.to(device=device, dtype=torch.float32)
        noise = randn_tensor(latents.shape, device=device, dtype=torch.float32, generator=generator)

        if len(self.timesteps) != 0:
            indices = torch.tensor([random.choice(self.timesteps) for _ in range(batch_size)])
        else:
            u = compute_density_for_timestep_sampling(
                'logit_normal',
                batch_size,
                logit_mean=0,
                logit_std=1.0,
                mode_scale=1.29,
                generator=generator)
            indices = (u * len(self.train_timesteps)).long().clamp(max=len(self.train_timesteps) - 1)
        timesteps = self.train_timesteps[indices].to(device)

        # flow matching with sigma = t / 1000: sigma 1 is the pure noise, the transformer is
        # given the timestep on that 0 to 1000 scale, like the scheduler hands it to the pipeline
        sigmas = (timesteps.float() / len(self.train_timesteps)).view(-1, 1, 1, 1)
        noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise
        target = noise - latents

        noise_pred = self.model(
            hidden_states=noisy_model_input.to(torch.bfloat16),
            timestep=timesteps.float(),
            encoder_hidden_states=prompt_embeds,
            encoder_attention_mask=encoder_attention_mask,
        ).sample

        anchor_cfg = params.base_model_anchor
        if anchor_cfg is None:
            return torch.nn.functional.mse_loss(noise_pred.float(), target)

        data_weight, anchor_weight = compute_anchor_weights(sigmas, anchor_cfg)
        pred_f32 = noise_pred.float()
        per_sample_data_loss = (pred_f32 - target).pow(2).mean(dim=(1, 2, 3))
        total_loss = data_weight * per_sample_data_loss

        if anchor_weight.max().item() > 0.0:
            unwrapped = self.accelerator.unwrap_model(self.model)
            with torch.no_grad(), unwrapped.disable_adapter():
                base_pred = unwrapped(
                    hidden_states=noisy_model_input.to(torch.bfloat16),
                    timestep=timesteps.float(),
                    encoder_hidden_states=prompt_embeds,
                    encoder_attention_mask=encoder_attention_mask,
                ).sample.float()
            per_sample_anchor_loss = (pred_f32 - base_pred).pow(2).mean(dim=(1, 2, 3))
            total_loss = total_loss + anchor_weight * per_sample_anchor_loss

        return total_loss.mean()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=str)
    args = parser.parse_args()

    params = TrainingParameters()
    params.read_yaml(args.config)

    trainer = MossImageModel(params)
    if params.extract_features:
        trainer.pipe.transformer.cpu()
        trainer.pipe.vae.to(trainer.accelerator.device)
        trainer.pipe.text_encoder.to(trainer.accelerator.device)
        features_extractor = FeaturesExtractor(trainer, params)
        features_extractor.run()
    else:
        trainer.run()

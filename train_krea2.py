import argparse
from diffusers.pipelines.pixart_alpha.pipeline_pixart_alpha import ASPECT_RATIO_512_BIN, ASPECT_RATIO_1024_BIN
from diffusers import Krea2Transformer2DModel, Krea2Pipeline, FlowMatchEulerDiscreteScheduler, BitsAndBytesConfig
from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.transformers.transformer_krea2 import (
    Krea2Attention,
    Krea2AttnProcessor,
    Krea2RMSNorm,
    Krea2SwiGLU,
    Krea2TransformerBlock,
)
from diffusers.training_utils import compute_density_for_timestep_sampling
import torch
import torch.nn.functional as F
import tqdm
from torchvision.transforms import PILToTensor
from diffusers.utils.torch_utils import randn_tensor
from common.training_parameters_reader import TrainingParameters
from common.trainer import Model
from common.precompute import precomputed_prompts_available
from common.features_extractor import FeaturesExtractor
from common import lw_controlnet
from diffusers.quantizers import PipelineQuantizationConfig


@torch.compile(dynamic=True)
def _fused_silu_mul(gate, up):
    return F.silu(gate) * up


@torch.compile(dynamic=True)
def _fused_sigmoid_mul(hidden_states, gate):
    return hidden_states * torch.sigmoid(gate)


@torch.compile(dynamic=True)
def _fused_adaln_rmsnorm(x, norm_weight, eps: float, scale, shift):
    w = (norm_weight + 1.0).to(x.dtype)
    normed = F.rms_norm(x, (x.shape[-1],), weight=w, eps=eps)
    return (1.0 + scale) * normed + shift


@torch.compile(dynamic=True)
def _fused_residual_gate(x, gate, out):
    return x + gate * out


@torch.compile(dynamic=True)
def _fused_apply_rotary_emb(x, freqs_cos, freqs_sin):
    return apply_rotary_emb(x, (freqs_cos, freqs_sin), sequence_dim=1)


class _FastKrea2AttnProcessor(Krea2AttnProcessor):
    """Uses native FlashAttention + enable_gqa when no padding mask is needed, avoiding repeat_interleave."""

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = attn.to_gate(hidden_states)

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if image_rotary_emb is not None:
            freqs_cos, freqs_sin = image_rotary_emb
            query = _fused_apply_rotary_emb(query, freqs_cos, freqs_sin)
            key = _fused_apply_rotary_emb(key, freqs_cos, freqs_sin)

        q = query.transpose(1, 2)
        k = key.transpose(1, 2)
        v = value.transpose(1, 2)
        num_kv_groups = attn.num_heads // attn.num_kv_heads

        if attention_mask is None:
            hidden_states = F.scaled_dot_product_attention(
                q, k, v, enable_gqa=(num_kv_groups > 1)
            ).transpose(1, 2)
        else:
            if num_kv_groups > 1:
                k = k.repeat_interleave(num_kv_groups, dim=1)
                v = v.repeat_interleave(num_kv_groups, dim=1)
            hidden_states = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask
            ).transpose(1, 2)

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = _fused_sigmoid_mul(hidden_states, gate)
        return attn.to_out[0](hidden_states)


def _optimize_krea2_transformer(transformer):
    """Patch Krea2RMSNorm, Krea2Attention, and Krea2SwiGLU with fused/fast paths."""
    if not getattr(Krea2RMSNorm.forward, '_krea2_opt', False):
        def _fast_rmsnorm_forward(self, hidden_states):
            weight = (self.weight + 1.0).to(hidden_states.dtype)
            return F.rms_norm(hidden_states, (self.dim,), weight=weight, eps=self.eps)
        _fast_rmsnorm_forward._krea2_opt = True
        Krea2RMSNorm.forward = _fast_rmsnorm_forward

    if not getattr(Krea2SwiGLU.forward, '_krea2_opt', False):
        def _fast_swiglu_forward(self, hidden_states):
            return self.down(_fused_silu_mul(self.gate(hidden_states), self.up(hidden_states)))
        _fast_swiglu_forward._krea2_opt = True
        Krea2SwiGLU.forward = _fast_swiglu_forward

    if not getattr(Krea2Attention.forward, '_krea2_opt', False):
        orig_attn_forward = Krea2Attention.forward
        def _fast_attn_forward(self, hidden_states, attention_mask=None, image_rotary_emb=None, **kwargs):
            if not kwargs:
                return self.processor(self, hidden_states, attention_mask, image_rotary_emb)
            return orig_attn_forward(self, hidden_states, attention_mask, image_rotary_emb, **kwargs)
        _fast_attn_forward._krea2_opt = True
        Krea2Attention.forward = _fast_attn_forward

    if not getattr(Krea2TransformerBlock.forward, '_krea2_opt', False):
        def _fast_block_forward(self, hidden_states, temb, image_rotary_emb, attention_mask=None):
            modulation = temb.unflatten(-1, (6, -1)) + self.scale_shift_table
            prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)

            normed = _fused_adaln_rmsnorm(hidden_states, self.norm1.weight, self.norm1.eps, prescale, preshift)
            attn_out = self.attn(normed, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
            hidden_states = _fused_residual_gate(hidden_states, pregate, attn_out)

            normed = _fused_adaln_rmsnorm(hidden_states, self.norm2.weight, self.norm2.eps, postscale, postshift)
            ff_out = self.ff(normed)
            return _fused_residual_gate(hidden_states, postgate, ff_out)
        _fast_block_forward._krea2_opt = True
        Krea2TransformerBlock.forward = _fast_block_forward

    processor = _FastKrea2AttnProcessor()
    for module in transformer.modules():
        if isinstance(module, Krea2Attention):
            module.processor = processor

class Krea2Model(Model):
    def __init__(self, params : TrainingParameters):
        super().__init__(params)

        # a previous precompute pass left every embedding the training and the validation need on
        # disk, so the Qwen3-VL text encoder is dead weight: several gigabytes never loaded at all
        self.skip_text_encoder = precomputed_prompts_available(params, self.accelerator.process_index,
                                                               self.accelerator.num_processes)
        if self.skip_text_encoder:
            print('using the precomputed prompt embeddings, the text encoder is not loaded')
        text_encoder_kwargs = {'text_encoder': None} if self.skip_text_encoder else {}

        # bnb 4bit for the (huge, resident every step since compute_features runs it live) Qwen3-VL text encoder.
        # Gated on lora_base_model_4bit, NOT use_adamw_8bit (that flag only controls the optimizer choice).
        pipeline_quant_config = PipelineQuantizationConfig(
            quant_backend="bitsandbytes_4bit",
            quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4", "bnb_4bit_compute_dtype": torch.bfloat16},
            components_to_quantize=["text_encoder"],
        ) if (params.lora_base_model_4bit or params.text_encoder_4bit) and not self.skip_text_encoder else None

        # separate bnb config for the transformer: PipelineQuantizationConfig only quantizes components the
        # pipe itself instantiates from the checkpoint, so a transformer passed in pre-built (pretrained_model_path
        # branch) or loaded standalone (subfolder branch below) needs its own quantization_config to actually shrink.
        # bnb only quantizes when the weights reach the gpu, so a 4 bit transformer is loaded there (a
        # quarter of the size) and its packed weights are streamed from the cpu afterwards. The bf16 one is
        # loaded on the cpu, where it is too big to be put whole on the gpu anyway.
        offload_on_cpu = params.offload_to_cpu and not params.lora_base_model_4bit
        transformer_device = 'cpu' if offload_on_cpu else f"cuda:{self.accelerator.process_index}"

        transformer_quant_config = None
        if params.lora_base_model_4bit:
            transformer_quant_config = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type='nf4'
            )

        if params.pretrained_model_path != None:
            transformer = Krea2Transformer2DModel.from_pretrained(params.pretrained_model_path,
                                                                 quantization_config=transformer_quant_config,
                                                                 torch_dtype=torch.bfloat16,
                                                                 device_map=transformer_device)

            self.pipe = Krea2Pipeline.from_pretrained(
                params.pretrained_pipe_path,
                quantization_config=pipeline_quant_config,
                transformer=transformer,
                torch_dtype=torch.bfloat16,
                **text_encoder_kwargs)
        else:
            pipe_kwargs = dict(torch_dtype=torch.bfloat16, quantization_config=pipeline_quant_config,
                               **text_encoder_kwargs)
            if params.lora_base_model_4bit:
                pipe_kwargs['transformer'] = Krea2Transformer2DModel.from_pretrained(
                    params.pretrained_pipe_path,
                    subfolder='transformer',
                    quantization_config=transformer_quant_config,
                    torch_dtype=torch.bfloat16,
                    device_map=transformer_device)
            self.pipe = Krea2Pipeline.from_pretrained(params.pretrained_pipe_path, **pipe_kwargs)

        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(params.pretrained_pipe_path, subfolder='scheduler')
        self.pipe.vae.train(False)
        if self.pipe.text_encoder != None:
            self.pipe.text_encoder.train(False)

        # upper bound on the text sequence length (each batch is padded to its own longest caption)
        self.max_sequence_length = 4096

        # the transformer takes 64 channels out of the 16 channel qwen-image latent, which is a 2x2
        # patchify, so its blocks see a token grid half the size of the latent on each side.
        self.latent_patch_size = 2
        self.aspect_ratios = ASPECT_RATIO_1024_BIN

        self.pipe.vae.to(torch.bfloat16)

        device = self.accelerator.device
        self._latents_mean = torch.tensor(self.pipe.vae.config.latents_mean, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1)
        self._latents_std = torch.tensor(self.pipe.vae.config.latents_std, device=device, dtype=torch.bfloat16).view(1, -1, 1, 1)

        total_vram_gb = torch.cuda.get_device_properties(self.accelerator.process_index).total_memory / (1024 ** 3)
        max_res = max(params.aspect_ratios) if params.aspect_ratios else 1024
        self._use_vae_tiling = not (
            max_res <= 768
            and int(params.vae_max_batch_size or 1) == 1
            and total_vram_gb >= 11.0
        )
        self._vae_tiling_configured = False

        self.model = self.pipe.transformer
        _optimize_krea2_transformer(self.model)
        if params.offload_to_cpu:
            # bitsandbytes keeps the dequantization input of every 4 bit layer on the autograd context. With
            # the non reentrant checkpointing the forward builds a graph anyway, so each offloaded block's
            # copy would stay on the gpu until the backward: the whole model, streamed in for nothing. The
            # reentrant variant runs the forward without a graph and rebuilds one block at a time in the backward.
            self.model.enable_gradient_checkpointing(
                lambda module, *args: torch.utils.checkpoint.checkpoint(module.__call__, *args, use_reentrant=True))
        else:
            # Skip gradient checkpointing on 1/3 of transformer blocks only when plenty of VRAM headroom
            # exists (>=20 GB); on 12 GB GPUs, checkpointing all blocks keeps safe margin for long captions.
            if params.lora_base_model_4bit and int(params.batch_size) == 1 and total_vram_gb >= 20.0:
                for idx, block in enumerate(self.model.transformer_blocks):
                    block._skip_checkpoint = (idx % 3) == 0
                def _selective_ckpt(module, *args):
                    if getattr(module, '_skip_checkpoint', False):
                        return module(*args)
                    return torch.utils.checkpoint.checkpoint(module, *args, use_reentrant=False)
                self.model.enable_gradient_checkpointing(_selective_ckpt)
            else:
                self.model.enable_gradient_checkpointing()
        self._enable_text_fusion_checkpointing()

    def _enable_text_fusion_checkpointing(self):
        """Gradient-checkpoint Krea2TextFusion's layerwise and refiner blocks.

        diffusers' Krea2Transformer2DModel only checkpoints `transformer_blocks`, leaving
        `text_fusion` (2 layerwise + 2 refiner SwiGLU blocks) uncheckpointed. On long
        captions, `layerwise_blocks` runs over (B * text_seq_len, 12, 2560) and would
        otherwise hold large activations plus the 4-bit dequantization contexts of all
        4 blocks on GPU for the entire forward and backward pass.
        """
        transformer = self.pipe.transformer
        text_fusion = transformer.text_fusion

        def checkpointed_forward(encoder_hidden_states, attention_mask=None):
            batch_size, seq_len, num_text_layers, dim = encoder_hidden_states.shape
            use_ckpt = torch.is_grad_enabled() and transformer.gradient_checkpointing

            hidden_states = encoder_hidden_states.reshape(batch_size * seq_len, num_text_layers, dim)
            if use_ckpt and not hidden_states.requires_grad:
                # reentrant checkpointing drops grad_fn when no input requires grad
                hidden_states = hidden_states.detach().requires_grad_(True)

            for block in text_fusion.layerwise_blocks:
                hidden_states = hidden_states.contiguous()
                if use_ckpt:
                    hidden_states = transformer._gradient_checkpointing_func(block, hidden_states)
                else:
                    hidden_states = block(hidden_states)

            hidden_states = hidden_states.reshape(batch_size, seq_len, num_text_layers, dim).permute(0, 1, 3, 2)
            hidden_states = text_fusion.projector(hidden_states).squeeze(-1)

            for block in text_fusion.refiner_blocks:
                if use_ckpt:
                    hidden_states = transformer._gradient_checkpointing_func(block, hidden_states, attention_mask)
                else:
                    hidden_states = block(hidden_states, attention_mask=attention_mask)

            return hidden_states

        text_fusion.forward = checkpointed_forward

    def initialize(self):
        super().initialize()
        self.pipe.transformer = self.accelerator.unwrap_model(self.model)

    def format_embeddings(self, embeds):
        pass

    def extract_latents(self, images):
        # put the vae on the gpu if it's not already
        vae = self.pipe.vae
        if vae.device != self.accelerator.device:
            vae.to(device=self.accelerator.device)

        if not self._vae_tiling_configured:
            if self._use_vae_tiling:
                # the 1024px encoder activations don't fit next to the model on the gpu without tiling
                vae.enable_tiling()
            else:
                vae.disable_tiling()
            self._vae_tiling_configured = True

        # the qwen-image vae is a video vae, so images need a frame dimension of 1
        pixel_values = images.to(device=self.accelerator.device, dtype=vae.dtype, non_blocking=True).unsqueeze(2)
        latents = vae.encode(pixel_values).latent_dist.sample()[:, :, 0]

        latents = (latents - self._latents_mean) / self._latents_std
        return latents.to(torch.bfloat16)

    def extract_embeddings(self, captions):
        # move text_encoder to cuda if not already done
        self.pipe.text_encoder.to(device=self.accelerator.device)

        # get_text_hidden_states pads every prompt to max_sequence_length; shrink the call to the
        # longest caption in this chunk so a 4096 cap does not pad short captions to 4096 tokens
        prefix_idx = self.pipe.prompt_template_encode_start_idx
        num_suffix = self.pipe.prompt_template_encode_num_suffix_tokens
        max_body_len = self.max_sequence_length + prefix_idx - num_suffix
        prefixed = [self.pipe.prompt_template_encode_prefix + caption for caption in captions]
        encoded = self.pipe.tokenizer(
            prefixed,
            truncation=True,
            padding=False,
            max_length=max_body_len,
        )
        longest = max(len(ids) for ids in encoded['input_ids'])
        chunk_max_len = min(self.max_sequence_length, max(1, longest - prefix_idx + num_suffix))

        hidden_states, attention_mask = self.pipe.get_text_hidden_states(
            captions, chunk_max_len, device=self.accelerator.device)

        # only save embeddings where the mask is not zero
        embeds = [hidden_states[idx][attention_mask[idx]] for idx in range(len(hidden_states))]
        return embeds

    def enable_efficient_attention(self):
        pass

    def encode_validation_prompts(self):
        # the same calls validate() makes, so the precompute pass can memoize them and free the
        # text encoder before the training starts. This matters a lot here: the 4 bit Qwen3-VL
        # text encoder is several gigabytes that would otherwise sit next to the transformer.
        # when it was never loaded, these all come back from the memoized embeddings
        if self.pipe.text_encoder != None:
            self.pipe.text_encoder.to(device=self.accelerator.device)
        self.pipe.encode_prompt(prompt="", device=self.accelerator.device)
        for prompt in self.params.validation_prompts:
            self.pipe.encode_prompt(prompt=prompt, device=self.accelerator.device)
        return True

    def validate(self):
        params = self.params
        vae = self.pipe.vae
        text_encoder = self.pipe.text_encoder
        transformer = self.pipe.transformer

        pil_to_tensor = PILToTensor()
        idx = 0
        generator = torch.Generator(device=self.accelerator.device).manual_seed(42)
        embeds = []

        text_encoder = text_encoder.to(device=self.accelerator.device)
        self.pipe.text_encoder = text_encoder
        negative_prompt_embeds, negative_prompt_embeds_mask = self.pipe.encode_prompt(
            prompt="", device=self.accelerator.device)

        for prompt in tqdm.tqdm(params.validation_prompts, desc='Generating validation embeddings'):
            prompt_embeds, prompt_embeds_mask = self.pipe.encode_prompt(prompt=prompt, device=self.accelerator.device)
            embeds.append((prompt_embeds, prompt_embeds_mask))

        self.pipe.text_encoder = None
        self.pipe.transformer = self.accelerator.unwrap_model(transformer)

        # lightweight controlnet: one reference per prompt, encoded before the sampling starts so
        # the frozen dinov2 and the transformer never share the vram. None when the run is a plain
        # lora, or when no validation reference was configured, and the patch then behaves as one.
        references = self.validation_references()
        if references != None:
            self.free_reference_encoder()

        # the offloaded blocks are all put on the gpu for the sampling, the weights stream otherwise
        with self.gpu_resident():
            for embed in tqdm.tqdm(embeds, desc='Generating validation images'):
                prompt_embeds, prompt_embeds_mask = embed
                reference = references[idx] if references != None else None
                if reference != None:
                    reference = lw_controlnet.features_to(reference, self.accelerator.device)

                # the conditioning is set once for the whole denoising loop, the negative pass of the
                # pipeline included: dropping the reference there would be reference guidance, which is
                # a choice of its own and not what the training optimizes
                with self.reference_context(reference):
                    image = self.pipe(
                        negative_prompt=None,
                        prompt_embeds=prompt_embeds,
                        prompt_embeds_mask=prompt_embeds_mask,
                        negative_prompt_embeds=negative_prompt_embeds,
                        negative_prompt_embeds_mask=negative_prompt_embeds_mask,
                        guidance_scale=4.5,
                        num_inference_steps=28,
                        generator=generator,
                        width=512,
                        height=512,
                    ).images[0]
                self.logger.add_image(f'validation/{idx}/{params.validation_prompts[idx]}', pil_to_tensor(image), self.global_step)
                idx = idx + 1

        self.pipe.text_encoder = text_encoder
        self.pipe.transformer = transformer

    def text_sequence_length(self, embeddings):
        """The padded text length a batch runs at.

        Pad to the longest caption in the batch rather than to the fixed length: the padding tokens
        go through every text block and the joint attention for nothing. Measured on a 4070, going
        from a fixed 512 to a typical caption length cuts the step peak by ~1.6 GiB. Rounded up to a
        multiple of 8 to keep the attention kernels on aligned shapes.
        """
        longest = max(emb.shape[0] for emb in embeddings)
        return min(self.max_sequence_length, ((longest + 7) // 8) * 8)

    def _timestep_shift_mu(self, image_seq_len: int) -> float:
        """Resolution-aware exponential shift `mu`, matching Krea2Pipeline's inference schedule."""
        if getattr(self.pipe.config, 'is_distilled', False):
            return 1.15
        cfg = self.scheduler.config
        return calculate_shift(
            image_seq_len,
            cfg.get("base_image_seq_len", 256),
            cfg.get("max_image_seq_len", 6400),
            cfg.get("base_shift", 0.5),
            cfg.get("max_shift", 1.15),
        )

    def optimize(self, ratio, latents, embeddings, repa_tokens, generator: torch.Generator = None):
        params = self.params
        batch_size = params.batch_size
        device = self.accelerator.device

        # When batch_size == 1 (or all captions share the same length), skip padding and pass
        # encoder_attention_mask=None so FlashAttention-2 + native GQA can run on every block.
        if len(embeddings) == 1:
            emb = embeddings[0][:self.max_sequence_length]
            prompt_embeds = emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16, non_blocking=True)
            encoder_attention_mask = None
        else:
            max_sequence_length = self.text_sequence_length(embeddings)
            padded_embeds = []
            masks = []
            all_valid = True
            for emb in embeddings:
                emb = emb[:max_sequence_length]
                pad_len = max_sequence_length - emb.shape[0]
                if pad_len > 0:
                    all_valid = False
                    padded_emb = torch.nn.functional.pad(emb, pad=(0, 0, 0, 0, 0, pad_len), mode='constant', value=0)
                else:
                    padded_emb = emb
                mask = torch.zeros(max_sequence_length, dtype=torch.bool, device=emb.device)
                mask[:emb.shape[0]] = True
                masks.append(mask)
                padded_embeds.append(padded_emb)
            prompt_embeds = torch.stack(padded_embeds).to(device=device, dtype=torch.bfloat16, non_blocking=True)
            encoder_attention_mask = None if all_valid else torch.stack(masks).to(device=device, non_blocking=True)

        latents = latents.to(device=device, dtype=torch.float32, non_blocking=True)
        noise = randn_tensor(latents.shape, device=device, dtype=torch.float32, generator=generator)

        num_channels_latents = latents.shape[1]
        latent_height = latents.shape[2]
        latent_width = latents.shape[3]
        patch_size = self.pipe.patch_size
        grid_height = latent_height // patch_size
        grid_width = latent_width // patch_size
        image_seq_len = grid_height * grid_width

        u = compute_density_for_timestep_sampling(
            'logit_normal',
            batch_size,
            logit_mean=0,
            logit_std=1.0,
            mode_scale=1.29,
            generator=generator)
        u = u.clamp(1e-4, 1.0 - 1e-4).to(device=device, dtype=torch.float32, non_blocking=True)
        mu = self._timestep_shift_mu(image_seq_len)
        sigmas = self.scheduler.time_shift(mu, 1.0, u)
        sigmas_4d = sigmas.view(-1, 1, 1, 1)

        noisy_model_input = ((1.0 - sigmas_4d) * latents + sigmas_4d * noise).to(dtype=torch.bfloat16)
        target = noise - latents

        # pack the spatial latents into the sequence-of-patches layout the transformer expects
        packed_noisy_model_input = self.pipe._pack_latents(noisy_model_input, batch_size, num_channels_latents, latent_height, latent_width)
        packed_target = self.pipe._pack_latents(target, batch_size, num_channels_latents, latent_height, latent_width)

        position_ids = self.pipe.prepare_position_ids(prompt_embeds.shape[1], grid_height, grid_width, device)

        # flow-matching time in [0, 1], matching the pipeline's own convention
        timestep = sigmas.to(dtype=packed_noisy_model_input.dtype)

        # Keep everything in bfloat16
        noise_pred = self.model(
            hidden_states=packed_noisy_model_input,
            encoder_hidden_states=prompt_embeds,
            timestep=timestep,
            position_ids=position_ids,
            encoder_attention_mask=encoder_attention_mask
        ).sample

        return F.mse_loss(noise_pred.float(), packed_target)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=str)
    args = parser.parse_args()

    params = TrainingParameters()
    params.read_yaml(args.config)

    trainer = Krea2Model(params)
    if params.extract_features:
        trainer.pipe.transformer.cpu()
        trainer.pipe.vae.to(trainer.accelerator.device)
        trainer.pipe.text_encoder.to(trainer.accelerator.device)
        features_extractor = FeaturesExtractor(trainer, params)
        features_extractor.run()
    else:
        trainer.run()

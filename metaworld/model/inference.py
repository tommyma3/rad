"""Inference caches and explicit preparation of standalone evaluation models.

Only standalone evaluators call prepare_for_inference. Training models keep
their complete modules and position tables for reconstruction losses and
long-context training.
"""
import torch
from torch import nn


class LatentAttentionCache:
    """One bounded, nonpersistent latent mask/type-bias cache per RAD model."""

    def clear_inference_cache(self):
        self._latent_attention_cache = None

    def train(self, mode=True):
        self.clear_inference_cache()
        return super().train(mode)

    def _apply(self, fn, recurse=True):
        self.clear_inference_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args, **kwargs):
        self.clear_inference_cache()
        return super()._load_from_state_dict(*args, **kwargs)

    def _cached_latent_attention(self, x):
        try:
            version = self.latent_type_embedding._version
        except RuntimeError:  # Parameters constructed inside inference_mode.
            version = None
        # Preserve the original cat(latent_type, zeros(default_dtype)) promotion.
        bias_dtype = torch.promote_types(self.latent_type_embedding.dtype, torch.get_default_dtype())
        key = (x.device, x.dtype, bias_dtype, self.max_seq_length, self.n_compress_tokens,
               id(self.latent_type_embedding), version)
        cached = getattr(self, '_latent_attention_cache', None)
        if cached is None or cached[0] != key:
            size = self.max_seq_length
            if x.shape[1] > size:
                raise ValueError('Latent sequence exceeds the policy token budget')
            with torch.no_grad():
                blocked = torch.zeros(size, size, device=x.device, dtype=torch.bool)
                start = self.n_compress_tokens
                blocked[:start, start:] = True
                blocked[start:, start:] = torch.triu(
                    torch.ones(size - start, size - start, device=x.device, dtype=torch.bool), diagonal=1)
                # SDPA otherwise converts/aligns a boolean mask in every layer.
                padded = (size + 7) // 8 * 8
                additive = torch.zeros(size, padded, device=x.device, dtype=x.dtype)
                additive[:, :size].masked_fill_(blocked, float('-inf'))
                bias = torch.zeros(1, size, x.shape[-1], device=x.device, dtype=bias_dtype)
                bias[:, :start] = self.latent_type_embedding
            cached = (key, additive, bias)
            self._latent_attention_cache = cached
        size = x.shape[1]
        return cached[1][:size, :size], cached[2][:, :size]


def prepare_for_inference(model, device):
    """Prepare a dedicated evaluator instance before transferring it to CUDA.

    Offloaded modules retain their CPU weights. Position trimming preserves the
    learned prefix and allows the three tokens appended before each compression.
    This model instance is intended only for online in-context evaluation.
    """
    model.eval()
    target = torch.device(device)
    model.config['device'] = target
    if 'device' in model.__dict__:
        model.device = target
    offloaded = {}
    if hasattr(model, 'reconstruction_decoder'):
        unused = ['reconstruction_decoder']
        active = {
            'replace': (), 'residual': ('latent_residual_norm',),
            'multiplicative_gate': ('latent_multiplicative_gate',),
            'gru_gate': ('latent_gru_gate', 'latent_gru_candidate'),
        }[model.latent_update_mode]
        unused += [name for name in ('latent_residual_norm', 'latent_multiplicative_gate',
                                     'latent_gru_gate', 'latent_gru_candidate') if name not in active]
        for name in unused:
            offloaded[name] = getattr(model, name).cpu()
            delattr(model, name)
    positions = None
    compressor = getattr(model, 'compression_transformer', None)
    if compressor is not None:
        original = compressor.context_pos_embedding
        limit = min(original.shape[1], model.max_seq_length + 3)
        positions = dict(original_rows=original.shape[1], inference_rows=limit)
        if limit < original.shape[1]:
            with torch.no_grad():
                compressor.context_pos_embedding = nn.Parameter(original[:, :limit].clone(), requires_grad=False)
    try:
        model.to(target)
    finally:
        for name, module in offloaded.items():
            setattr(model, name, module)
    model.requires_grad_(False)
    model.inference_preparation = dict(
        checkpoint_load_device='cpu', offloaded_modules=list(offloaded), compressor_positions=positions,
        causal_masks='allocated lazily only when an explicit mask also requests causality',
        cuda_parameter_bytes=sum(p.numel() * p.element_size() for p in model.parameters() if p.is_cuda),
        cuda_buffer_bytes=sum(b.numel() * b.element_size() for b in model.buffers() if b.is_cuda))
    return model

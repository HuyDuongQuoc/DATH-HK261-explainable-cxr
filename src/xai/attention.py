"""
Attention-based explanations for ViT-B/16 (ViT-CLS and ViT-GAP).

Two methods, both returning [B, 14, 14] maps in [0, 1] (min-max per image, the
same convention as GradCAM.generate, so the same localization metrics apply):

    chefer  -- Chefer, Gur & Wolf, "Generic Attention-model Explainability for
               Interpreting Bi-Modal and Encoder-Decoder Transformers", ICCV 2021.
               Class-specific. For every block b, with attention A_b [H, T, T] and
               its gradient dA_b w.r.t. the target logit:
                   Abar_b = mean_h ( relu(dA_b * A_b) )
                   R      = R + Abar_b @ R            (R starts as the identity)
    rollout -- Abnar & Zuidema, "Quantifying Attention Flow in Transformers",
               ACL 2020. Class-agnostic reference:
                   Ahat_b = normalize_rows( 0.5 * mean_h(A_b) + 0.5 * I )
                   R      = Ahat_L @ ... @ Ahat_1

The explanation is read from the relevance row of the token that produces the
prediction: the CLS token for ViT-CLS (row 0) and, for ViT-GAP (prediction = mean
of the patch tokens), the mean of the patch-token rows. Columns 1: (patch tokens)
give the 14x14 map. For ViT-GAP the identity term adds the same constant to every
patch column, which min-max scaling removes.

The blocks are re-run by hand (same operations as torchvision's EncoderBlock in
eval mode) so the attention probabilities are available with their gradients;
`forward_tokens` is checked against torchvision in the unit tests.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F

ATTENTION_METHODS = ("chefer", "rollout")
ATTENTION_MODELS = ("vit_b_16", "vit_b_16_gap")


def _vit_backbone(model, model_name):
    if model_name == "vit_b_16":
        return model
    if model_name == "vit_b_16_gap":
        return model.backbone
    raise ValueError(f"Attention explanations need a ViT model, got {model_name}")


def _block_forward(block, x, keep_attention):
    """torchvision EncoderBlock.forward (eval mode) that also returns the attention probabilities."""
    attention = block.self_attention
    batch, tokens, dim = x.shape
    heads = attention.num_heads
    head_dim = dim // heads

    y = block.ln_1(x)
    qkv = F.linear(y, attention.in_proj_weight, attention.in_proj_bias)
    q, k, v = qkv.reshape(batch, tokens, 3, heads, head_dim).permute(2, 0, 3, 1, 4)
    probs = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(head_dim), dim=-1)  # [B, H, T, T]
    if keep_attention:
        probs.retain_grad()
    out = (probs @ v).transpose(1, 2).reshape(batch, tokens, dim)
    out = attention.out_proj(out)
    x = x + block.dropout(out)
    x = x + block.mlp(block.ln_2(x))
    return x, probs


def forward_tokens(model, model_name, images, keep_attention=False):
    """
    Run the ViT encoder by hand.

    Returns:
        logits [B, C], tokens after the final LayerNorm [B, 1 + N, D] and the list of
        attention probabilities per block ([B, H, T, T], with retained gradients when
        keep_attention=True).
    """
    vit = _vit_backbone(model, model_name)
    x = vit._process_input(images)
    x = torch.cat([vit.class_token.expand(x.shape[0], -1, -1), x], dim=1)
    encoder = vit.encoder
    x = encoder.dropout(x + encoder.pos_embedding)
    attentions = []
    for block in encoder.layers:
        x, probs = _block_forward(block, x, keep_attention)
        attentions.append(probs)
    tokens = encoder.ln(x)
    if model_name == "vit_b_16":
        logits = vit.heads(tokens[:, 0])
    else:
        logits = model.head(tokens[:, 1:].mean(dim=1))
    return logits, tokens, attentions


def _readout(relevance, model_name):
    """Relevance row of the prediction token -> patch columns [B, N]."""
    if model_name == "vit_b_16":
        row = relevance[:, 0]
    else:
        row = relevance[:, 1:].mean(dim=1)
    return row[:, 1:]


def _to_grid(values):
    batch, count = values.shape
    side = math.isqrt(count)
    if side * side != count:
        raise ValueError(f"Patch count {count} is not a square grid")
    return values.reshape(batch, side, side)


def _normalize(maps):
    flat = maps.reshape(maps.shape[0], -1)
    lo = flat.min(axis=1)[:, None, None]
    hi = flat.max(axis=1)[:, None, None]
    out = np.zeros_like(maps)
    ok = (hi > lo).reshape(-1)
    out[ok] = (maps[ok] - lo[ok]) / (hi[ok] - lo[ok])
    return out


def chefer_relevance(attentions):
    """Chefer et al. 2021 rule for self-attention; attentions carry .grad. Returns [B, T, T]."""
    first = attentions[0]
    batch, _, tokens, _ = first.shape
    relevance = torch.eye(tokens, device=first.device).expand(batch, tokens, tokens).clone()
    for probs in attentions:
        if probs.grad is None:
            raise RuntimeError("Attention gradient missing (run backward first)")
        cam = (probs.grad * probs.detach()).clamp(min=0).mean(dim=1)  # [B, T, T]
        relevance = relevance + torch.bmm(cam, relevance)
    return relevance


def rollout_relevance(attentions, residual_weight=0.5):
    """Attention Rollout (Abnar & Zuidema 2020). Returns [B, T, T]."""
    first = attentions[0]
    batch, _, tokens, _ = first.shape
    eye = torch.eye(tokens, device=first.device)
    relevance = eye.expand(batch, tokens, tokens).clone()
    for probs in attentions:
        mixed = (1 - residual_weight) * probs.mean(dim=1) + residual_weight * eye
        mixed = mixed / mixed.sum(dim=-1, keepdim=True)
        relevance = torch.bmm(mixed, relevance)
    return relevance


class AttentionExplainer:
    """generate(images, class_idx) -> (maps [B, 14, 14] in [0, 1], class_idx list), like GradCAM."""

    def __init__(self, model, model_name, method="chefer"):
        if method not in ATTENTION_METHODS:
            raise ValueError(f"Unknown attention method: {method}")
        if model_name not in ATTENTION_MODELS:
            raise ValueError(f"Attention explanations need a ViT model, got {model_name}")
        self.model = model
        self.model_name = model_name
        self.method = method

    def raw(self, images, class_idx=None):
        """Unnormalized patch relevance [B, 14, 14] (torch, float32) and the class indices."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.enable_grad(), torch.autocast(device_type=images.device.type, enabled=False):
                x = images.detach().float()
                keep = self.method == "chefer"
                logits, _, attentions = forward_tokens(self.model, self.model_name, x, keep_attention=keep)
                batch = logits.shape[0]
                if class_idx is None:
                    idx = logits.argmax(dim=1)
                elif isinstance(class_idx, int):
                    idx = torch.full((batch,), class_idx, dtype=torch.long)
                else:
                    idx = torch.as_tensor(class_idx, dtype=torch.long)
                if idx.shape != (batch,):
                    raise ValueError("class_idx must be an int or length-B sequence")
                idx = idx.to(logits.device)
                if keep:
                    self.model.zero_grad(set_to_none=True)
                    logits.gather(1, idx[:, None]).sum().backward()
                    relevance = chefer_relevance(attentions)
                else:
                    relevance = rollout_relevance([a.detach() for a in attentions])
                maps = _to_grid(_readout(relevance.detach(), self.model_name))
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(was_training)
        return maps, idx.tolist()

    def generate(self, images, class_idx=None):
        maps, idx = self.raw(images, class_idx)
        return _normalize(maps.cpu().numpy()), idx


@torch.no_grad()
def patch_token_norms(model, model_name, images):
    """L2 norm of every patch token before the final LayerNorm, [B, 14, 14] (artifact tokens, Darcet et al. 2024)."""
    vit = _vit_backbone(model, model_name)
    x = vit._process_input(images)
    x = torch.cat([vit.class_token.expand(x.shape[0], -1, -1), x], dim=1)
    encoder = vit.encoder
    x = encoder.dropout(x + encoder.pos_embedding)
    for block in encoder.layers:
        x = block(x)
    return _to_grid(x[:, 1:].float().norm(dim=-1))

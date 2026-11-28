import numpy as np
import pytest
import torch
from torchvision.models.vision_transformer import VisionTransformer

from src.models.factory import EVAL_ONLY_MODELS, build_model
from src.models.vit_gap import ViTGAP
from src.xai.attention import (
    AttentionExplainer,
    chefer_relevance,
    forward_tokens,
    patch_token_norms,
    rollout_relevance,
)
from src.xai.evaluation import ATTRIBUTION_METHODS, collect_localization_records

NUM_CLASSES = 3


def tiny_vit(num_classes=NUM_CLASSES):
    torch.manual_seed(0)
    vit = VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=2,
        hidden_dim=16, mlp_dim=32, num_classes=num_classes,
    )
    torch.nn.init.normal_(vit.heads.head.weight)  # torchvision initializes the head to zero
    return vit.eval()


def tiny_models():
    cls = tiny_vit()
    gap = ViTGAP(tiny_vit(), NUM_CLASSES).eval()
    return {"vit_b_16": cls, "vit_b_16_gap": gap}


@pytest.mark.parametrize("name", ["vit_b_16", "vit_b_16_gap"])
def test_manual_forward_matches_torchvision(name):
    model = tiny_models()[name]
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(images)
        logits, tokens, attentions = forward_tokens(model, name, images)
    assert torch.allclose(logits, expected, atol=1e-5)
    assert tokens.shape == (2, 17, 16)
    assert len(attentions) == 2 and attentions[0].shape == (2, 2, 17, 17)
    assert torch.allclose(attentions[0].sum(-1), torch.ones(2, 2, 17), atol=1e-5)


@pytest.mark.parametrize("name", ["vit_b_16", "vit_b_16_gap"])
@pytest.mark.parametrize("method", ["chefer", "rollout"])
def test_explainer_maps(name, method):
    model = tiny_models()[name]
    images = torch.randn(3, 3, 32, 32)
    maps, idx = AttentionExplainer(model, name, method).generate(images, class_idx=1)
    assert maps.shape == (3, 4, 4) and idx == [1, 1, 1]
    assert maps.min() >= 0 and maps.max() <= 1 and (maps.reshape(3, -1).max(1) > 0).all()
    assert all(p.grad is None for p in model.parameters())


def test_chefer_is_class_specific_and_rollout_is_not():
    model = tiny_models()["vit_b_16"]
    images = torch.randn(2, 3, 32, 32)
    chefer = AttentionExplainer(model, "vit_b_16", "chefer")
    rollout = AttentionExplainer(model, "vit_b_16", "rollout")
    a, _ = chefer.raw(images, class_idx=0)
    b, _ = chefer.raw(images, class_idx=2)
    assert not torch.allclose(a, b)
    r0, _ = rollout.raw(images, class_idx=0)
    r2, _ = rollout.raw(images, class_idx=2)
    assert torch.allclose(r0, r2)


def test_relevance_rules_on_known_attention():
    tokens = 3
    uniform = torch.full((1, 1, tokens, tokens), 1 / tokens)
    rollout = rollout_relevance([uniform, uniform])
    assert torch.allclose(rollout.sum(-1), torch.ones(1, tokens))
    # Chefer: no positive gradient x attention -> relevance stays the identity.
    probs = uniform.clone().requires_grad_(True)
    probs.grad = -torch.ones_like(probs)
    assert torch.allclose(chefer_relevance([probs]), torch.eye(tokens)[None])
    # Positive gradient on token 0 attending to token 2 adds relevance R[0, 2].
    probs.grad = torch.zeros_like(probs)
    probs.grad[0, 0, 0, 2] = 3.0
    relevance = chefer_relevance([probs])
    assert relevance[0, 0, 2] == pytest.approx(1.0)
    assert relevance[0, 1, 2] == 0


def test_patch_token_norms_shape():
    model = tiny_models()["vit_b_16_gap"]
    norms = patch_token_norms(model, "vit_b_16_gap", torch.randn(2, 3, 32, 32))
    assert norms.shape == (2, 4, 4) and (norms > 0).all()


def test_vit_cls_factory_is_eval_only():
    assert "vit_b_16" in EVAL_ONLY_MODELS
    model = build_model("vit_b_16", 14, pretrained=False)
    assert model.heads.head.out_features == 14
    keys = set(model.state_dict())
    assert {"class_token", "heads.head.weight", "encoder.ln.weight"} <= keys


@pytest.mark.parametrize("method", ["chefer", "rollout"])
def test_localization_records_with_attention(method):
    assert method in ATTRIBUTION_METHODS
    model = tiny_models()["vit_b_16"]
    masks = torch.zeros(2, NUM_CLASSES, 32, 32)
    masks[:, 0, :8, :8] = 1
    valid = torch.zeros(2, NUM_CLASSES, dtype=torch.bool)
    valid[:, 0] = True
    batch = {
        "image": torch.randn(2, 3, 32, 32), "union_masks": masks,
        "mask_valid": valid, "image_id": ["a", "b"],
    }
    records = collect_localization_records(
        model, "vit_b_16", [batch], ["A", "B", "C"], torch.device("cpu"), method=method,
    )
    assert len(records) == 2 and set(records["finding"]) == {"A"}
    assert records["eib"].between(0, 1).all()
    assert np.isfinite(records["iou_mean"]).all()

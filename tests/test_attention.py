"""Exercise attention and optimization on synthetic sequences with no downloads."""

import pytest
import torch

from simpler_flash import CrossAttention, FlashTransformer, SelfAttention


@pytest.mark.parametrize("softpick", [False, True])
@pytest.mark.parametrize("cross", [False, True])
def test_attention_matches_reference_in_eval(softpick, cross):
    """Check head layout, unequal lengths, scaling and disabled evaluation dropout."""
    torch.manual_seed(5)
    q = torch.randn(2, 7, 3, 4)
    k, v = torch.randn(2, 2, 5 if cross else 7, 3, 4)
    bias = torch.randn(2, q.size(1), k.size(1))
    kwargs = {"softpick": softpick, "softmax_scale": 0.25, "attention_dropout": 0.7}
    if cross:
        actual = CrossAttention(**kwargs).eval()(q, torch.stack([k, v], 2), bias=bias)
    else:
        actual = SelfAttention(**kwargs).eval()(torch.stack([q, k, v], 2), bias=bias)
    scores = torch.einsum("bthd,bshd->bhts", q, k) * 0.25 + bias[:, None]
    if softpick:
        weights = scores.expm1()
        weights = weights.relu() / (weights.abs().sum(-1, keepdim=True) + 1e-6)
    else:
        weights = scores.softmax(-1)
    expected = torch.einsum("bhts,bshd->bthd", weights, v)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("kv_heads", [1, 2])
def test_checkpoint_mask_and_gradients(kv_heads):
    """Checkpointed outputs and gradients must match attention on unpadded inputs."""
    torch.manual_seed(3)
    kwargs = {
        "d_model": 16,
        "nhead": 2,
        "nlayers": 2,
        "num_heads_kv": kv_heads,
        "dropout": 0,
    }
    reference = FlashTransformer(**kwargs)
    model = FlashTransformer(**kwargs, checkpointing=True)
    model.load_state_dict(reference.state_dict())
    x = torch.randn(2, 7, 16, requires_grad=True)
    bias = torch.randn(7, 7)
    keep = torch.arange(7).expand(2, -1) < 5
    result, qkv = model(x, mask_zeros=keep, bias=bias, bias_layer=[0], return_qkv=[1])
    expected = reference(x[:, :5].detach(), bias=bias[:5, :5], bias_layer=[0])
    assert qkv[0].shape == (2, 7, 3, 2, 8)
    torch.testing.assert_close(result[:, :5], expected)
    result[:, :5, 0].sum().backward()
    expected[..., 0].sum().backward()
    assert torch.count_nonzero(x.grad[:, 5:]) == 0
    for p, ref in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, ref.grad)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
@pytest.mark.parametrize("attn_type", ["normal", "softpick", "criss-cross"])
def test_training_step(device, attn_type):
    """Update an attention weight, then run inference on the same device."""
    torch.manual_seed(9)
    model = FlashTransformer(
        d_model=16,
        nhead=2,
        nlayers=2,
        attn_type=attn_type,
        dropout=0,
        sketcher_dim=8,
        sketcher_size=3,
        cross_attn=True,
        cross_dim=8,
    ).to(device)
    x = torch.randn(2, 7, 16, device=device)
    context = torch.randn(2, 5, 8, device=device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    weight = model.blocks[0].mixer.Wqkv.weight
    before = weight.detach().clone()
    loss = model(x, x_kv=context)[..., 0].sum()
    loss.backward()
    assert torch.isfinite(weight.grad).all()
    optimizer.step()
    assert not torch.equal(before, weight)
    with torch.inference_mode():
        out = model.eval()(x, x_kv=context)
    assert out.shape == x.shape and torch.isfinite(out).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_triton_attention():
    """Compare CUDA kernel outputs and gradients with a PyTorch reference."""
    pytest.importorskip("triton")
    from simpler_flash.flashattention import flash_attn_qkvpacked_func

    torch.manual_seed(42)
    x = torch.randn(
        2, 128, 3, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True
    )
    ref = x.detach().float().requires_grad_()
    actual = flash_attn_qkvpacked_func(x, None, False, None)
    expected = SelfAttention()(ref)
    torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.01)
    grad = torch.randn_like(actual)
    actual.backward(grad)
    expected.backward(grad.float())
    torch.testing.assert_close(x.grad.float(), ref.grad, atol=0.005, rtol=0.02)

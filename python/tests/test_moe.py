import torch

from reference.moe_reference import MoE


def test_output_shape():

    model = MoE()

    x = torch.randn(32, 512)

    output, _ = model(x)

    assert output.shape == x.shape


def test_topk_selection():

    model = MoE(top_k=2)

    x = torch.randn(16, 512)

    _, info = model(x)

    assert info["topk_indices"].shape == (16, 2)


def test_routing_weights():

    model = MoE(top_k=2)

    x = torch.randn(16, 512)

    _, info = model(x)

    weights = info["routing_weights"]

    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones(16),
        atol=1e-6
    )


def test_finite_output():

    model = MoE()

    x = torch.randn(16, 512)

    output, _ = model(x)

    assert torch.isfinite(output).all()
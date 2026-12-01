import torch

from reference.moe_reference import MoE
from reference.dispatched_moe import DispatchedMoE


def test_dispatched_matches_naive():

    torch.manual_seed(42)

    naive = MoE(
        input_dim=512,
        hidden_dim=1024,
        num_experts=8,
        top_k=2
    )

    dispatched = DispatchedMoE(
        input_dim=512,
        hidden_dim=1024,
        num_experts=8,
        top_k=2
    )

    # Share identical model parameters
    dispatched.load_state_dict(naive.state_dict())

    x = torch.randn(32, 512)

    naive_output, _ = naive(x)

    dispatched_output = dispatched(x)

    assert torch.allclose(
        naive_output,
        dispatched_output,
        atol=1e-5,
        rtol=1e-5
    )
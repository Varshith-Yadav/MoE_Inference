import torch

from reference.dispatcher import (
    build_routing_plan,
    permute_tokens,
    combine_expert_outputs
)


def test_expert_counts():

    indices = torch.tensor([
        [2, 5],
        [1, 3],
        [2, 6],
        [0, 5]
    ])

    weights = torch.rand(4, 2)

    plan = build_routing_plan(indices, weights, 8)

    expected = torch.tensor([
        1, 1, 2, 1, 0, 2, 1, 0
    ])

    assert torch.equal(plan["expert_counts"], expected)


def test_expert_offsets():

    indices = torch.tensor([
        [2, 5],
        [1, 3],
        [2, 6],
        [0, 5]
    ])

    weights = torch.rand(4, 2)

    plan = build_routing_plan(indices, weights, 8)

    expected = torch.tensor([
        0, 1, 2, 4, 5, 5, 7, 8, 8
    ])

    assert torch.equal(plan["expert_offsets"], expected)


def test_sorted_experts():

    indices = torch.tensor([
        [2, 5],
        [1, 3],
        [2, 6],
        [0, 5]
    ])

    weights = torch.rand(4, 2)

    plan = build_routing_plan(indices, weights, 8)

    sorted_indices = plan["sorted_expert_indices"]

    assert torch.all(sorted_indices[:-1] <= sorted_indices[1:])


def test_permutation_shape():

    x = torch.randn(4, 512)

    indices = torch.tensor([
        [2, 5],
        [1, 3],
        [2, 6],
        [0, 5]
    ])

    weights = torch.rand(4, 2)

    plan = build_routing_plan(indices, weights, 8)

    sorted_tokens, sorted_weights = permute_tokens(x, plan)

    assert sorted_tokens.shape == (8, 512)

    assert sorted_weights.shape == (8,)
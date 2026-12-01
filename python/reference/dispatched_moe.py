import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_reference import Expert
from .dispatcher import (
    build_routing_plan,
    permute_tokens,
    combine_expert_outputs
)


class DispatchedMoE(nn.Module):

    def __init__(
        self,
        input_dim=512,
        hidden_dim=1024,
        num_experts=8,
        top_k=2
    ):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k

        self.router = nn.Linear(input_dim, num_experts)

        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim)
            for _ in range(num_experts)
        ])

    def forward(self, x):

        batch_size = x.shape[0]

        # 1. Router computation
        logits = self.router(x)

        # 2. Routing probabilities
        probs = F.softmax(logits, dim=-1)

        # 3. Top-K selection
        topk_probs, topk_indices = torch.topk(
            probs,
            self.top_k,
            dim=-1
        )

        # 4. Normalize routing weights
        topk_weights = topk_probs / topk_probs.sum(
            dim=-1,
            keepdim=True
        )

        # 5. Build routing plan
        plan = build_routing_plan(
            topk_indices,
            topk_weights,
            self.num_experts
        )

        # 6. Permute tokens
        sorted_tokens, sorted_weights = permute_tokens(
            x,
            plan
        )

        # 7. Execute experts
        expert_outputs = torch.empty_like(sorted_tokens)

        for expert_id, expert in enumerate(self.experts):

            start = plan["expert_offsets"][expert_id].item()
            end = plan["expert_offsets"][expert_id + 1].item()

            if start == end:
                continue

            expert_input = sorted_tokens[start:end]

            expert_output = expert(expert_input)

            expert_outputs[start:end] = expert_output

        # 8. Combine expert outputs
        output = combine_expert_outputs(
            expert_outputs,
            plan,
            batch_size
        )

        return output
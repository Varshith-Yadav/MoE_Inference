import torch 
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):

    def __init__(self, input_dim, hidden_dim):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, input_dim)


    def forward(self, x):
        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)

        return x


class MoE(nn.Module):

    def __init__(self, input_dim=512, hidden_dim=1024, num_experts=8, top_k=2):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(input_dim, num_experts)
        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim)
            for _ in range(num_experts)
        ])

    def forward(self, x):
        batch_size, input_dim = x.shape
        # router computation 
        router_logits = self.router(x)
        routing_probs = F.softmax(router_logits, dim=-1)

        # topk rxpert selection 
        topk_probs, topk_indices = torch.topk(
            routing_probs,
            self.top_k,
            dim=-1
        )

        # normalize selected routing weights

        routing_weights = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

        token_indices = torch.arange(
            batch_size,
            device=x.device

        ).repeat_interleave(self.top_k)

        expert_indices = topk_indices.reshape(-1)
        weights =  routing_weights.reshape(-1)

        # expert computation and output combination 

        output = torch.zeros_like(x)

        for expert_id, expert in enumerate(self.experts):
            mask = expert_indices == expert_id
            selected_tokens = token_indices[mask]
            selected_weights = weights[mask]

            if selected_tokens.numel() == 0:
                continue

            expert_input = x[selected_tokens]
            expert_output = expert(expert_input)

            weighted_output = (
                expert_output* selected_weights.unsqueeze(-1)
            )

            output.index_add_(
                0,
                selected_tokens,
                weighted_output
            )

        return output, {
            "router_logits": router_logits,
            "routing_probs": routing_probs,
            "topk_indices": topk_indices,
            "routing_weights": routing_weights
        }
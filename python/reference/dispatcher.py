import torch 

def build_routing_plan(topK_indices, topK_weights, num_experts):
    batch_size, top_k = topK_indices.shape

    # flatten the token assigmments 

    token_indices = torch.arange(
        batch_size,
        device=topK_indices.device
    ).repeat_interleave(top_k)

    expert_indices = topK_indices.reshape(-1)
    routing_weights = topK_weights.reshape(-1)

    # count the assignment per expert 

    expert_counts = torch.bincount(
        expert_indices,
        minlength=num_experts

    )

    # calculate expet offsets

    expert_offsets = torch.zeros(
        num_experts+1,
        dtype=torch.long,
        device=topK_indices.device
    )

    expert_offsets[1:] = torch.cumsum(expert_counts, dim=0)


    # sort the assignment by experts

    permutation = torch.argsort(
        expert_indices,
        stable=True
    )

    # group tokens and routing weights 

    sorted_token_indices = token_indices[permutation]
    sorted_expert_indices = expert_indices[permutation]
    sorted_weights = routing_weights[permutation]

    return {
        "token_indices": token_indices,
        "expert_indices": expert_indices,
        "expert_counts": expert_counts,
        "expert_offsets": expert_offsets,
        "permutation": permutation,
        "sorted_token_indices": sorted_token_indices,
        "sorted_expert_indices": sorted_expert_indices,
        "sorted_weights": sorted_weights
    }


def permute_tokens(x, routing_plan):
    token_indices = routing_plan["sorted_token_indices"]
    sorted_weights = routing_plan["sorted_weights"]

    # gather tokens in expert wise order 
    sorted_tokens = x[token_indices]

    return sorted_tokens, sorted_weights



def combine_expert_outputs(expert_outputs, routing_plan, batch_size):
    token_indices = routing_plan["sorted_token_indices"]
    weights = routing_plan["sorted_weights"]
    weighted_outputs = (expert_outputs * weights.unsqueeze(-1))

    output = expert_outputs.new_zeros(
        batch_size,
        expert_outputs.shape[-1]
    )


    output.index_add_(
        0,
        token_indices,
        weighted_outputs
    )

    return output


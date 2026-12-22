from collections import defaultdict
from typing import Any

import numpy as np
import torch


def compute_group_tool_efficiency_adjustments(
    base_scores: torch.Tensor,
    tool_call_counts: torch.Tensor,
    group_ids: np.ndarray,
    weight: float = 0.1,
    success_threshold: float = 0.5,
    min_correct: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute success-gated, group-relative tool-call efficiency adjustments.

    For each correct trajectory, the reference is the mean tool-call count of the
    other correct trajectories from the same prompt group. The relative call-count
    ratio is transformed with log and tanh, then centered within the correct
    trajectories so the efficiency reward does not shift their mean score.
    """
    if base_scores.ndim != 1 or tool_call_counts.ndim != 1:
        raise ValueError("base_scores and tool_call_counts must be one-dimensional")
    if base_scores.shape != tool_call_counts.shape or len(group_ids) != base_scores.shape[0]:
        raise ValueError("base_scores, tool_call_counts, and group_ids must have the same length")
    if weight < 0:
        raise ValueError(f"tool efficiency reward weight must be non-negative, got {weight}")
    if min_correct < 2:
        raise ValueError(f"min_correct must be at least 2 for leave-one-out comparison, got {min_correct}")

    adjustments = torch.zeros_like(base_scores, dtype=torch.float32)
    efficiencies = torch.zeros_like(base_scores, dtype=torch.float32)
    loo_mean_calls = torch.zeros_like(base_scores, dtype=torch.float32)
    call_counts = tool_call_counts.to(device=base_scores.device, dtype=torch.float32).clamp_min(0)

    grouped_indices: dict[Any, list[int]] = defaultdict(list)
    for sample_idx, group_id in enumerate(group_ids):
        if isinstance(group_id, np.ndarray):
            if group_id.shape == ():
                group_id = group_id.item()
            elif group_id.size == 1:
                group_id = group_id.reshape(-1)[0].item()
            else:
                group_id = repr(group_id.tolist())
        grouped_indices[group_id].append(sample_idx)

    with torch.no_grad():
        for indices in grouped_indices.values():
            correct_indices = [idx for idx in indices if base_scores[idx].item() >= success_threshold]
            if len(correct_indices) < min_correct:
                continue

            correct_index_tensor = torch.tensor(correct_indices, device=base_scores.device, dtype=torch.long)
            correct_counts = call_counts[correct_index_tensor]
            leave_one_out_means = (correct_counts.sum() - correct_counts) / (len(correct_indices) - 1)

            raw_efficiency = torch.tanh(
                torch.log(leave_one_out_means + 1.0) - torch.log(correct_counts + 1.0)
            )
            centered_efficiency = raw_efficiency - raw_efficiency.mean()
            centered_efficiency = centered_efficiency / centered_efficiency.abs().max().clamp_min(1.0)

            efficiencies[correct_index_tensor] = centered_efficiency
            adjustments[correct_index_tensor] = centered_efficiency * weight
            loo_mean_calls[correct_index_tensor] = leave_one_out_means

    return adjustments, efficiencies, loo_mean_calls

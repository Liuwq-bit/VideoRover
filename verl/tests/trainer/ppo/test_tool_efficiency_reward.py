import importlib.util
from pathlib import Path

import numpy as np
import torch


MODULE_PATH = Path(__file__).parents[3] / "verl/trainer/ppo/tool_efficiency_reward.py"
SPEC = importlib.util.spec_from_file_location("tool_efficiency_reward", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
compute_group_tool_efficiency_adjustments = MODULE.compute_group_tool_efficiency_adjustments


def test_tool_efficiency_adjustment_is_success_gated_centered_and_bounded():
    base_scores = torch.tensor([1.0, 1.0, 1.0, 0.0])
    tool_calls = torch.tensor([2.0, 4.0, 8.0, 0.0])
    group_ids = np.array(["prompt-a"] * 4, dtype=object)

    adjustments, efficiencies, loo_means = compute_group_tool_efficiency_adjustments(
        base_scores=base_scores,
        tool_call_counts=tool_calls,
        group_ids=group_ids,
        weight=0.1,
    )

    assert adjustments[0] > adjustments[1] > adjustments[2]
    assert adjustments[3].item() == 0.0
    assert torch.isclose(adjustments[:3].mean(), torch.tensor(0.0), atol=1e-7)
    assert adjustments.abs().max() <= 0.1
    assert efficiencies.abs().max() <= 1.0
    assert torch.allclose(loo_means[:3], torch.tensor([6.0, 5.0, 3.0]))


def test_tool_efficiency_adjustment_requires_multiple_correct_trajectories():
    base_scores = torch.tensor([1.0, 0.0, 1.0, 1.0])
    tool_calls = torch.tensor([1.0, 0.0, 3.0, 3.0])
    group_ids = np.array(["prompt-a", "prompt-a", "prompt-b", "prompt-b"], dtype=object)

    adjustments, efficiencies, loo_means = compute_group_tool_efficiency_adjustments(
        base_scores=base_scores,
        tool_call_counts=tool_calls,
        group_ids=group_ids,
        weight=0.1,
    )

    # prompt-a has only one correct trajectory; prompt-b has no call-count difference.
    assert torch.count_nonzero(adjustments).item() == 0
    assert torch.count_nonzero(efficiencies).item() == 0
    assert torch.allclose(loo_means, torch.tensor([0.0, 0.0, 3.0, 3.0]))

# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import numpy as np
import torch
from tensordict import TensorDict

from verl.experimental.agent_loop.agent_loop import _align_agent_loop_output_schemas
from verl.protocol import DataProto


def _make_output(non_tensor_batch, reward_extra_keys):
    return DataProto(
        batch=TensorDict({"value": torch.ones(1, 1)}, batch_size=1),
        non_tensor_batch=non_tensor_batch,
        meta_info={"reward_extra_keys": reward_extra_keys},
    )


def test_align_agent_loop_output_schemas_with_optional_invalid_fields():
    valid_output = _make_output(
        {
            "is_valid": np.array([True], dtype=object),
            "acc": np.array([1.0], dtype=object),
        },
        reward_extra_keys=["acc"],
    )
    invalid_output = _make_output(
        {
            "is_valid": np.array([False], dtype=object),
            "rollout_exception": np.array(["failed"], dtype=object),
        },
        reward_extra_keys=[],
    )

    outputs = [valid_output, invalid_output]
    _align_agent_loop_output_schemas(outputs)
    combined = DataProto.concat(outputs)

    assert combined.meta_info["reward_extra_keys"] == ["acc"]
    assert combined.non_tensor_batch["acc"].tolist() == [1.0, None]
    assert combined.non_tensor_batch["rollout_exception"].tolist() == [None, "failed"]
    assert combined.non_tensor_batch["is_valid"].tolist() == [True, False]

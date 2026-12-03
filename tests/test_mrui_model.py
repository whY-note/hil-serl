"""Opt-in real hybrid model using the MRUI task and codecs, without hardware.

RUN_HIL_SERL_INTEGRATION=1 JAX_PLATFORMS=cpu python -m pytest tests/test_mrui_model.py -s
"""

import os
from pathlib import Path

import pytest


@pytest.mark.skipif(
    os.getenv("RUN_HIL_SERL_INTEGRATION") != "1", reason="optional real ML/model test"
)
def test_franka_learned_gripper_uses_real_hybrid_model_without_hardware(tmp_path):
    import jax
    import numpy as np
    from examples.mrui.adapter import job_options, stacked_space, training_api

    import mrui
    from mrui.envs import TaskSpec
    from mrui.envs.codecs import decode_action, encode_observation
    from mrui.schema.common import Pose
    from mrui.schema.observation import ArmState, GripperState, ImageFrame, Observation

    task_path = Path(
        os.getenv(
            "MRUI_TASK_CONFIG",
            str(Path(mrui.__file__).resolve().parents[1] / "configs/tasks/franka_dh_keyboard.yaml"),
        )
    )
    spec = TaskSpec.from_yaml(task_path)
    options = job_options(spec, output_dir=tmp_path, overrides={"encoder_type": "resnet"})
    assert options["env_contract"]["model"]["encoder_type"] == "resnet"
    observation_space, action_space = spec.environment.spaces()
    stacked = stacked_space(observation_space)
    assert action_space.shape == (7,)
    assert stacked["state"].shape == (1, 8)
    assert set(options["image_keys"]) == {"front", "wrist"}
    for key in options["image_keys"]:
        assert stacked[key].shape == (1, 128, 128, 3)
    agent = training_api().create_agent(stacked, action_space, options=options)
    assert type(agent).__name__ == "SACAgentHybridSingleArm"
    observation = Observation(
        states={
            "arm": ArmState(eepose=Pose((0.3, 0, 0.5), (0, 0, 0, 1), "base")),
            "gripper": GripperState(0.8),
        },
        sensors={
            name: ImageFrame(rgb=np.zeros((128, 128, 3), np.uint8))
            for name in ("front_camera", "wrist_camera")
        },
    )
    encoded = encode_observation(observation, spec.environment)
    encoded = {key: value[None] for key, value in encoded.items()}
    assert stacked.contains(encoded)
    action = np.asarray(agent.sample_actions(encoded, seed=jax.random.PRNGKey(1), argmax=True))
    assert action.shape == (7,) and np.isfinite(action).all()
    assert action[-1] in (-1, 0, 1)
    command, effective = decode_action(action, observation, spec.environment)
    assert "arm" in command.targets
    assert effective.shape == (7,) and np.isfinite(effective).all()
    if action[-1]:
        assert command.targets["gripper"].open_fraction == (0 if action[-1] < 0 else 1)

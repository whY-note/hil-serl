import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest


def adapter():
    return importlib.import_module("examples.mrui.adapter")


@pytest.fixture
def spec():
    from mrui.envs import TaskSpec

    return TaskSpec.from_mapping(
        {
            "environment": {
                "arm": "arm",
                "gripper": "gripper",
                "images": [{"device": "camera", "key": "image", "size": [8, 8]}],
            },
            "observations": {
                "states": {
                    key: {"required": True, "max_age_ms": 1000} for key in ("arm", "gripper")
                },
                "sensors": {"camera": {"required": True, "max_age_ms": 1000}},
            },
            "task": {"reward": "manual"},
        }
    )


@pytest.mark.parametrize("reset_timeout_s", [20.0, 30.0, 60.0])
def test_client_uses_task_reset_timeout(spec, monkeypatch, reset_timeout_s):
    from mrui import robot_api

    spec = replace(spec, environment=replace(spec.environment, reset_timeout_s=reset_timeout_s))
    options = {}
    expected_client = object()

    def create_client(**kwargs):
        options.update(kwargs)
        return expected_client

    monkeypatch.setattr(robot_api, "RobotClient", create_client)
    assert adapter().make_client("ipc:///tmp/test-mrui.sock", spec) is expected_client
    assert options["endpoint"] == "ipc:///tmp/test-mrui.sock"
    assert options["task_contract"] == spec.contract()
    assert options["reset_timeout_s"] == reset_timeout_s


def test_plain_options_and_version_two_contract(spec, tmp_path):
    mod = adapter()
    opts = mod.job_options(spec, output_dir=tmp_path)
    assert opts["seed"] == 42 and opts["replay_buffer_capacity"] == 50000
    assert opts["checkpoint_path"] == str(tmp_path / "run")
    assert opts["demo_paths"] == [str(tmp_path / "demos")]
    assert opts["demo_output_path"] == str(tmp_path / "demos")
    assert opts["demo_output_format"] == "episodes"
    assert opts["env_contract"]["version"] == 2
    assert opts["env_contract"]["task"] == spec.contract()
    assert opts["env_contract"]["model"]["observation_horizon"] == 1
    assert opts["setup_mode"] == "single-arm-learned-gripper"
    json.dumps(opts["env_contract"], allow_nan=False)


def test_task_names_separate_default_artifact_paths(spec, tmp_path, monkeypatch):
    mod = adapter()
    monkeypatch.setattr(mod, "HIL_ROOT", tmp_path)
    first = mod.job_options(spec)
    second = mod.job_options(spec, task_name="task02")
    for options, name in ((first, "task01"), (second, "task02")):
        root = tmp_path / "outputs" / "franka_hilserl" / name
        for key, folder in (("checkpoint_path", "run"), ("classifier_path", "classifier"),
                            ("reward_data_path", "reward_data"), ("demo_output_path", "demos")):
            assert options[key] == str(root / folder)
        assert options["demo_paths"] == [str(root / "demos")]
    assert first["env_contract"] == second["env_contract"]


def test_explicit_output_directory_is_the_complete_task_directory(spec, tmp_path):
    options = adapter().job_options(spec, task_name="task02", output_dir=tmp_path)
    assert options["demo_output_path"] == str(tmp_path / "demos")
    assert options["checkpoint_path"] == str(tmp_path / "run")


@pytest.mark.parametrize("name", ["", ".", "..", "../task02", "a/b", "a\\b", "/tmp/task"])
def test_task_name_must_be_one_directory_component(spec, name):
    with pytest.raises(ValueError, match="task_name"):
        adapter().job_options(spec, task_name=name)


@pytest.mark.parametrize("name", ["task01", "task02"])
def test_cli_uses_named_task_for_default_output(spec, tmp_path, monkeypatch, name):
    import mrui.envs
    from examples.mrui import cli

    mod = adapter()
    monkeypatch.setattr(mod, "HIL_ROOT", tmp_path)
    monkeypatch.setattr(mrui.envs.TaskSpec, "from_yaml", lambda path: spec)
    seen = []
    monkeypatch.setattr(mod, "run", lambda mode, spec, options, **kw: seen.append(options) or {})
    cli.main(["collect-demos", "--task-name", name])
    expected = tmp_path / "outputs" / "franka_hilserl" / name / "demos"
    assert seen[0]["demo_output_path"] == str(expected)
    assert seen[0]["task_name"] == name


def test_wrong_service_task_cannot_start_demo_episode(spec, tmp_path, monkeypatch):
    mod = adapter()
    options = mod.job_options(spec, task_name="task02", output_dir=tmp_path)
    closed = []
    monkeypatch.setattr(mod, "make_client", lambda *args: SimpleNamespace(
        metadata={"task_name": "task01"}, close=lambda: closed.append(True),
    ))
    monkeypatch.setattr(mod, "make_environment", lambda *a, **k: pytest.fail("wrong task opened environment"))
    with pytest.raises(ValueError, match="task name"):
        mod.run("collect-demos", spec, options)
    assert closed == [True]


def test_contract_mismatch_and_unlabelled_artifacts_rejected(tmp_path):
    mod = importlib.import_module("examples.mrui.artifacts")
    path = tmp_path / "contract.json"
    mod.ensure_contract(path, {"version": 2}, create=True)
    with pytest.raises(ValueError, match="mismatch"):
        mod.ensure_contract(path, {"version": 1}, create=True)
    assert json.loads(path.read_text()) == {"version": 2}
    demos = tmp_path / "demos.pkl"
    demos.write_bytes(b"preserved")
    with pytest.raises(FileExistsError):
        mod.prepare_artifacts({"env_contract": {}, "demo_output_path": str(demos)}, "collect_demos")
    assert demos.read_bytes() == b"preserved"
    classifier = tmp_path / "classifier"
    classifier.mkdir()
    (classifier / "checkpoint_1").write_bytes(b"old")
    with pytest.raises(ValueError, match="missing.*manifest"):
        mod.prepare_artifacts(
            {"env_contract": {}, "classifier_path": str(classifier)}, "train_reward"
        )


class FakeEnv(gym.Env):
    def __init__(self, observation_space, action_space):
        self.observation_space = observation_space
        self.action_space = action_space
        self.closed = False

    def reset(self, **kwargs):
        return self.observation_space.sample(), {}

    def step(self, action):
        obs = self.observation_space.sample()
        actual = np.ones(self.action_space.shape, np.float32) * 0.25
        return (
            obs,
            1.0,
            True,
            False,
            {
                "executed_action": actual,
                "intervene_action": actual,
                "gripper_penalty": -0.1,
                "label_observation": obs,
            },
        )

    def close(self):
        self.closed = True


def test_single_frame_preserves_actual_action_and_stacks_label(spec):
    mod = adapter()
    env = FakeEnv(*spec.environment.spaces())
    wrapped = mod.SingleFrame(env)
    obs, _ = wrapped.reset()
    assert wrapped.observation_space.contains(obs)
    assert obs["image"].shape == (1, 8, 8, 3)
    obs, _, _, _, info = wrapped.step(np.zeros(7))
    assert wrapped.observation_space.contains(info["label_observation"])
    assert info["grasp_penalty"] == -0.1
    from serl_launcher.training.common import make_transition

    transition = make_transition(obs, np.zeros(7), obs, 1, True, False, info)
    np.testing.assert_array_equal(transition["actions"], np.full(7, 0.25))


@pytest.mark.parametrize("mode", ["collect-demos", "actor"])
@pytest.mark.parametrize("reward", ["manual", "classifier"])
def test_online_episode_prompt_explains_failure_and_reward_controls(spec, mode, reward, capsys):
    import threading

    env = adapter().OperatorPrompt(
        FakeEnv(*spec.environment.spaces()), mode=mode, reward=reward, stop_event=threading.Event()
    )
    env.reset()
    message = capsys.readouterr().err
    assert "Press F" in message and "fail" in message and "reset" in message
    if mode == "actor":
        assert "Enter" in message and "manual" in message and "policy" in message
        assert "release" in message
    if reward == "manual":
        assert "Space" in message and "succeed" in message
    else:
        assert "classifier" in message and "Space" not in message


@pytest.mark.parametrize(
    "mode,method",
    [
        ("learner", "run_learner"),
        ("train-reward", "train_reward"),
        ("collect-reward", "collect_reward"),
        ("collect-demos", "collect_demos"),
        ("actor", "run_actor"),
        ("evaluate", "evaluate"),
    ],
)
def test_dispatch_all_modes_and_offline_boundary(spec, tmp_path, monkeypatch, mode, method):
    mod = adapter()
    opts = mod.job_options(spec, output_dir=tmp_path)
    calls = []
    monkeypatch.setattr(mod, "prepare_artifacts", lambda *args: None)

    def job(*args, **kwargs):
        calls.append((args, kwargs))
        if mode in ("learner", "train-reward"):
            assert len(args) == 2 and args[0]["image"].shape == (1, 8, 8, 3)
        else:
            assert isinstance(args[0], gym.wrappers.RecordEpisodeStatistics)
            assert args[0].reset()[0]["image"].shape == (1, 8, 8, 3)
        return method

    monkeypatch.setattr(mod, "training_api", lambda: SimpleNamespace(**{method: job}))

    def client(*args, **kwargs):
        assert mode not in ("learner", "train-reward"), "offline touched RobotClient"
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(mod, "make_client", client)
    def environment(*args, **kwargs):
        assert kwargs["manual_control"] == (mode in ("collect-demos", "collect-reward"))
        return FakeEnv(*spec.environment.spaces())

    monkeypatch.setattr(mod, "make_environment", environment)
    assert mod.run(mode, spec, opts) == method
    assert len(calls) == 1


def test_classifier_missing_fails_before_client(spec, tmp_path, monkeypatch):
    mod = adapter()
    opts = mod.job_options(spec, output_dir=tmp_path, overrides={"reward": "classifier"})
    monkeypatch.setattr(mod, "make_client", lambda *a, **k: pytest.fail("opened robot"))
    with pytest.raises(FileNotFoundError, match="classifier checkpoint"):
        mod.run("actor", spec, opts)


def test_collect_reward_uses_manual_task_even_for_classifier(spec, tmp_path, monkeypatch):
    mod = adapter()
    from dataclasses import replace

    from mrui.envs.tasks import ManualTask

    spec = replace(spec, task={**spec.task, "reward": "classifier"})
    opts = mod.job_options(spec, output_dir=tmp_path)
    monkeypatch.setattr(
        mod, "training_api", lambda: SimpleNamespace(collect_reward=lambda *a, **k: "ok")
    )
    monkeypatch.setattr(mod, "make_client", lambda *a, **k: SimpleNamespace(close=lambda: None))

    def build(*args, **kwargs):
        assert isinstance(kwargs["task"], ManualTask)
        return FakeEnv(*spec.environment.spaces())

    monkeypatch.setattr(mod, "make_environment", build)
    assert mod.run("collect-reward", spec, opts) == "ok"


def test_cli_help_is_hardware_and_jax_free():
    import os
    import subprocess

    script = "from examples.mrui.cli import parser; parser().format_help(); import sys; assert not any(x.startswith(('mrui.runtime', 'mrui.device', 'jax', 'franka', 'pyrealsense2')) for x in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=os.environ, check=False
    )
    assert result.returncode == 0, result.stderr


def test_classifier_built_before_robot_and_env(spec, tmp_path, monkeypatch):
    mod = adapter()
    opts = mod.job_options(spec, output_dir=tmp_path, overrides={"reward": "classifier"})
    order = []
    task = object()
    monkeypatch.setattr(mod, "prepare_artifacts", lambda *a: None)
    monkeypatch.setattr(mod, "training_api", lambda: SimpleNamespace(evaluate=lambda *a, **k: None))
    monkeypatch.setattr(mod, "ClassifierTask", lambda *a: order.append("task") or task)
    monkeypatch.setattr(
        mod, "make_client", lambda *a: order.append("client") or SimpleNamespace(close=lambda: None)
    )

    def env(*args, **kwargs):
        assert kwargs["task"] is task
        order.append("env")
        return FakeEnv(*spec.environment.spaces())

    monkeypatch.setattr(mod, "make_environment", env)
    mod.run("evaluate", spec, opts)
    assert order == ["task", "client", "env"]


def test_real_collection_preserves_stacked_images_and_action(spec, tmp_path, monkeypatch):
    mod = adapter()
    import pickle

    opts = mod.job_options(
        spec, output_dir=tmp_path, overrides={"max_steps": 1, "successes_needed": 1}
    )
    monkeypatch.setattr(mod, "make_client", lambda *a: SimpleNamespace(close=lambda: None))
    env = FakeEnv(*spec.environment.spaces())
    monkeypatch.setattr(mod, "make_environment", lambda *a, **k: env)
    result = mod.run("collect-demos", spec, opts)
    assert env.closed and result["transitions"] == 1
    path = Path(result["path"]) / "episode_000001.pkl"
    with path.open("rb") as stream:
        (transition,) = pickle.load(stream)["transitions"]
    assert transition["observations"]["image"].shape == (1, 8, 8, 3)
    np.testing.assert_array_equal(transition["actions"], np.full(7, 0.25))
    assert transition["grasp_penalty"] == -0.1
    assert (Path(result["path"]) / "mrui_contract.json").is_file()
    before = path.read_bytes()
    mod.run("collect-demos", spec, opts)
    assert path.read_bytes() == before
    assert (Path(result["path"]) / "episode_000002.pkl").is_file()


@pytest.mark.parametrize("damage", ["mismatch", "missing"])
def test_collection_contract_rejected_before_robot_client(spec, tmp_path, monkeypatch, damage):
    mod = adapter()
    from examples.mrui.artifacts import prepare_artifacts

    opts = mod.job_options(spec, output_dir=tmp_path)
    prepare_artifacts(opts, "collect_demos")
    path = Path(opts["demo_output_path"])
    # Merely having data must not let a missing manifest claim a new identity.
    (path / "episode_000001.pkl").write_bytes(b"preserved")
    manifest = path / "mrui_contract.json"
    if damage == "mismatch":
        manifest.write_text(json.dumps({"different": True}))
    else:
        manifest.unlink()
    monkeypatch.setattr(mod, "make_client", lambda *a, **k: pytest.fail("opened robot"))
    with pytest.raises(ValueError, match="contract"):
        mod.run("collect-demos", spec, opts)
    assert (path / "episode_000001.pkl").read_bytes() == b"preserved"


def test_learner_accepts_directory_and_legacy_files_and_checks_each_contract(spec, tmp_path):
    from examples.mrui.artifacts import ensure_contract, prepare_artifacts

    opts = adapter().job_options(spec, output_dir=tmp_path)
    prepare_artifacts(opts, "collect_demos")
    legacy = tmp_path / "old.pkl"
    legacy.write_bytes(b"preserved")
    ensure_contract(str(legacy) + ".contract.json", opts["env_contract"], create=True)
    opts["demo_paths"].append(str(legacy))
    prepare_artifacts(opts, "learner")
    (tmp_path / "demos" / "mrui_contract.json").write_text('{}')
    with pytest.raises(ValueError, match="mismatch"):
        prepare_artifacts(opts, "learner")


def test_cli_passes_overrides_and_restores_signals(spec, tmp_path, monkeypatch, capsys):
    cli = importlib.import_module("examples.mrui.cli")
    mod = adapter()
    import signal

    import mrui.envs

    monkeypatch.setattr(mrui.envs.TaskSpec, "from_yaml", lambda path: spec)
    before = signal.getsignal(signal.SIGINT)

    def run(mode, loaded_spec, options, **kwargs):
        assert mode == "learner" and loaded_spec is spec
        assert options["max_steps"] == 3 and options["batch_size"] == 2
        assert options["resume"] is True and options["debug"] is False
        assert options["encoder_type"] == "resnet"
        assert kwargs["endpoint"] == "ipc:///tmp/test-mrui.sock"
        return {"steps": 3}

    monkeypatch.setattr(mod, "run", run)
    result = cli.main(
        [
            "learner",
            "--task-config",
            "offline.yaml",
            "--output-dir",
            str(tmp_path),
            "--max-steps",
            "3",
            "--batch-size",
            "2",
            "--encoder-type",
            "resnet",
            "--endpoint",
            "ipc:///tmp/test-mrui.sock",
            "--resume",
            "--no-debug",
        ]
    )
    assert result == {"steps": 3} and '"steps": 3' in capsys.readouterr().out
    assert signal.getsignal(signal.SIGINT) == before


def test_offline_dispatch_does_not_import_robot_api(spec, tmp_path, monkeypatch):
    mod = adapter()
    import builtins

    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.startswith(("mrui.robot_api", "mrui.runtime", "panda_py", "pyrealsense2")):
            pytest.fail("offline imported " + name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(
        mod, "training_api", lambda: SimpleNamespace(run_learner=lambda *a, **k: "offline")
    )
    opts = mod.job_options(spec, output_dir=tmp_path, overrides={"demo_paths": []})
    assert mod.run("learner", spec, opts) == "offline"


def test_missing_evaluation_policy_and_reward_data_rejected(spec, tmp_path):
    mod = adapter()
    opts = mod.job_options(spec, output_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="policy checkpoint"):
        mod.run("evaluate", spec, opts)
    data = tmp_path / "reward_data"
    data.mkdir()
    (data / "old.pkl").write_bytes(b"keep")
    with pytest.raises(ValueError, match="missing.*manifest"):
        mod.run("collect-reward", spec, opts)
    assert not (data / "mrui_contract.json").exists()

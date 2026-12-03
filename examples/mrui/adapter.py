"""Adapt MRUI task specifications and RobotClient to HIL-SERL jobs.

No learning framework, robot client, Runtime, or driver is loaded on import.
"""

import sys
import threading
from pathlib import Path

import gymnasium as gym
import numpy as np

from examples.experiments.mrui_franka_dh_keyboard.config import DEFAULT_OPTIONS
from mrui.core.errors import SessionStopped
from mrui.core.lifecycle import cleanup
from mrui.core.validation import thaw
from mrui.envs.tasks import ManualTask, TaskResult

from . import DEFAULT_ENDPOINT, HIL_ROOT, MODES
from .artifacts import prepare_artifacts


def job_options(spec, *, task_name="task01", output_dir=None, overrides=None):
    """Derive model ABI and paths from a plain task spec without hardware access."""
    if not isinstance(task_name, str):
        raise TypeError("task_name must be a directory name")
    if not task_name.strip() or task_name in (".", "..") or any(
        character in task_name for character in ("/", "\\", "\x00")
    ):
        raise ValueError("task_name must be one directory name, such as task01")
    root = (
        Path(output_dir or HIL_ROOT / "outputs" / "franka_hilserl" / task_name)
        .expanduser().absolute()
    )
    result = dict(DEFAULT_OPTIONS)
    result.update(
        checkpoint_path=str(root / "run"),
        classifier_path=str(root / "classifier"),
        reward_data_path=str(root / "reward_data"),
        demo_output_path=str(root / "demos"),
        demo_paths=[str(root / "demos")],
    )
    result.update(overrides or {})
    images = [entry["key"] for entry in spec.environment.images]
    if not images:
        raise ValueError("HIL-SERL requires at least one declared environment image")
    classifier_keys = list(result.get("classifier_keys", images))
    if not classifier_keys or any(key not in images for key in classifier_keys):
        raise ValueError("classifier_keys must be nonempty declared environment images")
    model = {
        "encoder_type": result["encoder_type"],
        "classifier_keys": classifier_keys,
        "setup_mode": "single-arm-learned-gripper"
        if spec.environment.gripper
        else "single-arm-fixed-gripper",
        "observation_horizon": 1,
    }
    result.update(
        task_name=task_name,
        demo_output_format="episodes",
        image_keys=images,
        classifier_keys=classifier_keys,
        setup_mode=model["setup_mode"],
        task=thaw(spec.task),
        reward=result.get("reward", spec.task["reward"]),
        env_contract={"version": 2, "task": spec.contract(), "model": model},
    )
    return result


def training_api():
    try:
        from serl_launcher import training
    except ImportError as error:
        raise RuntimeError(
            "Install the HIL-SERL serl_launcher package and its training "
            "requirements; see docs/mrui.md"
        ) from error
    return training


def stacked_space(space):
    if isinstance(space, gym.spaces.Dict):
        return gym.spaces.Dict({key: stacked_space(value) for key, value in space.spaces.items()})
    return gym.spaces.Box(space.low[None], space.high[None], dtype=space.dtype)


class SingleFrame(gym.ObservationWrapper):
    """Keep the established time dimension and transition metadata ABI."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = stacked_space(env.observation_space)

    def observation(self, observation):
        return {key: value[None] for key, value in observation.items()}

    def step(self, action):
        if callable(action):
            select_action = action
            def action(observation):
                return select_action(self.observation(observation))
        obs, reward, terminated, truncated, info = self.env.step(action)
        # Canonical commands contain read-only mappings. Store portable metadata
        # rather than SDK/schema objects in HIL-SERL transitions and statistics.
        info = thaw(info)
        if "gripper_penalty" in info:
            info["grasp_penalty"] = info["gripper_penalty"]
        if "action_observation" in info:
            info["action_observation"] = self.observation(info["action_observation"])
        if "label_observation" in info:
            info["label_observation"] = self.observation(info["label_observation"])
        return self.observation(obs), reward, terminated, truncated, info


class OperatorPrompt(gym.Wrapper):
    """Notify the operator only after a successful, uncancelled episode reset."""

    def __init__(self, env, *, mode, reward, stop_event):
        super().__init__(env)
        self.mode = mode
        self.stop_event = stop_event
        task_controls = (
            "Press Space when the task succeeds."
            if reward == "manual"
            else "Success is determined by the reward classifier."
        ) + " Press F to fail and end the episode; the next episode resets automatically."
        self.message = {
            "collect-reward": "Episode started. You can start teleoperating and labeling reward samples. Hold Space for success; release it for failure.",
            "collect-demos": "Episode started. You can start demonstrating. " + task_controls,
            "actor": "Episode started. Policy execution is about to start. Press Enter to toggle manual control and policy control; manual control stays active when you release direction keys. " + task_controls,
            "evaluate": "Episode started. Policy evaluation is about to start.",
        }[mode]

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        if not self.stop_event.is_set():
            print(f"[MRUI/{self.mode}] {self.message}", file=sys.stderr, flush=True)
        return result


class ClassifierTask:
    def __init__(self, observation_space, options):
        cache = Path("~/.serl/resnet10_params.pkl").expanduser()
        if not cache.is_file():
            raise FileNotFoundError(
                f"pretrained ResNet weights missing: {cache}; prepare the cache first"
            )
        import jax

        from serl_launcher.networks.reward_classifier import load_classifier_func

        self.classifier = load_classifier_func(
            key=jax.random.PRNGKey(options["seed"]),
            sample=stacked_space(observation_space).sample(),
            image_keys=options["classifier_keys"],
            checkpoint_path=options["classifier_path"],
        )
        self.threshold = options["task"]["confidence_threshold"]

    def reset(self):
        pass

    def evaluate(self, observation, *, label=False):
        logit = float(
            np.asarray(
                self.classifier({key: value[None] for key, value in observation.items()})
            ).reshape(-1)[0]
        )
        if not np.isfinite(logit):
            raise ValueError("reward classifier returned a nonfinite logit")
        probability = 1 / (1 + np.exp(-np.clip(logit, -80, 80)))
        success = bool(probability > self.threshold)
        return TaskResult(float(success), success, success)


def make_client(endpoint, spec):
    from mrui.robot_api import RobotClient

    return RobotClient(
        endpoint=endpoint,
        task_contract=spec.contract(),
        reset_timeout_s=spec.environment.reset_timeout_s,
    )


def make_environment(client, spec, **kwargs):
    from mrui.envs import MRUIGymEnv

    return MRUIGymEnv(client, spec, **kwargs)


def run(mode, spec, options, *, endpoint=DEFAULT_ENDPOINT, stop_event=None, instruction=None):
    """Dispatch a job; offline modes receive only stacked spaces, never a client."""
    if mode not in MODES:
        raise ValueError(f"unknown MRUI job: {mode}")
    job = mode.replace("-", "_")
    event = stop_event if stop_event is not None else threading.Event()
    prepare_artifacts(options, job)
    training = training_api()
    observation_space, action_space = spec.environment.spaces()
    if mode in ("learner", "train-reward"):
        function = training.run_learner if mode == "learner" else training.train_reward
        return function(
            stacked_space(observation_space), action_space, options=options, stop_event=event
        )
    task = (
        ClassifierTask(observation_space, options)
        if options["reward"] == "classifier" and mode != "collect-reward"
        else ManualTask()
    )
    client = make_client(endpoint, spec)
    wrapped = None
    primary = None
    try:
        service_task = getattr(client, "metadata", {}).get("task_name")
        if service_task is not None and service_task != options.get("task_name", "task01"):
            raise ValueError(
                f"robot service task name {service_task!r} differs from client task name "
                f"{options.get('task_name', 'task01')!r}; use the same --task-name on both terminals"
            )
        env = make_environment(
            client, spec, stop_event=event, task=task, instruction=instruction,
            manual_control=mode in ("collect-demos", "collect-reward"),
        )
        wrapped = gym.wrappers.RecordEpisodeStatistics(
            OperatorPrompt(SingleFrame(env), mode=mode, reward=options["reward"], stop_event=event)
        )
        method = {
            "actor": "run_actor",
            "evaluate": "evaluate",
            "collect-demos": "collect_demos",
            "collect-reward": "collect_reward",
        }[mode]
        return getattr(training, method)(wrapped, options=options, stop_event=event)
    except SessionStopped as error:
        if event.is_set():
            return {"cancelled": True}
        primary = error
        raise
    except BaseException as error:
        primary = error
        raise
    finally:
        cleanup(((wrapped.close if wrapped is not None else client.close),), primary)

"""Real MRUI Gym failure transitions flow through collection and actor jobs."""

import pickle
import sys
import threading
from types import SimpleNamespace

import gymnasium as gym
from mrui.envs import MRUIGymEnv, TaskSpec
from mrui.schema.common import Pose
from mrui.schema.observation import ArmState, Observation

from examples.mrui.adapter import SingleFrame

CONTRACT = {"version": 2, "task": {"name": "failure-integration"}}


def observation(x):
    return Observation(states={"arm": ArmState(eepose=Pose((x, 0, 0), (0, 0, 0, 1), "base"))})


class FailureThenSuccessClient:
    """Robot transport boundary: the first completed action reports operator F."""

    def __init__(self, before_second_reset):
        self.before_second_reset = before_second_reset
        self.resets = 0
        self.closed = False
        self.ends = 0

    def reset(self, *, instruction=None):
        if self.resets == 1:
            self.before_second_reset()
        self.resets += 1
        return observation(0), {}

    def read(self):
        return observation(0.1), {"reference_id": "fresh", "control_mode": "policy", "control_epoch": self.resets}

    def step(self, action, *, reference_id, expected_control_mode=None, expected_control_epoch=None):
        assert reference_id == "fresh"
        return observation(action.targets["arm"].pose.position_m[0]), {
            "submitted_action": action, "is_intervention": False,
            "episode_failed": self.resets == 1, "label": 1,
        }

    def end_episode(self):
        self.ends += 1

    def close(self):
        self.closed = True


def environment(client):
    spec = TaskSpec.from_mapping({
        "environment": {"arm": "arm"},
        "observations": {"states": {"arm": {"required": True, "max_age_ms": 100}}},
        # F at the last permitted step must be a failure, never a timeout.
        "task": {"max_episode_steps": 1},
    })
    return gym.wrappers.RecordEpisodeStatistics(SingleFrame(MRUIGymEnv(client, spec)))


def read_packet(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def test_gym_failure_is_saved_before_collector_automatically_resets(tmp_path):
    from serl_launcher.training import collect_demos

    def before_reset():
        packet = read_packet(tmp_path / "episode_000001.pkl")
        assert packet["outcome"] == "failure"
        transition = packet["transitions"][0]
        assert transition["dones"] and transition["masks"] == 0.
        assert transition["rewards"] == 0.
        assert transition["infos"]["succeed"] is False
        assert transition["infos"]["label"] == 0

    client = FailureThenSuccessClient(before_reset)
    result = collect_demos(environment(client), options={
        "demo_output_path": str(tmp_path), "demo_output_format": "episodes",
        "env_contract": CONTRACT, "episodes": 2, "successes_needed": 0,
    }, stop_event=threading.Event())
    assert result["episodes"] == 2 and result["successes"] == 1
    assert client.resets == client.ends == 2 and client.closed
    assert read_packet(tmp_path / "episode_000002.pkl")["outcome"] == "success"


def test_gym_failure_enters_actor_replay_and_zero_success_stats_before_reset(tmp_path, monkeypatch):
    from serl_launcher.training import rl

    stores = []
    stats = []

    class Queue:
        def __init__(self, capacity):
            self.rows = []
            stores.append(self)

        def insert(self, transition):
            self.rows.append(transition)

    class Trainer:
        def recv_network_callback(self, callback):
            pass

        def update(self):
            return True

        def request(self, kind, payload):
            if kind == "validate-env":
                return {"accepted": True}
            if "environment" in payload:
                stats.append(payload["environment"])
            return {}

    def before_reset():
        transition = stores[0].rows[0]
        assert transition["dones"] and transition["masks"] == 0.
        assert transition["rewards"] == 0.

    monkeypatch.setitem(sys.modules, "jax", SimpleNamespace(random=SimpleNamespace(PRNGKey=lambda seed: seed)))
    monkeypatch.setitem(sys.modules, "agentlace.data.data_store", SimpleNamespace(QueuedDataStore=Queue))
    monkeypatch.setattr(rl, "create_agent", lambda *args, **kwargs: object())
    monkeypatch.setattr(rl, "_restore", lambda agent, options: (agent, 0))
    monkeypatch.setattr(rl, "_connect_client", lambda *args: Trainer())
    monkeypatch.setattr(rl, "_close_client", lambda client: None)
    client = FailureThenSuccessClient(before_reset)
    result = rl.run_actor(environment(client), options={
        "checkpoint_path": str(tmp_path), "env_contract": CONTRACT,
        "random_steps": 2, "max_steps": 2, "episodes": 2,
    }, stop_event=threading.Event())
    assert result["episodes"] == result["steps"] == 2
    # Reporting is asynchronous; final drain must preserve both episode reports.
    assert stats[0]["succeed"] is False and stats[0]["label"] == 0
    assert stats[0]["episode"]["return"] == 0.
    assert client.resets == client.ends == 2 and client.closed
    assert [row["rewards"] for row in stores[0].rows] == [0., 1.]
    saved = read_packet(tmp_path / "buffer" / "transitions_1.pkl")
    assert saved[0]["dones"] and saved[0]["masks"] == 0. and saved[0]["rewards"] == 0.

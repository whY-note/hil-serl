"""Exercise the real Actor and Gym wrappers without GPU or robot hardware."""
import sys
import threading
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from examples.mrui.adapter import OperatorPrompt, SingleFrame

from mrui.envs import MRUIGymEnv, TaskSpec
from mrui.schema.common import Pose
from mrui.schema.observation import ArmState, ImageFrame, Observation


class Client:
    def __init__(self, mode):
        self.mode = mode
        self.reads = self.steps = self.ends = 0
        self.closed = False

    def observation(self, x):
        return Observation(states={'arm': ArmState(eepose=Pose((x, 0, 0), (0, 0, 0, 1), 'base'))},
            sensors={'camera': ImageFrame(rgb=np.full((8, 8, 3), self.reads, np.uint8))})

    def reset(self, *, instruction=None):
        return self.observation(0), {'control_mode': self.mode, 'control_epoch': 1}

    def read(self):
        self.reads += 1
        return self.observation(self.reads / 100), {
            'reference_id': self.reads, 'control_mode': self.mode, 'control_epoch': 1,
        }

    def step(self, action, *, reference_id, **kwargs):
        self.steps += 1
        return self.observation(.2), {'submitted_action': action, 'label': None,
            'is_intervention': self.mode == 'manual', 'control_mode': self.mode, 'control_epoch': 1}

    def end_episode(self):
        self.ends += 1

    def close(self):
        self.closed = True


@pytest.mark.parametrize('random_steps', [0, 2])
@pytest.mark.parametrize('mode,expected_calls', [('manual', 0), ('policy', 2)])
def test_actor_defers_sampling_and_records_fresh_stacked_observation(tmp_path, monkeypatch, mode, expected_calls, random_steps):
    from serl_launcher.training import rl
    calls, stores, stats = [], [], []
    class Queue:
        def __init__(self, capacity):
            self.rows = []
            stores.append(self)
        def insert(self, row):
            self.rows.append(row)
    class Agent:
        state = SimpleNamespace(params={}, replace=lambda **kwargs: Agent.state)
        def replace(self, **kwargs):
            return self
        def sample_actions(self, *, observations, **kwargs):
            calls.append(observations)
            assert observations['state'].shape[0] == 1
            assert observations['image'].shape == (1, 8, 8, 3)
            return np.array([.5, 0, 0, 0, 0, 0])
    class Trainer:
        def recv_network_callback(self, callback):
            callback({})
        def update(self):
            return True
        def request(self, kind, payload):
            stats.append(payload)
            return {}
    monkeypatch.setitem(sys.modules, 'jax', SimpleNamespace(
        random=SimpleNamespace(PRNGKey=lambda seed: seed, split=lambda key: (key + 1, key)),
        device_get=lambda x: x, device_put=lambda x: x))
    monkeypatch.setitem(sys.modules, 'agentlace.data.data_store', SimpleNamespace(QueuedDataStore=Queue))
    monkeypatch.setattr(rl, 'create_agent', lambda *a, **kw: Agent())
    monkeypatch.setattr(rl, '_restore', lambda agent, opts: (agent, 0))
    monkeypatch.setattr(rl, '_connect_client', lambda *a: Trainer())
    monkeypatch.setattr(rl, '_close_client', lambda *a: None)
    spec = TaskSpec.from_mapping({'environment': {'arm': 'arm',
        'images': [{'device': 'camera', 'key': 'image', 'size': [8, 8]}]},
        'observations': {'states': {'arm': {'required': True, 'max_age_ms': 100}},
            'sensors': {'camera': {'required': True, 'max_age_ms': 100}}},
        'task': {'max_episode_steps': 2}})
    client = Client(mode)
    stop = threading.Event()
    env = gym.wrappers.RecordEpisodeStatistics(OperatorPrompt(SingleFrame(
        MRUIGymEnv(client, spec)), mode='actor', reward='manual', stop_event=stop))
    def random_action():
        assert mode == 'policy', 'manual control must also skip random exploration sampling'
        return np.array([.5, 0, 0, 0, 0, 0])
    monkeypatch.setattr(env.action_space, 'sample', random_action)
    result = rl.run_actor(env, options={'max_steps': 2, 'random_steps': random_steps, 'checkpoint_path': str(tmp_path)}, stop_event=stop)
    assert result['steps'] == client.steps == 2
    assert len(calls) == (0 if random_steps else expected_calls)
    assert len(stores[0].rows) == 2
    assert len(stores[1].rows) == (2 if mode == 'manual' else 0)
    first = stores[0].rows[0]
    assert first['observations']['state'].shape[0] == 1
    assert first['observations']['image'].shape == (1, 8, 8, 3)
    np.testing.assert_array_equal(first['observations']['image'], 1)
    assert first['observations']['state'][0, 0] == pytest.approx(.01)
    assert first['next_observations']['state'][0, 0] == pytest.approx(.2)
    np.testing.assert_allclose(first['actions'], np.zeros(6) if mode == 'manual' else [.5, 0, 0, 0, 0, 0], atol=1e-6)
    assert 'episode' in stats[0]['environment']
    assert stats[0]['environment']['episode']['length'] == 2
    assert client.closed and client.ends == 1


def test_generic_actor_cancellation_while_waiting_for_policy_returns_cleanly(monkeypatch):
    from serl_launcher.training import rl
    from test_callable_training import TinyEnv

    class StopOnWait(threading.Event):
        def wait(self, timeout=None):
            self.set()
            return True

    class Queue:
        def __init__(self, capacity):
            pass
        def insert(self, row):
            pass

    class Trainer:
        def recv_network_callback(self, callback):
            pass  # Never publish an initial policy.
        def update(self):
            pass
        def request(self, *args):
            return {}

    stop = StopOnWait()
    env = TinyEnv([(False, False, {})])
    monkeypatch.setitem(sys.modules, 'jax', SimpleNamespace(random=SimpleNamespace(PRNGKey=lambda seed: seed)))
    monkeypatch.setitem(sys.modules, 'agentlace.data.data_store', SimpleNamespace(QueuedDataStore=Queue))
    monkeypatch.setattr(rl, 'create_agent', lambda *a, **kw: object())
    monkeypatch.setattr(rl, '_restore', lambda agent, opts: (agent, 0))
    monkeypatch.setattr(rl, '_connect_client', lambda *a: Trainer())
    monkeypatch.setattr(rl, '_close_client', lambda *a: None)
    result = rl.run_actor(env, options={'random_steps': 1, 'max_steps': 2}, stop_event=stop)
    assert result == {'steps': 1, 'episodes': 0, 'cancelled': True}
    assert env.closed and env.index == 1

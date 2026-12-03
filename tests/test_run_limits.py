"""Budget behavior without robot hardware or model training."""
import pickle
import threading
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from test_callable_training import TinyEnv


class GuardedEnv(TinyEnv):
    """Fail promptly if a broken budget would otherwise run forever."""
    def __init__(self, steps=None, *, stop_after=None):
        super().__init__(steps)
        self.stop_after = stop_after
        self.stop = threading.Event()

    def step(self, action):
        assert self.index < 30, 'budget failed to stop the job'
        result = super().step(action)
        if self.stop_after and self.index >= self.stop_after:
            self.stop.set()
        return result


@pytest.mark.parametrize('job', ['collect_demos', 'collect_reward'])
def test_episode_budget_counts_success_failure_and_truncation(job, tmp_path):
    from serl_launcher import training
    env = GuardedEnv([
        (True, False, {'succeed': True, 'label': 1}),
        (True, False, {'succeed': False, 'label': 0}),
        (False, True, {'succeed': False, 'label': 0}),
    ])
    result = getattr(training, job)(env, options={
        'episodes': 3, 'max_steps': 0, 'successes_needed': 0,
        'demo_output_path': str(tmp_path / 'demos.pkl'),
        'reward_data_path': str(tmp_path),
    }, stop_event=env.stop)
    assert result['episodes'] == 3 and result['steps'] == 3
    assert result['successes'] == 1
    assert env.resets == 3 and env.closed
    if job == 'collect_demos':
        with open(result['path'], 'rb') as stream:
            assert len(pickle.load(stream)) == 1
    else:
        assert result['failures'] == 2


@pytest.mark.parametrize('job', ['collect_demos', 'collect_reward'])
@pytest.mark.parametrize('budget', [{'max_steps': 2}, {'successes_needed': 2}])
def test_explicit_collection_caps_stop_without_an_extra_reset(job, budget, tmp_path):
    from serl_launcher import training
    env = GuardedEnv([(True, False, {'succeed': True, 'label': 1})])
    result = getattr(training, job)(env, options={
        'episodes': 10, 'max_steps': 0, 'successes_needed': 0, **budget,
        'demo_output_path': str(tmp_path / 'demos.pkl'),
        'reward_data_path': str(tmp_path),
    }, stop_event=env.stop)
    assert result['steps'] == 2 and env.resets == 2 and env.closed


@pytest.mark.parametrize('job', ['collect_demos', 'collect_reward'])
def test_unlimited_collection_continues_until_cancelled_and_flushes(job, tmp_path):
    from serl_launcher import training
    env = GuardedEnv([(True, False, {'succeed': True, 'label': 1})], stop_after=4)
    result = getattr(training, job)(env, options={
        'episodes': 0, 'max_steps': 0, 'successes_needed': 0,
        'demo_output_path': str(tmp_path / 'demos.pkl'),
        'reward_data_path': str(tmp_path),
    }, stop_event=env.stop)
    assert result['steps'] == 4 and result['episodes'] == 4
    assert result['cancelled'] and result['successes'] == 4
    assert env.resets == 4 and env.closed


def test_episode_budget_waits_for_complete_multistep_episode(tmp_path):
    from serl_launcher.training import collect_demos
    env = GuardedEnv([(False, False, {'succeed': False}),
                      (True, False, {'succeed': True})])
    result = collect_demos(env, options={
        'episodes': 2, 'max_steps': 0, 'successes_needed': 0,
        'demo_output_path': str(tmp_path / 'demos.pkl'),
    }, stop_event=env.stop)
    assert result['episodes'] == 2 and result['steps'] == 4
    assert result['transitions'] == 4 and env.resets == 2


def test_interrupted_partial_demo_is_excluded_from_episode_count(tmp_path):
    from serl_launcher.training import collect_demos
    env = GuardedEnv([(False, False, {'succeed': False})], stop_after=3)
    result = collect_demos(env, options={
        'episodes': 0, 'max_steps': 0, 'successes_needed': 0,
        'demo_output_path': str(tmp_path / 'demos.pkl'),
    }, stop_event=env.stop)
    assert result['steps'] == 3 and result['episodes'] == 0
    assert result['transitions'] == 0 and env.closed


class State(SimpleNamespace):
    def replace(self, **kwargs):
        return State(**{**self.__dict__, **kwargs})


class Agent:
    state = State(params={})

    def replace(self, **kwargs):
        self.__dict__.update(kwargs)
        return self

    def sample_actions(self, **kwargs):
        return np.zeros(2, np.float32)


class Client:
    def recv_network_callback(self, callback):
        callback({})

    def request(self, *args):
        return {}

    def update(self):
        pass


@pytest.mark.parametrize('limit,stop_after,expected', [(3, None, 3), (0, 4, 4)])
def test_actor_unlimited_steps_and_optional_episode_budget(limit, stop_after, expected):
    from serl_launcher.training import run_actor
    env = GuardedEnv([(False, True, {'succeed': False})], stop_after=stop_after)
    with mock.patch('serl_launcher.training.rl.create_agent', return_value=Agent()), \
         mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
         mock.patch('serl_launcher.training.rl._close_client'):
        result = run_actor(env, options={'max_steps': 0, 'episodes': limit}, stop_event=env.stop)
    assert result['steps'] == expected and result['episodes'] == expected
    assert env.resets == expected and env.closed


def test_resumed_actor_episode_budget_is_per_invocation(tmp_path):
    from serl_launcher.training import run_actor
    directory = tmp_path / 'buffer'
    directory.mkdir()
    (directory / 'transitions_42.pkl').write_bytes(pickle.dumps([]))
    env = GuardedEnv()
    with mock.patch('serl_launcher.training.rl.create_agent', return_value=Agent()), \
         mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
         mock.patch('serl_launcher.training.rl._close_client'):
        result = run_actor(env, options={
            'checkpoint_path': str(tmp_path), 'resume': True, 'max_steps': 0, 'episodes': 2,
        }, stop_event=env.stop)
    assert result['steps'] == result['episodes'] == 2
    assert env.resets == 2 and env.closed
    assert (directory / 'transitions_44.pkl').exists()


def test_evaluation_keeps_finite_trajectory_count_with_unlimited_steps():
    from serl_launcher.training import evaluate
    env = GuardedEnv()
    with mock.patch('serl_launcher.training.rl.create_agent', return_value=Agent()), \
         mock.patch('serl_launcher.training.rl._require_evaluation_checkpoint'):
        result = evaluate(env, options={'max_steps': 0, 'eval_n_trajs': 2}, stop_event=env.stop)
    assert result['steps'] == result['episodes'] == 2 and env.closed


def test_negative_episode_budget_is_rejected():
    from serl_launcher.training.common import normalize_options
    with pytest.raises(ValueError, match='episodes'):
        normalize_options({'episodes': -1})


def test_mrui_defaults_and_cli_forward_episode_budget(tmp_path, monkeypatch):
    import mrui.envs
    from examples.mrui import cli
    from examples.mrui import adapter
    from test_mrui_adapter import spec as spec_fixture
    spec = spec_fixture.__wrapped__()
    opts = adapter.job_options(spec, output_dir=tmp_path)
    assert opts['max_steps'] == opts['episodes'] == opts['successes_needed'] == 0
    monkeypatch.setattr(mrui.envs.TaskSpec, 'from_yaml', lambda path: spec)
    seen = []
    def run(mode, spec, options, **kwargs):
        seen.append(options)
        return {}
    monkeypatch.setattr(adapter, 'run', run)
    cli.main(['collect-demos', '--episodes', '3', '--output-dir', str(tmp_path)])
    assert seen[0]['episodes'] == 3 and seen[0]['max_steps'] == 0


@pytest.mark.parametrize('mode', ['learner', 'train-reward'])
def test_cli_rejects_episode_limit_for_offline_jobs(mode):
    from examples.mrui.cli import main
    with pytest.raises(SystemExit) as caught:
        main([mode, '--episodes', '3'])
    assert caught.value.code == 2


def test_unlimited_learner_updates_until_cancelled_and_saves(tmp_path):
    from itertools import repeat
    import jax
    from serl_launcher.training import run_learner
    stop = threading.Event()
    class UpdatingAgent(Agent):
        updates = 0
        def update(self, batch, **kwargs):
            self.updates += 1
            if self.updates == 3:
                stop.set()
            return self, {}
    class Buffer(list):
        def __init__(self, *args, **kwargs):
            super().__init__([{}])
        def get_iterator(self, **kwargs):
            return repeat({})
    class Server:
        def __init__(self, *args, **kwargs):
            pass
        def register_data_store(self, *args):
            pass
        def start(self, **kwargs):
            pass
        def publish_network(self, params):
            pass
    agent = UpdatingAgent()
    env = TinyEnv()
    with mock.patch('serl_launcher.training.rl.create_agent', return_value=agent), \
         mock.patch('jax.tree_util.tree_map', side_effect=lambda fn, value: value), \
         mock.patch('jax.device_put', side_effect=lambda value, device: value), \
         mock.patch('agentlace.trainer.TrainerServer', Server), \
         mock.patch('serl_launcher.data.data_store.MemoryEfficientReplayBufferDataStore', Buffer), \
         mock.patch('serl_launcher.training.rl._wait_for_replay', return_value=True), \
         mock.patch('serl_launcher.training.rl._close_server'), \
         mock.patch('flax.training.checkpoints.save_checkpoint') as save:
        result = run_learner(env.observation_space, env.action_space, options={
            'max_steps': 0, 'cta_ratio': 1, 'batch_size': 2,
            'checkpoint_path': str(tmp_path),
        }, stop_event=stop)
    assert result['updates'] == result['steps'] == 3 and result['cancelled']
    save.assert_called_once()
    assert save.call_args.kwargs['step'] == 2


def test_resumed_actor_at_step_budget_exits_without_reset_or_policy_wait(tmp_path):
    from serl_launcher.training import run_actor
    directory = tmp_path / 'buffer'
    directory.mkdir()
    (directory / 'transitions_42.pkl').write_bytes(pickle.dumps([]))
    env = GuardedEnv()
    with mock.patch('serl_launcher.training.rl.create_agent', return_value=Agent()), \
         mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()) as connect, \
         mock.patch('serl_launcher.training.rl._close_client'):
        result = run_actor(env, options={
            'checkpoint_path': str(tmp_path), 'resume': True, 'max_steps': 43,
        }, stop_event=env.stop)
    assert result['steps'] == result['episodes'] == 0 and env.closed
    assert env.resets == 0
    connect.assert_not_called()

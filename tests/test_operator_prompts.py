"""Operator readiness notifications after actual successful reset."""
import threading
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from test_mrui_adapter import FakeEnv
from test_mrui_adapter import spec as spec


@pytest.mark.parametrize('mode,reward,expected,absent', [
    ('collect-reward', 'classifier', 'You can start teleoperating and labeling reward samples', 'reward classifier'),
    ('collect-demos', 'manual', 'Press Space when the task succeeds', 'reward classifier'),
    ('collect-demos', 'classifier', 'Success is determined by the reward classifier', 'Press Space when the task succeeds'),
    ('actor', 'manual', 'Policy execution is about to start', 'You can start demonstrating'),
    ('evaluate', 'classifier', 'Policy evaluation is about to start', 'You can start demonstrating'),
])
def test_each_reset_prints_mode_prompt_only_after_underlying_reset(
    mode, reward, expected, absent, capsys
):
    from examples.mrui.adapter import OperatorPrompt
    observation = {'state': np.array([1.])}
    info = {'initialization': {'elapsed_s': 2.}}
    seen = []
    class Env(gym.Env):
        action_space = gym.spaces.Box(-1, 1, (1,))
        observation_space = gym.spaces.Dict({'state': gym.spaces.Box(-1, 1, (1,))})
        def reset(self, **kwargs):
            assert capsys.readouterr().err == ''
            seen.append(kwargs)
            return observation, info
    wrapped = OperatorPrompt(Env(), mode=mode, reward=reward, stop_event=threading.Event())
    for _ in range(2):
        returned_obs, returned_info = wrapped.reset(seed=42, options={'test': True})
        output = capsys.readouterr()
        assert expected in output.err and absent not in output.err
        assert output.err.count('Episode started') == 1
        assert output.out == ''
        if mode == 'actor':
            assert 'Press Enter to toggle manual control and policy control' in output.err
        assert returned_obs is observation and returned_info is info
    assert seen == [{'seed': 42, 'options': {'test': True}}] * 2


def test_failed_reset_does_not_print_ready(capsys):
    from examples.mrui.adapter import OperatorPrompt
    class BrokenEnv(gym.Env):
        def reset(self, **kwargs):
            raise RuntimeError('reset failed')
    wrapped = OperatorPrompt(BrokenEnv(), mode='actor', reward='manual',
                             stop_event=threading.Event())
    with pytest.raises(RuntimeError, match='reset failed'):
        wrapped.reset()
    assert capsys.readouterr().err == ''


def test_reset_cancelled_while_in_progress_does_not_print_ready(capsys):
    from examples.mrui.adapter import OperatorPrompt
    stop = threading.Event()
    class Env(gym.Env):
        def reset(self, **kwargs):
            stop.set()
            return {}, {}
    wrapped = OperatorPrompt(Env(), mode='actor', reward='manual', stop_event=stop)
    assert wrapped.reset() == ({}, {})
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('mode,method,expected', [
    ('collect-reward', 'collect_reward', 'You can start teleoperating and labeling reward samples'),
    ('collect-demos', 'collect_demos', 'You can start demonstrating'),
    ('actor', 'run_actor', 'Policy execution is about to start'),
    ('evaluate', 'evaluate', 'Policy evaluation is about to start'),
])
def test_dispatch_installs_prompt_for_each_online_mode(
    spec, tmp_path, monkeypatch, capsys, mode, method, expected
):
    from examples.mrui import adapter
    env = FakeEnv(*spec.environment.spaces())
    monkeypatch.setattr(adapter, 'prepare_artifacts', lambda *a: None)
    monkeypatch.setattr(adapter, 'make_client', lambda *a: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(adapter, 'make_environment', lambda *a, **k: env)
    def job(wrapped, **kwargs):
        for _ in range(2):
            obs, _ = wrapped.reset()
            assert obs['image'].shape == (1, 8, 8, 3)
        return {}
    monkeypatch.setattr(adapter, 'training_api', lambda: SimpleNamespace(**{method: job}))
    adapter.run(mode, spec, adapter.job_options(spec, output_dir=tmp_path))
    output = capsys.readouterr()
    assert output.err.count(expected) == 2 and output.out == ''
    assert env.closed


@pytest.mark.parametrize('mode,method', [('learner', 'run_learner'), ('train-reward', 'train_reward')])
def test_offline_dispatch_has_no_ready_message(spec, tmp_path, monkeypatch, capsys, mode, method):
    from examples.mrui import adapter
    monkeypatch.setattr(adapter, 'prepare_artifacts', lambda *a: None)
    monkeypatch.setattr(adapter, 'training_api', lambda: SimpleNamespace(**{method: lambda *a, **k: {}}))
    monkeypatch.setattr(adapter, 'make_client', lambda *a: pytest.fail('offline opened robot'))
    adapter.run(mode, spec, adapter.job_options(spec, output_dir=tmp_path))
    assert capsys.readouterr().err == ''


@pytest.mark.parametrize('mode,method', [('actor', 'run_actor'), ('evaluate', 'evaluate')])
@pytest.mark.parametrize('cancel', [False, True])
def test_real_gym_reset_blocks_policy_job_until_space_or_cancellation(
    spec, tmp_path, monkeypatch, capsys, mode, method, cancel
):
    from examples.mrui import adapter
    from mrui.schema.common import Pose
    from mrui.schema.observation import ArmState, GripperState, ImageFrame, Observation

    stop = threading.Event()
    stages = []
    observation = Observation(
        states={'arm': ArmState(eepose=Pose((.3, 0, .4), (0, 0, 0, 1), 'base')),
                'gripper': GripperState(.5)},
        sensors={'camera': ImageFrame(rgb=np.zeros((8, 8, 3), np.uint8))},
    )

    class Client:
        def __init__(self):
            self.polls = 0

        def reset(self, **kwargs):
            return observation, {'awaiting_start': True}

        def start(self):
            assert 'inference' not in stages
            self.polls += 1
            if cancel:
                stop.set()
                return observation, {'awaiting_start': True}
            waiting = self.polls < 3
            if not waiting:
                stages.append('Space')
            return observation, {'awaiting_start': waiting}

        def end_episode(self):
            stages.append('end')

        def close(self):
            pass

    client = Client()
    monkeypatch.setattr(adapter, 'prepare_artifacts', lambda *a: None)
    monkeypatch.setattr(adapter, 'make_client', lambda *a: client)

    def job(env, **kwargs):
        env.reset()
        assert stages == ['Space']
        stages.append('inference')
        return {}

    monkeypatch.setattr(adapter, 'training_api', lambda: SimpleNamespace(**{method: job}))
    result = adapter.run(mode, spec, adapter.job_options(spec, output_dir=tmp_path), stop_event=stop)
    output = capsys.readouterr().err
    assert 'Press Space' in output
    if cancel:
        assert result == {'cancelled': True}
        assert 'inference' not in stages and 'Episode started' not in output
    else:
        assert stages[:2] == ['Space', 'inference']
        assert 'Episode started' in output

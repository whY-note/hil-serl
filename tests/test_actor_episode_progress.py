"""Actor terminal progress reflects episode outcomes and cumulative execution."""

import pickle
import sys
import threading
from types import SimpleNamespace

import pytest
from test_callable_training import TinyEnv


@pytest.fixture
def actor(monkeypatch):
    from serl_launcher.training import actor_communications, rl

    class Queue:
        def __init__(self, capacity):
            self.rows = []

        def insert(self, row):
            assert 'infos' not in row  # Local progress metadata never enters learner uploads.
            self.rows.append(row)

    class Communications:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            return True

        def check(self):
            pass

        def send_stats(self, data):
            pass

        def request_update(self):
            pass

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, 'jax', SimpleNamespace(
        random=SimpleNamespace(PRNGKey=lambda seed: seed)))
    monkeypatch.setitem(sys.modules, 'agentlace.data.data_store', SimpleNamespace(
        QueuedDataStore=Queue))
    monkeypatch.setattr(actor_communications, 'ActorCommunications', Communications)
    monkeypatch.setattr(rl, 'create_agent', lambda *args, **kwargs: object())
    monkeypatch.setattr(rl, '_restore', lambda agent, opts: (agent, 0))

    def run(env, **options):
        return rl.run_actor(env, options={
            'random_steps': 100000, 'max_steps': 3, **options,
        }, stop_event=threading.Event())

    return run


def test_each_completed_episode_prints_before_next_reset(actor, capsys):
    class Env(TinyEnv):
        def reset(self):
            if self.resets:
                assert f'[Actor] Episode {self.resets} completed' in capsys.readouterr().err
            return super().reset()

    env = Env([(True, False, {'succeed': True}),
               (True, False, {'succeed': False}),
               (False, True, {'succeed': True})])
    result = actor(env)
    output = capsys.readouterr()
    # Even a positive reward/success flag cannot turn a timeout into success.
    assert output.err == (
        '[Actor] Episode 3 completed | Result: FAILURE | Successes: 1 | '
        'Failures: 2 | Steps: 3\n')
    assert output.out == ''
    assert result['episodes'] == 3


def test_executed_steps_include_pending_replay_without_extra_saves(actor, tmp_path, capsys):
    env = TinyEnv([(True, False, {'succeed': True, 'intervene_action': [0., 0.]}),
                   (True, False, {'succeed': False}),
                   (False, True, {'succeed': False})])
    actor(env, checkpoint_path=str(tmp_path), buffer_period=2)
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err.splitlines() == [
        '[Actor] Episode 1 completed | Result: SUCCESS | Successes: 1 | Failures: 0 | Steps: 1',
        '[Actor] Episode 2 completed | Result: FAILURE | Successes: 1 | Failures: 1 | Steps: 2',
        '[Actor] Episode 3 completed | Result: FAILURE | Successes: 1 | Failures: 2 | Steps: 3',
    ]
    with (tmp_path / 'buffer' / 'transitions_1.pkl').open('rb') as stream:
        assert len(pickle.load(stream)) == 2
    # The final pending step is saved later, during normal cleanup.
    with (tmp_path / 'buffer' / 'transitions_2.pkl').open('rb') as stream:
        assert len(pickle.load(stream)) == 1


def test_partial_episode_has_no_completion_line(actor, tmp_path, capsys):
    env = TinyEnv([(False, False, {})])
    result = actor(env, checkpoint_path=str(tmp_path), buffer_period=1)
    assert result['episodes'] == 0
    assert capsys.readouterr().err == ''


def test_resume_steps_follow_saved_step_index_without_counting_interventions_twice(actor, tmp_path, capsys):
    primary = [
        {'dones': True, 'rewards': 1., 'masks': 0.},
        {'dones': True, 'rewards': 0., 'masks': 0.},
        {'dones': True, 'rewards': 1., 'masks': 1.},
        {'dones': False, 'rewards': 0., 'masks': 1.},
    ]
    for name in ('buffer', 'demo_buffer'):
        directory = tmp_path / name
        directory.mkdir()
        (directory / 'transitions_9.pkl').write_bytes(pickle.dumps(primary))
    env = TinyEnv([(True, False, {'succeed': True})])
    result = actor(env, checkpoint_path=str(tmp_path), resume=True,
                   max_steps=0, episodes=1, buffer_period=1)
    assert result['episodes'] == 1  # Budget remains per invocation.
    assert capsys.readouterr().err == (
        '[Actor] Episode 4 completed | Result: SUCCESS | Successes: 2 | '
        'Failures: 2 | Steps: 11\n')


def test_failed_periodic_save_has_no_episode_summary(actor, tmp_path, monkeypatch, capsys):
    from serl_launcher.training import rl

    def fail(*args):
        raise OSError('disk full')

    monkeypatch.setattr(rl, 'dump_transitions', fail)
    with pytest.raises(OSError, match='disk full'):
        actor(TinyEnv(), checkpoint_path=str(tmp_path), buffer_period=1)
    assert '[Actor] Episode' not in capsys.readouterr().err


def test_resume_preserves_explicit_outcomes_after_real_actor_saves(actor, tmp_path, capsys):
    # TinyEnv deliberately returns positive rewards even for explicit failure.
    env = TinyEnv([(True, False, {'succeed': False}),
                   (True, False, {'succeed': True}),
                   (True, False, {'succeed': True, 'episode_failed': True})])
    actor(env, checkpoint_path=str(tmp_path), buffer_period=1)
    previous = capsys.readouterr().err
    assert 'Episode 3 completed | Result: FAILURE | Successes: 1 | Failures: 2' in previous
    actor(TinyEnv([(True, False, {'succeed': True})]), checkpoint_path=str(tmp_path),
          resume=True, max_steps=0, episodes=1, buffer_period=1)
    assert capsys.readouterr().err == (
        '[Actor] Episode 4 completed | Result: SUCCESS | Successes: 2 | '
        'Failures: 2 | Steps: 4\n')


def test_steps_accumulate_across_episodes_before_periodic_save(actor, tmp_path, capsys):
    env = TinyEnv([(False, False, {}), (False, False, {}),
                   (True, False, {'succeed': True})])
    result = actor(env, checkpoint_path=str(tmp_path), buffer_period=1000, max_steps=6)
    assert result['steps'] == 6
    assert capsys.readouterr().err.splitlines() == [
        '[Actor] Episode 1 completed | Result: SUCCESS | Successes: 1 | Failures: 0 | Steps: 3',
        '[Actor] Episode 2 completed | Result: SUCCESS | Successes: 2 | Failures: 0 | Steps: 6',
    ]

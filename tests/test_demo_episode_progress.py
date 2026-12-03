"""Demo terminal progress follows completed episodes and durable saves."""

import pickle
import threading

import pytest
from test_callable_training import TinyEnv
from test_demo_collections import collect, packet


def test_completed_outcomes_print_after_save_and_before_reset(tmp_path, capsys):
    class Env(TinyEnv):
        def reset(self):
            if self.resets:
                assert len(list(tmp_path.glob('episode_*.pkl'))) == self.resets
                assert f'[Demo] Episode {self.resets} ' in capsys.readouterr().err
            return super().reset()

    env = Env([(True, False, {'succeed': True}),
               (True, False, {'succeed': False}),
               (False, True, {'succeed': False})])
    result = collect(env, tmp_path, episodes=3)
    output = capsys.readouterr()
    assert output.out == ''
    assert output.err == '[Demo] Episode 3 TIMEOUT | Successes: 1 | Failures: 2\n'
    assert result['episodes'] == 3


def test_success_failure_timeout_format(tmp_path, capsys):
    collect(TinyEnv([(True, False, {'succeed': True}),
                     (True, False, {'succeed': False}),
                     (False, True, {'succeed': False})]), tmp_path, episodes=3)
    assert capsys.readouterr().err.splitlines() == [
        '[Demo] Episode 1 SUCCESS | Successes: 1 | Failures: 0',
        '[Demo] Episode 2 FAILURE | Successes: 1 | Failures: 1',
        '[Demo] Episode 3 TIMEOUT | Successes: 1 | Failures: 2',
    ]


def test_resume_counts_existing_outcomes_and_preserves_numbering_gaps(tmp_path, capsys):
    collect(TinyEnv([(True, False, {'succeed': True}),
                     (True, False, {'succeed': False}),
                     (False, True, {'succeed': False})]), tmp_path, episodes=3)
    path = tmp_path / 'episode_000003.pkl'
    value = packet(path)
    value['episode_id'] = 7
    (tmp_path / 'episode_000007.pkl').write_bytes(pickle.dumps(value))
    path.unlink()
    capsys.readouterr()

    result = collect(TinyEnv(), tmp_path)
    assert result['episodes'] == result['successes'] == 1
    assert capsys.readouterr().err == (
        '[Demo] Episode 8 SUCCESS | Successes: 2 | Failures: 2\n')


def test_partial_episode_has_no_completion_line(tmp_path, capsys):
    env = TinyEnv([(False, False, {'succeed': False})])
    result = collect(env, tmp_path, max_steps=2)
    assert result['episodes'] == 0
    assert capsys.readouterr().err == ''


def test_failed_save_has_no_completion_line(tmp_path, monkeypatch, capsys):
    from serl_launcher.training import demo_collection

    publish = demo_collection._publish

    def fail(path, data):
        if path.suffix == '.pkl':
            raise OSError('disk full')
        return publish(path, data)

    monkeypatch.setattr(demo_collection, '_publish', fail)
    with pytest.raises(OSError, match='disk full'):
        collect(TinyEnv(), tmp_path)
    assert capsys.readouterr().err == ''


def test_legacy_collection_uses_session_counts(tmp_path, capsys):
    from serl_launcher.training import collect_demos

    collect_demos(TinyEnv([(True, False, {'succeed': False}),
                           (True, False, {'succeed': True})]), options={
        'demo_output_path': str(tmp_path / 'demos.pkl'),
        'episodes': 2, 'successes_needed': 0,
    }, stop_event=threading.Event())
    assert capsys.readouterr().err.splitlines() == [
        '[Demo] Episode 1 FAILURE | Successes: 0 | Failures: 1',
        '[Demo] Episode 2 SUCCESS | Successes: 1 | Failures: 1',
    ]

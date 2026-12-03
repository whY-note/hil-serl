"""Episode collection persistence and replay loading without robot hardware."""
import copy
import json
import os
import pickle
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from test_callable_training import TinyEnv

CONTRACT = {'version': 2, 'task': {'name': 'insert'}, 'model': {'horizon': 1}}


def collect(env, directory, *, stop_event=None, **overrides):
    from serl_launcher.training import collect_demos

    return collect_demos(env, options={
        'demo_output_format': 'episodes', 'demo_output_path': str(directory),
        'env_contract': CONTRACT, 'episodes': 1, 'max_steps': 0,
        'successes_needed': 0, **overrides,
    }, stop_event=stop_event if stop_event is not None else threading.Event())


def packet(path):
    with path.open('rb') as stream:
        return pickle.load(stream)


def test_all_completed_outcomes_saved_before_next_reset_and_success_only_loaded(tmp_path):
    from serl_launcher.training.common import load_transitions

    class ObservedEnv(TinyEnv):
        def reset(self):
            assert len(list(tmp_path.glob('episode_*.pkl'))) == self.resets
            return super().reset()

    env = ObservedEnv([
        (True, False, {'succeed': True, 'executed_action': [.2, -.3]}),
        (True, False, {'succeed': False}),
        (False, True, {'succeed': False}),
    ])
    result = collect(env, tmp_path, episodes=3)
    paths = sorted(tmp_path.glob('episode_*.pkl'))
    assert len(paths) == result['episodes'] == 3
    assert result['successes'] == 1 and result['transitions'] == 3
    assert result['path'] == str(tmp_path) and env.closed
    assert [packet(path)['outcome'] for path in paths] == ['success', 'failure', 'timeout']
    assert packet(paths[2])['transitions'][0]['masks'] == 1.
    rows = list(load_transitions([tmp_path]))
    assert len(rows) == 1 and rows[0]['masks'] == 0.
    np.testing.assert_allclose(rows[0]['actions'], [.2, -.3])


def test_resume_uses_maximum_number_and_keeps_previous_bytes(tmp_path):
    collect(TinyEnv(), tmp_path)
    original = tmp_path / 'episode_000001.pkl'
    data = original.read_bytes()
    # A high valid episode and a gap must not cause existing files to be replaced.
    high = packet(original)
    high['episode_id'] = 7
    (tmp_path / 'episode_000007.pkl').write_bytes(pickle.dumps(high))
    (tmp_path / 'episode_000099.pkl.interrupted.tmp').write_bytes(b'unfinished')
    result = collect(TinyEnv(), tmp_path)
    assert result['episodes'] == result['successes'] == 1
    assert original.read_bytes() == data
    assert (tmp_path / 'episode_000008.pkl').is_file()
    assert not (tmp_path / 'episode_000002.pkl').exists()


def test_completed_episode_survives_next_reset_failure(tmp_path):
    class BrokenReset(TinyEnv):
        def reset(self):
            if self.resets:
                raise RuntimeError('reset failed')
            return super().reset()

    env = BrokenReset()
    with pytest.raises(RuntimeError, match='reset failed'):
        collect(env, tmp_path, episodes=2)
    assert env.closed
    assert packet(tmp_path / 'episode_000001.pkl')['outcome'] == 'success'


def test_unfinished_episode_not_saved_and_limits_are_per_invocation(tmp_path):
    collect(TinyEnv(), tmp_path)
    env = TinyEnv([(False, False, {'succeed': False})])
    result = collect(env, tmp_path, max_steps=2)
    assert result['episodes'] == result['transitions'] == 0 and env.closed
    assert len(list(tmp_path.glob('episode_*.pkl'))) == 1
    result = collect(TinyEnv(), tmp_path, successes_needed=2, episodes=0)
    assert result['successes'] == result['episodes'] == 2
    assert len(list(tmp_path.glob('episode_*.pkl'))) == 3


@pytest.mark.parametrize('damage', ['contract', 'missing_manifest'])
def test_collection_contract_failure_prevents_reset(tmp_path, damage):
    collect(TinyEnv(), tmp_path)
    manifest = tmp_path / 'mrui_contract.json'
    if damage == 'contract':
        manifest.write_text(json.dumps({'different': True}))
    else:
        manifest.unlink()
    env = TinyEnv()
    with pytest.raises(ValueError, match='contract'):
        collect(env, tmp_path)
    assert env.resets == 0 and env.closed
    assert len(list(tmp_path.glob('episode_*.pkl'))) == 1


def test_mixed_legacy_and_collection_loading(tmp_path):
    from serl_launcher.training.common import load_transitions

    directory = tmp_path / 'demos'
    collect(TinyEnv(), directory)
    old = tmp_path / 'demos.pkl'
    old.write_bytes(pickle.dumps([{'actions': [9], 'infos': {'grasp_penalty': -.5}}]))
    before = old.read_bytes()
    rows = list(load_transitions([old, directory]))
    assert len(rows) == 2 and rows[0]['grasp_penalty'] == -.5
    assert old.read_bytes() == before


@pytest.mark.parametrize('damage', ['pickle', 'format', 'identity', 'outcome', 'number'])
def test_corrupt_or_foreign_episode_is_reported(tmp_path, damage):
    from serl_launcher.training.common import load_transitions

    collect(TinyEnv(), tmp_path)
    path = tmp_path / 'episode_000001.pkl'
    value = copy.deepcopy(packet(path))
    if damage == 'pickle':
        path.write_bytes(b'broken pickle')
    else:
        key, wrong = {
            'format': ('format', 'unknown'), 'identity': ('contract_id', 'foreign'),
            'outcome': ('outcome', 'unknown'), 'number': ('episode_id', 42),
        }[damage]
        value[key] = wrong
        path.write_bytes(pickle.dumps(value))
    with pytest.raises(ValueError, match='episode_000001.pkl'):
        list(load_transitions([tmp_path]))


def test_second_writer_is_rejected_and_lock_released_after_error(tmp_path):
    from serl_launcher.training.demo_collection import DemoCollection

    with DemoCollection(tmp_path, CONTRACT):
        env = TinyEnv()
        with pytest.raises(RuntimeError, match='collect|lock|writer'):
            collect(env, tmp_path)
        assert env.closed and env.resets == 0
    collect(TinyEnv(), tmp_path)


def test_publish_failure_keeps_existing_data_and_does_not_reset_again(tmp_path, monkeypatch):
    import os

    collect(TinyEnv(), tmp_path)
    original = (tmp_path / 'episode_000001.pkl').read_bytes()
    link = os.link

    def fail_episode(source, destination, *args, **kwargs):
        if Path(destination).name == 'episode_000002.pkl':
            raise OSError('disk full')
        return link(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, 'link', fail_episode)
    env = TinyEnv()
    with pytest.raises(OSError, match='disk full'):
        collect(env, tmp_path, episodes=2)
    assert env.closed and env.resets == 1
    assert (tmp_path / 'episode_000001.pkl').read_bytes() == original
    assert not (tmp_path / 'episode_000002.pkl').exists()


def test_existing_destination_is_never_overwritten(tmp_path):
    from serl_launcher.training.demo_collection import DemoCollection

    collect(TinyEnv(), tmp_path)
    with DemoCollection(tmp_path, CONTRACT) as writer:
        target = tmp_path / 'episode_000002.pkl'
        target.write_bytes(b'external file')
        rows = packet(tmp_path / 'episode_000001.pkl')['transitions']
        with pytest.raises(FileExistsError):
            writer.write(rows, 'success')
        assert target.read_bytes() == b'external file'


def test_new_collection_directory_entries_are_synced(tmp_path, monkeypatch):
    fsync = os.fsync
    synced = []

    def record(fd):
        path = Path(os.readlink(f'/proc/self/fd/{fd}'))
        if path.is_dir():
            synced.append(path)
        return fsync(fd)

    monkeypatch.setattr(os, 'fsync', record)
    collect(TinyEnv(), tmp_path / 'new-output' / 'demos')
    assert tmp_path in synced
    assert tmp_path / 'new-output' in synced
    assert tmp_path / 'new-output' / 'demos' in synced


def test_process_death_releases_writer_lock(tmp_path):
    # Only this test's subprocess is terminated; it never creates an environment.
    script = '''
import sys
from serl_launcher.training.demo_collection import DemoCollection
with DemoCollection(sys.argv[1], {'version': 2, 'task': {'name': 'insert'}, 'model': {'horizon': 1}}):
 print('locked', flush=True)
 sys.stdin.read()
'''
    source = Path(__file__).resolve().parents[1] / 'serl_launcher'
    process = subprocess.Popen(
        [sys.executable, '-c', script, str(tmp_path)], stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, 'PYTHONPATH': str(source)},
    )
    try:
        assert process.stdout.readline().strip() == 'locked'
        env = TinyEnv()
        with pytest.raises(RuntimeError, match='lock'):
            collect(env, tmp_path)
        assert env.resets == 0 and env.closed
    finally:
        process.terminate()
        process.communicate(timeout=5)
    collect(TinyEnv(), tmp_path)
    assert (tmp_path / 'episode_000001.pkl').is_file()


def test_cancelled_partial_episode_preserves_prior_completed_episode(tmp_path):
    stop = threading.Event()

    class CancelEnv(TinyEnv):
        def step(self, action):
            result = super().step(action)
            if self.index == 2:
                stop.set()
            return result

    env = CancelEnv([(True, False, {'succeed': True}),
                     (False, False, {'succeed': False})])
    result = collect(env, tmp_path, stop_event=stop, episodes=0)
    assert result['cancelled'] and env.closed
    assert result['episodes'] == result['transitions'] == 1
    assert len(list(tmp_path.glob('episode_*.pkl'))) == 1

"""Real Actor actions advance while learner requests are blocked."""
import sys
import threading
from types import SimpleNamespace

import pytest

from test_callable_training import TinyEnv


@pytest.mark.parametrize('blocked_operation', ['upload', 'stats'])
def test_actor_steps_during_blocked_network_and_pauses_before_network_close(tmp_path, monkeypatch, blocked_operation):
    from serl_launcher.training import rl
    entered, release = threading.Event(), threading.Event()
    owners, stores = [], []
    caller = threading.get_ident()

    class Queue:
        def __init__(self, capacity):
            self.rows = []
            stores.append(self)
        def insert(self, row):
            self.rows.append(row)

    class Client:
        def recv_network_callback(self, callback):
            owners.append(threading.get_ident())
        def update(self):
            owners.append(threading.get_ident())
            if blocked_operation == 'upload' and not release.is_set():
                entered.set()
                assert release.wait(1), 'control stopped during replay upload'
            return True
        def request(self, kind, payload):
            owners.append(threading.get_ident())
            if blocked_operation == 'stats' and not release.is_set():
                entered.set()
                assert release.wait(1), 'control stopped during statistics request'
            return {}

    class Env(TinyEnv):
        def step(self, action):
            if self.index == 1:
                assert entered.wait(1), 'background worker did not start'
            if self.index == 2:
                release.set()
            return super().step(action)

    env = Env([(False, False, {})])
    def connect(*args):
        owners.append(threading.get_ident())
        return Client()
    def close(client):
        assert env.closed, 'pause robot before learner communication cleanup'
        owners.append(threading.get_ident())
    monkeypatch.setitem(sys.modules, 'jax', SimpleNamespace(random=SimpleNamespace(PRNGKey=lambda seed: seed)))
    monkeypatch.setitem(sys.modules, 'agentlace.data.data_store', SimpleNamespace(QueuedDataStore=Queue))
    monkeypatch.setattr(rl, 'create_agent', lambda *a, **kw: object())
    monkeypatch.setattr(rl, '_restore', lambda agent, opts: (agent, 0))
    monkeypatch.setattr(rl, '_connect_client', connect)
    monkeypatch.setattr(rl, '_close_client', close)
    try:
        result = rl.run_actor(env, options={
            'checkpoint_path': str(tmp_path), 'random_steps': 3, 'max_steps': 3,
            'steps_per_update': 1, 'log_period': 1,
        }, stop_event=threading.Event())
    finally:
        release.set()
    assert result['steps'] == env.index == len(stores[0].rows) == 3
    assert len(set(owners)) == 1 and owners[0] != caller

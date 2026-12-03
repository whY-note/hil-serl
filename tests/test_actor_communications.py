"""Slow Learner operations must never run in the control thread."""
import threading
from types import SimpleNamespace

import pytest

from serl_launcher.training.actor_communications import ActorCommunications, UploadStore


class Queue:
    def __init__(self):
        self.rows = []
    def insert(self, row):
        self.rows.append(row)
    def get_latest_data(self, from_id):
        return self.rows[from_id + 1:]
    def __len__(self):
        return len(self.rows)


def test_upload_snapshot_binds_rows_and_ids_and_does_not_overwrite_unacked_data():
    store = UploadStore(Queue(), capacity=2)
    store.insert('first')
    last, rows = store.snapshot(-1)
    store.insert('second')
    assert (last, rows) == (0, ['first'])
    with pytest.raises(BufferError, match='unacknowledged'):
        store.insert('third')
    store.acknowledge(0)
    store.insert('third')
    assert store.snapshot(0) == (2, ['second', 'third'])


def test_network_connection_and_every_request_are_owned_by_one_background_thread():
    owners, received = [], []
    entered, release = threading.Event(), threading.Event()
    caller = threading.get_ident()
    class Client:
        def recv_network_callback(self, callback):
            owners.append(threading.get_ident())
        def update(self):
            owners.append(threading.get_ident())
            entered.set()
            assert release.wait(2)
            return True
        def request(self, kind, payload):
            owners.append(threading.get_ident())
            received.append(payload)
            return {'accepted': True}
    def connect():
        owners.append(threading.get_ident())
        return Client()
    def close(client):
        owners.append(threading.get_ident())
    transport = ActorCommunications(connect, close, lambda p: None, contract={'v': 1})
    assert transport.start()
    try:
        transport.request_update()
        assert entered.wait(1)
        # Submission still returns while the previous upload remains blocked.
        transport.send_stats({'actor': {'steps': 1}})
        transport.send_stats({'actor': {'steps': 2}})
        transport.send_stats({'environment': {'episode': {'length': 2}}})
        assert not release.is_set()
    finally:
        release.set()
        transport.close()
    assert len(set(owners)) == 1 and owners[0] != caller
    assert {'actor': {'steps': 1}} not in received
    assert {'actor': {'steps': 2}} in received
    assert {'environment': {'episode': {'length': 2}}} in received
    assert not transport.thread.is_alive()


def test_temporary_update_failure_retries_and_final_stats_are_drained():
    calls = []
    class Client:
        def recv_network_callback(self, callback):
            pass
        def update(self):
            calls.append('update')
            return calls.count('update') > 1
        def request(self, kind, payload):
            calls.append(payload)
            return {}
    transport = ActorCommunications(lambda: Client(), lambda client: calls.append('close'), lambda p: None)
    transport.start()
    transport.request_update()
    transport.send_stats({'environment': {'episode': {'length': 1}}})
    transport.close()
    assert calls.count('update') >= 2
    assert {'environment': {'episode': {'length': 1}}} in calls
    assert calls[-1] == 'close'


def test_worker_error_is_reported_and_socket_closes_on_owner_thread():
    done = threading.Event()
    class Client:
        def recv_network_callback(self, callback):
            pass
        def request(self, kind, payload):
            return {}
        def update(self):
            raise ValueError('upload exploded')
    transport = ActorCommunications(lambda: Client(), lambda client: done.set(), lambda p: None)
    transport.start()
    transport.request_update()
    assert done.wait(1)
    with pytest.raises(ValueError, match='upload exploded'):
        transport.check()
    transport.close()
    assert not transport.thread.is_alive()


def test_missing_ack_has_bounded_shutdown_and_reports_retained_replay(monkeypatch):
    class Client:
        def recv_network_callback(self, callback):
            pass
        def request(self, kind, payload):
            return {}
        def update(self):
            return False
    monkeypatch.setattr(ActorCommunications, 'DRAIN_TIMEOUT_S', .05)
    transport = ActorCommunications(lambda: Client(), lambda client: None, lambda p: None)
    transport.start()
    transport.request_update()
    with pytest.raises(TimeoutError, match='replay'):
        transport.close()
    assert not transport.thread.is_alive()


def test_snapshot_upload_requires_actual_ack_and_keeps_later_rows():
    from serl_launcher.training._agentlace import BoundedTrainerClient

    store = UploadStore(Queue(), capacity=3)
    store.insert('first')
    store.insert('second')
    sent = []
    client = BoundedTrainerClient.__new__(BoundedTrainerClient)
    client.data_store = None
    client.data_stores_map = {'actor_env': store}
    client.get_server_last_update_id = lambda name: -1
    def send(packet):
        sent.append(packet)
        store.insert('third')
        return None  # A timeout is not an acknowledgement.
    client.req_rep_client = SimpleNamespace(send_msg=send)
    assert client.update() is False
    packet = sent[0]['payload']
    assert packet == {'data': ['first', 'second'], 'last_id': 1}
    with pytest.raises(BufferError):
        store.insert('fourth')
    client.get_server_last_update_id = lambda name: 1
    client.req_rep_client.send_msg = lambda packet: {'success': True}
    assert client.update() is True
    store.insert('fourth')
    assert store.snapshot(2) == (3, ['fourth'])


def test_initial_policy_is_requested_without_waiting_for_broadcast():
    received = []
    ready = threading.Event()
    class Client:
        def recv_network_callback(self, callback):
            pass  # No policy broadcast: the actor connected after the first PUB.
        def request(self, kind, payload):
            if kind == 'get-policy':
                return {'params': {'weight': 42}}
            return {}
        def update(self):
            return True
    def on_params(params):
        received.append(params)
        ready.set()
    transport = ActorCommunications(lambda: Client(), lambda client: None, on_params)
    try:
        transport.start()
        assert ready.wait(1), 'actor must actively retrieve an initial model'
        assert received == [{'weight': 42}]
    finally:
        transport.close()


def test_initial_pull_does_not_overwrite_a_newer_broadcast_during_request():
    received, done = [], threading.Event()
    class Client:
        def recv_network_callback(self, callback):
            self.callback = callback
        def request(self, kind, payload):
            if kind == 'get-policy':
                self.callback({'weight': 'new'})
                done.set()
                return {'params': {'weight': 'old'}}
            return {}
        def update(self):
            return True
    transport = ActorCommunications(lambda: Client(), lambda client: None, received.append)
    try:
        transport.start()
        assert done.wait(1)
    finally:
        transport.close()
    assert received == [{'weight': 'new'}]

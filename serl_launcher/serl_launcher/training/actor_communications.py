"""One background owner for Actor -> Learner sockets and bounded pending work."""
from collections import deque
import threading
import time


class UploadStore:
    """Guard an Agentlace queue and take a coherent (last_id, rows) snapshot."""

    def __init__(self, store, capacity):
        self.store, self.capacity = store, capacity
        self._lock = threading.Lock()
        self._latest = self._acknowledged = -1

    def insert(self, row):
        with self._lock:
            if self._latest - self._acknowledged >= self.capacity:
                raise BufferError('Actor has too much unacknowledged replay; stopping before overwriting data')
            self.store.insert(row)
            self._latest += 1

    def latest_data_id(self):
        with self._lock:
            return self._latest

    def get_latest_data(self, from_id):
        return self.snapshot(from_id)[1]

    def snapshot(self, from_id):
        with self._lock:
            self._acknowledged = max(self._acknowledged, min(from_id, self._latest))
            return self._latest, self.store.get_latest_data(from_id)

    def acknowledge(self, last_id):
        with self._lock:
            self._acknowledged = max(self._acknowledged, min(last_id, self._latest))

    def __len__(self):
        with self._lock:
            return len(self.store)


class ActorCommunications:
    """Connect, validate, upload and report on one thread; enqueue from control."""

    DRAIN_TIMEOUT_S = 10.
    MAX_EPISODE_STATS = 256

    def __init__(self, connect, close_client, on_params, *, contract=None):
        self._connect, self._close_client, self._on_params = connect, close_client, on_params
        self._contract = contract
        self._condition = threading.Condition()
        self._ready = threading.Event()
        self._policy_received = threading.Event()
        self._policy_lock = threading.Lock()
        self._connected = False
        self._update_requested = False
        self._episode_stats = deque()
        self._periodic_stats = None
        self._closing = False
        self._deadline = None
        self._error = None
        self._error_reported = False
        self.thread = threading.Thread(target=self._run, name='actor-communication', daemon=True)

    def start(self):
        self.thread.start()
        self._ready.wait()
        self.check()
        return self._connected

    def check(self):
        with self._condition:
            error = self._error
            if error is not None:
                self._error_reported = True
        if error is not None:
            raise error

    def request_update(self):
        self.check()
        with self._condition:
            self._update_requested = True
            self._condition.notify()

    def send_stats(self, payload):
        self.check()
        with self._condition:
            if 'environment' in payload:
                if len(self._episode_stats) >= self.MAX_EPISODE_STATS:
                    raise BufferError('Unacknowledged episode statistics queue is full; replay is retained')
                self._episode_stats.append(payload)
            else:
                # Periodic progress may be superseded; episode outcomes may not.
                self._periodic_stats = payload
            self._condition.notify()

    def _fail(self, error):
        with self._condition:
            if self._error is None:
                self._error = error
            self._condition.notify_all()

    def _receive_params(self, params, *, initial=False):
        try:
            with self._policy_lock:
                if initial and self._policy_received.is_set():
                    return
                self._on_params(params)
                self._policy_received.set()
        except BaseException as error:
            self._fail(error)

    def _run(self):
        client = None
        try:
            client = self._connect()
            if client is None:
                return
            if self._contract is not None:
                response = client.request('validate-env', self._contract)
                if not isinstance(response, dict) or response.get('accepted') is not True:
                    error = response.get('error', 'No validation response') if isinstance(response, dict) else 'No validation response'
                    raise ValueError(f'Learner rejected environment contract: {error}')
            client.recv_network_callback(self._receive_params)
            self._connected = True
            self._ready.set()
            self._serve(client)
        except BaseException as error:
            self._fail(error)
        finally:
            if client is not None:
                try:
                    self._close_client(client)
                except BaseException as error:
                    self._fail(error)
            self._ready.set()

    def _serve(self, client):
        while True:
            with self._condition:
                while not (self._closing or self._error or self._update_requested
                           or self._episode_stats or self._periodic_stats is not None
                           or not self._policy_received.is_set()):
                    self._condition.wait()
                if self._error is not None:
                    return
                pending = self._update_requested or self._episode_stats or self._periodic_stats is not None
                if self._closing:
                    if not pending:
                        return
                    if time.monotonic() >= self._deadline:
                        raise TimeoutError('Learner communication did not drain; pending replay was not acknowledged')
                update, self._update_requested = self._update_requested, False
                episode = bool(self._episode_stats)
                stats = self._episode_stats[0] if episode else self._periodic_stats
            retry = False
            if not self._closing and not self._policy_received.is_set():
                response = client.request('get-policy', {})
                if isinstance(response, dict) and 'params' in response:
                    self._receive_params(response['params'], initial=True)
                else:
                    retry = True
            if update and client.update() is False:
                with self._condition:
                    self._update_requested = True
                retry = True
            if stats is not None:
                if client.request('send-stats', stats) is None:
                    retry = True
                else:
                    with self._condition:
                        if episode:
                            self._episode_stats.popleft()
                        elif self._periodic_stats is stats:
                            self._periodic_stats = None
            if retry:
                with self._condition:
                    remaining = .2 if self._deadline is None else min(.2, max(0., self._deadline - time.monotonic()))
                    self._condition.wait(remaining)

    def close(self):
        if self.thread.ident is None:
            return
        with self._condition:
            self._closing = True
            self._update_requested = True
            self._deadline = time.monotonic() + self.DRAIN_TIMEOUT_S
            self._condition.notify_all()
        self.thread.join(timeout=self.DRAIN_TIMEOUT_S + 2.)
        if self.thread.is_alive():
            raise TimeoutError('Actor communication thread did not stop; pending replay was not acknowledged')
        if not self._error_reported:
            self.check()

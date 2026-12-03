"""Real loopback publication, contract validation, replay delivery, and cleanup."""
from dataclasses import dataclass, replace
import socket
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from test_callable_training import TinyEnv


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@dataclass
class State:
    params: object
    def replace(self, **kwargs):
        return replace(self, **kwargs)


@dataclass
class Agent:
    state: State
    def replace(self, **kwargs):
        return replace(self, **kwargs)
    def sample_actions(self, **kwargs):
        return np.full(2, float(np.asarray(self.state.params['value'])), np.float32)


class AgentlaceTrainingTest(unittest.TestCase):
    def test_server_waits_for_receiver_before_closing_its_socket(self):
        from serl_launcher.training.rl import _close_server
        receiving = threading.Event()
        endpoint = SimpleNamespace(is_kill=False)

        def receive():
            receiving.set()
            while not endpoint.is_kill:
                time.sleep(.001)

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()
        self.assertTrue(receiving.wait(1.))
        server = SimpleNamespace(req_rep_server=endpoint, thread=thread)
        def unsafe_stop():
            endpoint.is_kill = True
            self.assertFalse(thread.is_alive(), 'REP socket closed during receive')
        server.stop = unsafe_stop
        def close(endpoint):
            self.assertFalse(thread.is_alive(), 'REP socket closed during receive')
        with mock.patch('serl_launcher.training.rl._close_zmq', side_effect=close):
            _close_server(server)
        self.assertFalse(thread.is_alive())

    def test_real_server_repeated_shutdown_releases_threads_and_ports(self):
        from agentlace.trainer import TrainerServer
        import zmq
        from serl_launcher.training.common import normalize_options
        from serl_launcher.training.rl import _trainer_config, _close_server
        ports = (free_port(), free_port())
        for _ in range(12):
            server = TrainerServer(_trainer_config(normalize_options({
                'port_number': ports[0], 'broadcast_port': ports[1]})))
            server.req_rep_server.socket.setsockopt(zmq.RCVTIMEO, 20)
            request_context = server.req_rep_server.context
            server.start(threaded=True)
            _close_server(server)
            self.assertFalse(server.thread.is_alive())
            self.assertTrue(request_context.closed)
            self.assertTrue(server.broadcast_server.context.closed)

    def test_actor_receives_initial_policy_and_flushes_executed_transitions(self):
        from agentlace.trainer import TrainerServer
        from agentlace.data.data_store import QueuedDataStore
        from serl_launcher.training import run_actor
        from serl_launcher.training.common import normalize_options
        from serl_launcher.training.rl import _trainer_config, _close_server, _contract_response
        opts = normalize_options({'port_number': free_port(), 'broadcast_port': free_port(),
                                  'startup_timeout': 3., 'max_steps': 2,
                                  'env_contract': {'image': [1, 16, 16, 3], 'action': 'v1'}})
        received = []
        def request(kind, payload):
            if kind == 'validate-env':
                return _contract_response(opts['env_contract'], payload)
            if kind == 'get-policy':
                return {'params': {'value': np.array(.5, np.float32)}}
            received.append(payload)
            return {}
        server = TrainerServer(_trainer_config(opts), request_callback=request)
        online, demos = QueuedDataStore(16), QueuedDataStore(16)
        server.register_data_store('actor_env', online)
        server.register_data_store('actor_env_intvn', demos)
        server.start(threaded=True)
        publish_stop = threading.Event()
        def publish():
            while not publish_stop.wait(.03):
                server.publish_network({'value': np.array(.5, np.float32)})
        publisher = threading.Thread(target=publish)
        publisher.start()
        class PolicyEnv(TinyEnv):
            def step(self, action):
                np.testing.assert_allclose(action, [.5, .5])
                return super().step(action)
        env = PolicyEnv([(False, True, {'executed_action': [.25, -.25],
                                        'intervene_action': [.7, .7], 'succeed': True})])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                opts['checkpoint_path'] = tmp
                with mock.patch('serl_launcher.training.rl.create_agent',
                                return_value=Agent(State({'value': np.array(0.)}))):
                    result = run_actor(env, options=opts, stop_event=threading.Event())
            self.assertEqual(result['steps'], 2)
            self.assertEqual(len(online), 2)
            self.assertEqual(len(demos), 2)
            for transition in online.get_latest_data(-1):
                np.testing.assert_allclose(transition['actions'], [.25, -.25])
            self.assertEqual(len(received), 2)
        finally:
            publish_stop.set()
            publisher.join(timeout=1.)
            _close_server(server)
        self.assertFalse(server.thread.is_alive())
        self.assertTrue(server.broadcast_server.context.closed)
        self.assertTrue(env.closed)
        # Cleanup released both server ports for another job in this process.
        for port in (opts['port_number'], opts['broadcast_port']):
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))


    def test_actor_fetches_policy_after_missing_the_only_startup_broadcast(self):
        from agentlace.trainer import TrainerServer
        from agentlace.data.data_store import QueuedDataStore
        from serl_launcher.training import run_actor
        from serl_launcher.training.common import normalize_options
        from serl_launcher.training.rl import _trainer_config, _close_server

        opts = normalize_options({'port_number': free_port(), 'broadcast_port': free_port(),
                                  'startup_timeout': 5., 'max_steps': 1})
        requests = []
        def request(kind, payload):
            requests.append(kind)
            if kind == 'get-policy':
                return {'params': {'value': np.array(.5, np.float32)}}
            return {}
        server = TrainerServer(_trainer_config(opts), request_callback=request)
        server.register_data_store('actor_env', QueuedDataStore(16))
        server.register_data_store('actor_env_intvn', QueuedDataStore(16))
        server.start(threaded=True)
        # A PUB message is not retained for a subscriber that has not connected yet.
        server.publish_network({'value': np.array(.5, np.float32)})
        class Env(TinyEnv):
            def step(self, action):
                np.testing.assert_allclose(action, [.5, .5])
                return super().step(action)
        env = Env()
        try:
            with mock.patch('serl_launcher.training.rl.create_agent',
                            return_value=Agent(State({'value': np.array(0.)}))):
                result = run_actor(env, options=opts, stop_event=threading.Event())
            self.assertEqual(result['steps'], 1)
            self.assertIn('get-policy', requests)
            self.assertTrue(env.closed)
        finally:
            _close_server(server)

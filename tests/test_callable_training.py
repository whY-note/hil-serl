"""Portable training contracts; run with python -m unittest discover -s tests."""
import importlib.util
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

import gymnasium as gym
import numpy as np


class TinyEnv:
    def __init__(self, steps=None, stop_event=None):
        self.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(-1, 1, (1, 3), np.float32),
            'image': gym.spaces.Box(0, 255, (1, 16, 16, 3), np.uint8),
        })
        self.action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.steps = steps or [(False, True, {'succeed': True})]
        self.stop_event = stop_event
        self.index = 0
        self.resets = 0
        self.closed = False

    def obs(self):
        return {'state': np.full((1, 3), self.index / 10, np.float32),
                'image': np.full((1, 16, 16, 3), self.index, np.uint8)}

    def reset(self):
        self.resets += 1
        return self.obs(), {}

    def step(self, action):
        terminated, truncated, info = self.steps[self.index % len(self.steps)]
        self.index += 1
        if self.stop_event is not None:
            self.stop_event.set()
        return self.obs(), 1., terminated, truncated, dict(info)

    def close(self):
        self.closed = True


class CallableContractTest(unittest.TestCase):
    def training(self):
        self.assertIsNotNone(importlib.util.find_spec('serl_launcher.training'),
                             'serl_launcher.training callable API is missing')
        from serl_launcher import training
        return training

    def test_public_entrypoints_and_import_boundary(self):
        self.training()
        code = '''
import importlib.abc, sys, threading
class NoRobot(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.split('.')[0] in {'experiments','franka_env','rospy','rclpy','mrui'}:
   raise AssertionError('robot dependency: ' + fullname)
sys.meta_path.insert(0, NoRobot())
import serl_launcher.training as t
for name in ('run_actor','run_learner','evaluate','collect_demos','collect_reward','train_reward','create_agent'):
 assert callable(getattr(t,name))
stop = threading.Event(); stop.set()
assert t.run_learner(None,None,options={},stop_event=stop)['cancelled']
assert t.train_reward(None,None,options={},stop_event=stop)['cancelled']
'''
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_demos_use_executed_action_and_bootstrap_truncation(self):
        t = self.training()
        with tempfile.TemporaryDirectory() as tmp:
            env = TinyEnv([(False, True, {'succeed': True,
                           'executed_action': np.array([.2, -.3]),
                           'intervene_action': np.array([.9, .9])})])
            result = t.collect_demos(env, options={'demo_output_path': tmp + '/demo.pkl',
                                     'successes_needed': 1}, stop_event=threading.Event())
            with open(result['path'], 'rb') as file:
                data = pickle.load(file)
            self.assertEqual(len(data), 1)
            np.testing.assert_allclose(data[0]['actions'], [.2, -.3])
            self.assertTrue(data[0]['dones'])
            self.assertEqual(data[0]['masks'], 1.)
            self.assertTrue(env.closed)

    def test_terminated_demos_do_not_bootstrap_and_failed_episodes_discarded(self):
        t = self.training()
        with tempfile.TemporaryDirectory() as tmp:
            env = TinyEnv([(True, False, {'succeed': False}),
                           (True, False, {'succeed': True, 'intervene_action': [.4, .5]})])
            result = t.collect_demos(env, options={'demo_output_path': tmp + '/demo.pkl',
                                     'successes_needed': 1}, stop_event=threading.Event())
            with open(result['path'], 'rb') as file:
                data = pickle.load(file)
            self.assertEqual(len(data), 1)
            self.assertEqual(data[0]['masks'], 0.)
            np.testing.assert_allclose(data[0]['actions'], [.4, .5])
            self.assertEqual(env.resets, 2)

    def test_reward_labels_and_cancelled_final_flush(self):
        t = self.training()
        with tempfile.TemporaryDirectory() as tmp:
            stop = threading.Event()
            env = TinyEnv([(False, False, {'label': 1, 'executed_action': [.1, -.2]})], stop)
            result = t.collect_reward(env, options={'reward_data_path': tmp,
                                      'successes_needed': 4}, stop_event=stop)
            self.assertTrue(result['cancelled'])
            self.assertEqual(result['successes'], 1)
            with open(result['success_path'], 'rb') as file:
                data = pickle.load(file)
            self.assertEqual(data[0]['labels'], 1)
            np.testing.assert_allclose(data[0]['actions'], [.1, -.2])
            self.assertTrue(env.closed)

    def test_collection_exception_flushes_and_closes(self):
        t = self.training()
        with tempfile.TemporaryDirectory() as tmp:
            class BrokenEnv(TinyEnv):
                def step(self, action):
                    if self.index:
                        raise RuntimeError('sensor failure')
                    return super().step(action)
            env = BrokenEnv([(True, False, {'succeed': True})])
            path = tmp + '/demo.pkl'
            with self.assertRaisesRegex(RuntimeError, 'sensor failure'):
                t.collect_demos(env, options={'demo_output_path': path,
                                 'successes_needed': 2}, stop_event=threading.Event())
            with open(path, 'rb') as file:
                self.assertEqual(len(pickle.load(file)), 1)
            self.assertTrue(env.closed)

    def test_actor_final_flush_stores_executed_action(self):
        t = self.training()
        with tempfile.TemporaryDirectory() as tmp:
            stop = threading.Event()
            env = TinyEnv([(False, True, {'executed_action': [.3, -.6],
                                          'intervene_action': [.8, .8]})], stop)
            class FakeAgent:
                state = type('State', (), {'params': {}})()
            class Client:
                def recv_network_callback(self, callback):
                    pass
                def update(self):
                    return True
                def request(self, *args):
                    return {}
            with mock.patch('serl_launcher.training.rl.create_agent', return_value=FakeAgent()), \
                 mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
                 mock.patch('serl_launcher.training.rl._close_client') as close:
                result = t.run_actor(env, options={'checkpoint_path': tmp, 'random_steps': 2,
                                      'max_steps': 2}, stop_event=stop)
            files = list(Path(tmp, 'buffer').glob('*.pkl'))
            self.assertEqual(len(files), 1)
            with files[0].open('rb') as file:
                data = pickle.load(file)
            np.testing.assert_allclose(data[0]['actions'], [.3, -.6])
            self.assertTrue(data[0]['dones'])
            self.assertEqual(data[0]['masks'], 1.)
            self.assertEqual(len(list(Path(tmp, 'demo_buffer').glob('*.pkl'))), 1)
            close.assert_called_once()
            self.assertTrue(env.closed)
            self.assertEqual(result['steps'], 1)

    def test_evaluation_counts_truncation_and_success_info(self):
        t = self.training()
        import jax
        class Agent:
            def sample_actions(self, **kwargs):
                return np.zeros(2)
        env = TinyEnv([(False, True, {'succeed': True})])
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=Agent()), \
             mock.patch('serl_launcher.training.rl._require_evaluation_checkpoint'):
            result = t.evaluate(env, options={'eval_n_trajs': 2}, stop_event=threading.Event())
        self.assertEqual(result['episodes'], 2)
        self.assertEqual(result['success_rate'], 1.)
        self.assertTrue(env.closed)


if __name__ == '__main__':
    unittest.main()

class LegacyFrontendTest(unittest.TestCase):
    def test_frontends_delegate_without_retaining_training_loops(self):
        import ast
        expected = {'train_rlpd.py': {'run_actor', 'run_learner', 'evaluate'},
                    'record_demos.py': {'collect_demos'},
                    'record_success_fail.py': {'collect_reward'},
                    'train_reward_classifier.py': {'train_reward'}}
        for filename, names in expected.items():
            tree = ast.parse((Path(__file__).parents[1] / 'examples' / filename).read_text())
            imported = {alias.name for node in ast.walk(tree)
                        if isinstance(node, ast.ImportFrom) and node.module == 'serl_launcher.training'
                        for alias in node.names}
            self.assertTrue(names <= imported, f'{filename} must delegate to {names}')
            self.assertFalse(any(isinstance(node, ast.While) for node in ast.walk(tree)), filename)

class LifecycleTest(unittest.TestCase):
    def test_actor_startup_timeout_closes_environment(self):
        from serl_launcher import training
        import socket
        def free_port():
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', 0))
                return sock.getsockname()[1]
        env = TinyEnv()
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()):
            with self.assertRaises(TimeoutError):
                training.run_actor(env, options={'startup_timeout': .15,
                                   'request_timeout_ms': 50, 'port_number': free_port(),
                                   'broadcast_port': free_port()}, stop_event=threading.Event())
        self.assertTrue(env.closed)

    def test_actor_episode_lengths_are_per_episode(self):
        from serl_launcher import training
        requests = []
        class Client:
            def recv_network_callback(self, callback):
                pass
            def update(self):
                return True
            def request(self, kind, payload):
                requests.append(payload)
                return {}
        env = TinyEnv()
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()), \
             mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
             mock.patch('serl_launcher.training.rl._close_client'):
            training.run_actor(env, options={'random_steps': 3, 'max_steps': 3},
                               stop_event=threading.Event())
        lengths = [x['environment']['episode']['length'] for x in requests if 'environment' in x]
        self.assertEqual(lengths, [1, 1, 1])

    def test_reward_unlabelled_transition_is_skipped(self):
        from serl_launcher import training
        with tempfile.TemporaryDirectory() as tmp:
            env = TinyEnv([(False, True, {})])
            result = training.collect_reward(env, options={'reward_data_path': tmp,
                                             'max_steps': 1}, stop_event=threading.Event())
            self.assertEqual(result['successes'] + result['failures'], 0)

    def test_job_cancellation_during_replay_wait_returns_promptly(self):
        from serl_launcher.training.rl import _wait_for_replay
        from serl_launcher.training.common import normalize_options
        import time
        stop = threading.Event()
        class Server:
            def publish_network(self, params):
                stop.set()
        start = time.monotonic()
        self.assertFalse(_wait_for_replay([], [], normalize_options({}), stop, Server(),
                         type('Agent', (), {'state': type('State', (), {'params': {}})()})()))
        self.assertLess(time.monotonic() - start, 1.)

class NetworkContractTest(unittest.TestCase):
    def test_actor_rejects_remote_contract_before_environment_reset(self):
        from serl_launcher import training
        class Client:
            def recv_network_callback(self, callback):
                pass
            def request(self, kind, payload):
                self.kind, self.payload = kind, payload
                return {'accepted': False, 'error': 'action coordinates differ'}
            def update(self):
                pass
        client = Client()
        env = TinyEnv()
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()), \
             mock.patch('serl_launcher.training.rl._connect_client', return_value=client), \
             mock.patch('serl_launcher.training.rl._close_client'):
            with self.assertRaisesRegex(ValueError, 'action coordinates differ'):
                training.run_actor(env, options={'random_steps': 1, 'max_steps': 1,
                                   'env_contract': {'action_version': 2}}, stop_event=threading.Event())
        self.assertEqual(env.resets, 0)
        self.assertEqual(env.index, 0)
        self.assertTrue(env.closed)
        self.assertEqual(client.kind, 'validate-env')
        self.assertEqual(client.payload, {'action_version': 2})

    def test_contract_response_rejects_missing_and_different_contracts(self):
        import serl_launcher.training.rl as rl
        self.assertTrue(hasattr(rl, '_contract_response'), 'missing contract validator')
        contract = {'shape': [1, 3], 'actions': 'normalized-v1'}
        self.assertTrue(rl._contract_response(contract, dict(contract))['accepted'])
        self.assertFalse(rl._contract_response(contract, {'shape': [3]})['accepted'])
        self.assertFalse(rl._contract_response(None, contract)['accepted'])

    def test_trainer_config_includes_contract_request(self):
        from serl_launcher.training.rl import _trainer_config
        from serl_launcher.training.common import normalize_options
        self.assertIn('validate-env', _trainer_config(normalize_options({})).request_types)

    def test_actor_waits_for_initial_policy_when_no_random_phase(self):
        from serl_launcher import training
        class Client:
            def recv_network_callback(self, callback):
                pass
            def update(self):
                return True
            def request(self, *args):
                return {}
        env = TinyEnv()
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()), \
             mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
             mock.patch('serl_launcher.training.rl._close_client'):
            with self.assertRaisesRegex(TimeoutError, 'initial policy'):
                training.run_actor(env, options={'max_steps': 1, 'startup_timeout': .02},
                                   stop_event=threading.Event())
        self.assertEqual(env.resets, 0)
        self.assertEqual(env.index, 0)

class RewardObservationTest(unittest.TestCase):
    def test_reward_label_uses_environment_selected_observation(self):
        from serl_launcher import training
        with tempfile.TemporaryDirectory() as tmp:
            labelled_obs = TinyEnv().obs()
            labelled_obs['image'].fill(234)
            env = TinyEnv([(False, True, {'label': 1, 'label_observation': labelled_obs})])
            result = training.collect_reward(env, options={'reward_data_path': tmp,
                                             'successes_needed': 1}, stop_event=threading.Event())
            with open(result['success_path'], 'rb') as file:
                data = pickle.load(file)
            np.testing.assert_array_equal(data[0]['observations']['image'], labelled_obs['image'])

class RandomPhaseReadinessTest(unittest.TestCase):
    def test_actor_waits_when_random_exploration_ends(self):
        from serl_launcher import training
        class Client:
            def recv_network_callback(self, callback):
                pass
            def update(self):
                return True
            def request(self, *args):
                return {}
        env = TinyEnv([(False, False, {})])
        with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()), \
             mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
             mock.patch('serl_launcher.training.rl._close_client'):
            with self.assertRaisesRegex(TimeoutError, 'initial policy'):
                training.run_actor(env, options={'max_steps': 2, 'random_steps': 1,
                                   'startup_timeout': .02}, stop_event=threading.Event())
        self.assertEqual(env.index, 1)

class ActorPersistenceTest(unittest.TestCase):
    def test_actor_flush_filename_is_last_executed_step_on_cancellation(self):
        from serl_launcher import training
        with tempfile.TemporaryDirectory() as tmp:
            stop = threading.Event()
            env = TinyEnv(stop_event=stop)
            class Client:
                def recv_network_callback(self, callback):
                    pass
                def update(self):
                    pass
                def request(self, *args):
                    return {}
            with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()), \
                 mock.patch('serl_launcher.training.rl._connect_client', return_value=Client()), \
                 mock.patch('serl_launcher.training.rl._close_client'):
                training.run_actor(env, options={'checkpoint_path': tmp, 'max_steps': 10,
                                   'random_steps': 10}, stop_event=stop)
            self.assertEqual([p.name for p in Path(tmp, 'buffer').glob('*.pkl')], ['transitions_0.pkl'])

class ReviewerRegressionTest(unittest.TestCase):
    def test_actor_refuses_existing_replay_without_resume(self):
        from serl_launcher import training
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'buffer'
            directory.mkdir()
            original = pickle.dumps([{'unchanged': True}])
            target = directory / 'transitions_0.pkl'
            target.write_bytes(original)
            env = TinyEnv()
            with mock.patch('serl_launcher.training.rl.create_agent', return_value=object()):
                with self.assertRaisesRegex(FileExistsError, 'resume'):
                    training.run_actor(env, options={'checkpoint_path': tmp}, stop_event=threading.Event())
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(env.resets, 0)
            self.assertTrue(env.closed)

    def test_evaluation_requires_checkpoint_before_agent_creation(self):
        from serl_launcher import training
        for options in ({}, {'checkpoint_path': tempfile.gettempdir() + '/no-such-eval-checkpoints'}):
            env = TinyEnv()
            with mock.patch('serl_launcher.training.rl.create_agent') as create:
                with self.assertRaisesRegex((ValueError, FileNotFoundError), '[Cc]heckpoint'):
                    training.evaluate(env, options=options, stop_event=threading.Event())
            self.assertEqual(env.resets, 0)
            self.assertTrue(env.closed)
            create.assert_not_called()

    def test_primary_step_error_survives_collection_close_failure(self):
        from serl_launcher import training
        class BrokenEnv(TinyEnv):
            def step(self, action):
                raise RuntimeError('primary sensor failure')
            def close(self):
                self.closed = True
                raise OSError('secondary close failure')
        with tempfile.TemporaryDirectory() as tmp:
            env = BrokenEnv()
            with self.assertRaisesRegex(RuntimeError, 'primary sensor failure') as caught:
                training.collect_demos(env, options={'demo_output_path': tmp + '/demo.pkl'},
                                       stop_event=threading.Event())
            self.assertTrue(env.closed)
            self.assertIn('secondary close failure', ' '.join(getattr(caught.exception, '__notes__', [])))

    def test_primary_actor_model_error_survives_close_failure(self):
        from serl_launcher import training
        class BrokenEnv(TinyEnv):
            def close(self):
                self.closed = True
                raise OSError('secondary close failure')
        env = BrokenEnv()
        with mock.patch('serl_launcher.training.rl.create_agent', side_effect=RuntimeError('primary model failure')):
            with self.assertRaisesRegex(RuntimeError, 'primary model failure'):
                training.run_actor(env, options={}, stop_event=threading.Event())
        self.assertTrue(env.closed)

    def test_legacy_collection_main_returns_success_exit_code(self):
        code = '''
import sys, types, tempfile
sys.path.insert(0, 'examples')
from test_callable_training import TinyEnv
mapping = types.ModuleType('experiments.mappings')
class Config:
 def get_environment(self, **kwargs): return TinyEnv()
mapping.CONFIG_MAPPING = {'tiny': Config}
sys.modules['experiments.mappings'] = mapping
import record_demos
record_demos.FLAGS(['record_demos', '--exp_name=tiny', '--successes_needed=1',
                          '--demo_output_path=' + tempfile.gettempdir() + '/tiny-cli-empty.pkl'])
assert record_demos.main([]) is None, 'absl.app.run treats a returned dict as exit failure'
'''
        subprocess.run([sys.executable, '-c', code], check=True,
                       env={**os.environ, 'PYTHONPATH': 'serl_launcher:tests'})

class ReplayLoadingCancellationTest(unittest.TestCase):
    def test_replay_loading_observes_cancellation_between_transitions(self):
        from serl_launcher.training.rl import _insert_dataset
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'demos.pkl'
            path.write_bytes(pickle.dumps([{'actions': [0]}] * 3))
            stop = threading.Event()
            class Buffer:
                count = 0
                def insert(self, transition):
                    self.count += 1
                    stop.set()
            buffer = Buffer()
            self.assertFalse(_insert_dataset(buffer, [path], False, stop_event=stop))
            self.assertEqual(buffer.count, 1)

class ShutdownOrderTest(unittest.TestCase):
    def test_server_receive_thread_exits_before_socket_is_closed(self):
        from serl_launcher.training.rl import _close_server
        actions = []
        class Endpoint:
            is_kill = False
        endpoint = Endpoint()
        class Thread:
            def join(self, timeout):
                self.assert_kill = endpoint.is_kill
                actions.append('join')
            def is_alive(self):
                return False
        class Server:
            req_rep_server = endpoint
            thread = Thread()
            def stop(self):
                actions.append('close')
        server = Server()
        _close_server(server)
        self.assertEqual(actions, ['join', 'close'])
        self.assertTrue(server.thread.assert_kill)

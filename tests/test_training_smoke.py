"""Real CPU training smoke tests (RUN_TRAINING_SMOKE=1).

The network tests need loopback permission. No physical environment is used.
"""
import importlib.abc
import os
from pathlib import Path
import pickle
import socket
import sys
import tempfile
import threading
import unittest

import numpy as np

from test_callable_training import TinyEnv


class NoRobot(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'experiments', 'franka_env', 'rospy', 'rclpy', 'mrui'}:
            raise AssertionError('Unexpected robot dependency: ' + fullname)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def transitions(env):
    result = []
    for i in range(4):
        obs = env.obs()
        env.index += 1
        action = np.zeros(env.action_space.shape, np.float32)
        action[0] = .1
        result.append(dict(observations=obs, next_observations=env.obs(),
                           actions=action, rewards=1.,
                           masks=0., dones=True, grasp_penalty=0.))
    return result


@unittest.skipUnless(os.getenv('RUN_TRAINING_SMOKE') == '1', 'set RUN_TRAINING_SMOKE=1 for real CPU training')
class RealTrainingSmokeTest(unittest.TestCase):
    def setUp(self):
        self.guard = NoRobot()
        sys.meta_path.insert(0, self.guard)

    def tearDown(self):
        sys.meta_path.remove(self.guard)

    def test_spaces_only_learner_performs_sac_update_and_saves_checkpoint(self):
        from serl_launcher.training import run_learner
        env = TinyEnv()
        with tempfile.TemporaryDirectory() as tmp:
            data = transitions(env)
            demo = Path(tmp) / 'demos.pkl'
            demo.write_bytes(pickle.dumps(data))
            buffer_dir = Path(tmp) / 'buffer'
            buffer_dir.mkdir()
            (buffer_dir / 'transitions_0.pkl').write_bytes(pickle.dumps(data))
            result = run_learner(env.observation_space, env.action_space, options={
                'demo_paths': [str(demo)], 'checkpoint_path': tmp, 'resume': True,
                'encoder_type': 'resnet', 'image_keys': ['image'], 'batch_size': 2,
                'max_steps': 1, 'cta_ratio': 1, 'replay_buffer_capacity': 16,
                'training_starts': 1, 'replay_wait_timeout': 2., 'debug': True,
                'port_number': free_port(), 'broadcast_port': free_port()},
                stop_event=threading.Event())
            self.assertEqual(result['updates'], 1)
            self.assertTrue((Path(tmp) / 'checkpoint_0').exists())

    def test_hybrid_gripper_samples_and_updates_without_pretrained_download(self):
        import jax
        from serl_launcher.training import create_agent
        from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
        env = TinyEnv()
        import gymnasium as gym
        env.action_space = gym.spaces.Box(-1, 1, (7,), np.float32)
        agent = create_agent(env.observation_space, env.action_space, options={
            'encoder_type': 'resnet', 'image_keys': ['image'],
            'setup_mode': 'single-arm-learned-gripper'})
        buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space, env.action_space, capacity=16,
            image_keys=['image'], include_grasp_penalty=True)
        for transition in transitions(env):
            buffer.insert(transition)
        batch = buffer.sample(2, pack_obs_and_next_obs=True)
        agent, info = agent.update(batch, networks_to_update=frozenset(
            {'actor', 'critic', 'grasp_critic', 'temperature'}))
        self.assertTrue(all(np.isfinite(np.asarray(value)).all()
                            for value in jax.tree_util.tree_leaves(info)))
        action = np.asarray(agent.sample_actions(env.obs(), seed=jax.random.PRNGKey(0)))
        self.assertEqual(action.shape, env.action_space.shape)
        self.assertIn(float(action[-1]), (-1., 0., 1.))

    def test_spaces_only_reward_classifier_updates_and_saves(self):
        from serl_launcher.training import train_reward
        env = TinyEnv()
        with tempfile.TemporaryDirectory() as tmp:
            data_path = Path(tmp) / 'data'
            data_path.mkdir()
            for label in (0, 1):
                data = transitions(env)
                for item in data:
                    item['labels'] = label
                (data_path / f'label_{label}.pkl').write_bytes(pickle.dumps(data))
            result = train_reward(env.observation_space, env.action_space, options={
                'reward_data_path': str(data_path), 'classifier_path': tmp + '/classifier',
                'classifier_keys': ['image'], 'batch_size': 2, 'num_epochs': 1,
                'replay_buffer_capacity': 16}, stop_event=threading.Event())
            self.assertEqual(result['epochs'], 1)
            self.assertTrue(np.isfinite(result['loss']))
            self.assertTrue((Path(tmp) / 'classifier' / 'checkpoint_1').exists())

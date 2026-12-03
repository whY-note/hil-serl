"""Shared portable training options and transition serialization."""
from collections.abc import Mapping
import copy
from itertools import count
import os
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np

DEFAULTS = dict(
    seed=42, image_keys=('image',), classifier_keys=('image',),
    setup_mode='single-arm-fixed-gripper', encoder_type='resnet-pretrained',
    discount=.97, batch_size=256, cta_ratio=2, max_steps=1_000_000,
    replay_buffer_capacity=200_000, random_steps=0, training_starts=100,
    steps_per_update=50, log_period=10, checkpoint_period=0, buffer_period=0,
    ip='localhost', port_number=5588, broadcast_port=5589, demo_paths=(),
    checkpoint_path=None, classifier_path=None, reward_data_path=None,
    demo_output_path=None, demo_output_format='legacy', debug=True, eval_checkpoint_step=0, eval_n_trajs=5,
    successes_needed=20, episodes=0, num_epochs=150, resume=False,
    startup_timeout=30., replay_wait_timeout=300., request_timeout_ms=800,
)


def normalize_options(options):
    if not isinstance(options, Mapping):
        raise TypeError('options must be a flat mapping')
    result = dict(DEFAULTS)
    result.update(options)
    if result['demo_output_format'] not in ('legacy', 'episodes'):
        raise ValueError('demo_output_format must be legacy or episodes')
    for key in ('image_keys', 'classifier_keys', 'demo_paths'):
        value = result[key]
        if isinstance(value, (str, os.PathLike)):
            value = (str(value),)
        result[key] = tuple(value or ())
    for key in ('max_steps', 'random_steps', 'training_starts', 'log_period',
                'checkpoint_period', 'buffer_period', 'eval_checkpoint_step',
                'eval_n_trajs', 'successes_needed', 'episodes', 'num_epochs'):
        if result[key] is None:
            result[key] = DEFAULTS[key]
        result[key] = int(result[key])
        if result[key] < 0:
            raise ValueError(f'{key} must be nonnegative')
    for key in ('batch_size', 'cta_ratio', 'replay_buffer_capacity', 'steps_per_update',
                'port_number', 'broadcast_port', 'request_timeout_ms'):
        result[key] = int(result[key])
        if result[key] <= 0:
            raise ValueError(f'{key} must be positive')
    for key in ('startup_timeout', 'replay_wait_timeout'):
        result[key] = float(result[key])
        if result[key] <= 0 or not np.isfinite(result[key]):
            raise ValueError(f'{key} must be finite and positive')
    return result


def within_budget(completed, limit):
    """Zero disables a run budget; positive limits are exclusive upper bounds."""
    return limit == 0 or completed < limit


def step_range(start, limit):
    """Retain cumulative resume indices, with an unbounded zero-limit iterator."""
    return count(start) if limit == 0 else range(start, limit)


def cancelled(stop_event):
    return stop_event.is_set()


def run_cleanup(*callbacks):
    """Run every cleanup while preserving a job's active primary exception."""
    primary = sys.exc_info()[1]
    first_error = None
    for callback in callbacks:
        try:
            callback()
        except BaseException as error:
            target = primary if primary is not None else first_error
            if target is None:
                first_error = error
            else:
                note = f'Cleanup also failed: {type(error).__name__}: {error}'
                if hasattr(target, 'add_note'):
                    target.add_note(note)
                else:  # Python 3.10 is supported by the original HIL-SERL env.
                    target.__dict__.setdefault('__notes__', []).append(note)
                if target.__cause__ is None:
                    # Avoid a cycle from the cleanup error's automatic context.
                    error.__context__ = None
                    target.__cause__ = error
    if primary is None and first_error is not None:
        raise first_error


def make_transition(observation, action, next_observation, reward,
                    terminated, truncated, info, *, include_info=False):
    """Store the actual command in the caller's algorithm action coordinates.

    A time limit ends an episode but still permits value bootstrapping.
    Environment implementations must expose executed_action in the same action
    coordinates accepted by step; this module never rescales it.
    """
    executed = info.get('executed_action', info.get('intervene_action', action))
    transition = dict(observations=observation, actions=np.asarray(executed),
                      next_observations=next_observation, rewards=float(reward),
                      masks=1. - bool(terminated),
                      dones=bool(terminated or truncated))
    if 'grasp_penalty' in info:
        transition['grasp_penalty'] = info['grasp_penalty']
    if include_info:
        transition['infos'] = info
    return copy.deepcopy(transition)


def dump_transitions(path, transitions):
    """Atomically preserve the existing list-of-transitions pickle format."""
    path = Path(path).expanduser().absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, tmp = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(descriptor, 'wb') as file:
            pickle.dump(transitions, file, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return str(path)


def load_transitions(paths):
    for path in paths:
        path = Path(path).expanduser()
        if path.is_dir():
            from .demo_collection import read_collection
            transitions = read_collection(path)
        else:
            with path.open('rb') as file:
                transitions = pickle.load(file)
            if not isinstance(transitions, list):
                raise ValueError(f'{path}: expected a list of transitions')
        for original in transitions:
            transition = copy.deepcopy(original)
            if 'grasp_penalty' not in transition:
                penalty = transition.get('infos', {}).get('grasp_penalty')
                if penalty is not None:
                    transition['grasp_penalty'] = penalty
            yield transition


def require_pretrained_weights():
    """Keep library startup bounded: the legacy helper has no download timeout."""
    path = Path('~/.serl/resnet10_params.pkl').expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f'Pretrained ResNet-10 weights are required at {path}. '
            'Populate the HIL-SERL pretrained cache before launching this job, '
            'or use encoder_type="resnet" for SAC without pretrained weights.')

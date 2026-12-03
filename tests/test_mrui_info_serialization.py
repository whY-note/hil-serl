"""Exercise real MRUI canonical info at the portable dataset boundary."""
import pickle
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np

from mrui.schema.action import CanonicalAction, CartesianPoseCommand, GripperPositionCommand
from mrui.schema.common import Pose
from test_mrui_adapter import FakeEnv
from test_mrui_adapter import spec as spec


class CanonicalInfoEnv(FakeEnv):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        info['submitted_action'] = CanonicalAction({
            'arm': CartesianPoseCommand(Pose((.3, .1, .4), (0, 0, 0, 1), 'base')),
            'gripper': GripperPositionCommand(0.),
        })
        info['source_age_ms'] = MappingProxyType({'state:arm': 2.5})
        self.last_info = info
        return obs, reward, terminated, truncated, info


def test_adapter_info_can_be_deepcopied_pickled_and_preserves_original(spec):
    from examples.mrui.adapter import SingleFrame
    from serl_launcher.training.common import make_transition
    env = CanonicalInfoEnv(*spec.environment.spaces())
    wrapped = SingleFrame(env)
    before, _ = wrapped.reset()
    after, reward, terminated, truncated, info = wrapped.step(np.zeros(7))
    transition = make_transition(before, np.zeros(7), after, reward, terminated,
                                 truncated, info, include_info=True)
    saved = pickle.loads(pickle.dumps(transition))
    submitted = saved['infos']['submitted_action']
    assert submitted['targets']['arm']['pose'] == {
        'position_m': [.3, .1, .4], 'orientation_xyzw': [0., 0., 0., 1.], 'frame': 'base',
    }
    assert submitted['targets']['gripper'] == {'open_fraction': 0.}
    assert saved['infos']['source_age_ms'] == {'state:arm': 2.5}
    assert saved['infos']['label_observation']['image'].shape == (1, 8, 8, 3)
    assert saved['grasp_penalty'] == -.1
    np.testing.assert_allclose(saved['actions'], np.full(7, .25))
    assert isinstance(env.last_info['submitted_action'], CanonicalAction)
    assert isinstance(env.last_info['submitted_action'].targets, MappingProxyType)
    assert env.last_info['label_observation']['image'].shape == (8, 8, 3)
    info['executed_action'][0] = .9
    assert saved['actions'][0] == .25


def test_real_demo_collection_saves_canonical_info(spec, tmp_path, monkeypatch):
    from examples.mrui import adapter
    env = CanonicalInfoEnv(*spec.environment.spaces())
    monkeypatch.setattr(adapter, 'make_client', lambda *a: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(adapter, 'make_environment', lambda *a, **k: env)
    options = adapter.job_options(spec, output_dir=tmp_path, overrides={'episodes': 2})
    result = adapter.run('collect-demos', spec, options)
    assert env.closed and result['episodes'] == result['successes'] == 2
    from serl_launcher.training.common import load_transitions

    assert len(list(Path(result['path']).glob('episode_*.pkl'))) == 2
    rows = list(load_transitions([result['path']]))
    assert len(rows) == 2
    assert rows[0]['infos']['submitted_action']['targets']['gripper']['open_fraction'] == 0.
    np.testing.assert_allclose(rows[0]['actions'], np.full(7, .25))

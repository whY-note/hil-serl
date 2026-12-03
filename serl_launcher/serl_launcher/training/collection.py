"""Environment-only collection: no robot, JAX, or experiment imports."""
import copy
from pathlib import Path
import sys
import time

import numpy as np

from .common import (cancelled, dump_transitions, make_transition, normalize_options,
                     run_cleanup, within_budget)


def collect_demos(env, *, options, stop_event):
    """Collect demos as a legacy success list or a resumable episode directory.

    The function owns and closes env. Directory mode saves every completed
    episode before the next reset; replay loading selects successful episodes.
    Incomplete trajectories are excluded in both formats.
    """
    transitions, trajectory = [], []
    successes = episodes = steps = 0
    path = None
    writer = None
    directory_mode = False
    saved_transitions = 0
    try:
        opts = normalize_options(options)
        directory_mode = opts['demo_output_format'] == 'episodes'
        path = opts['demo_output_path'] or (
            f'demo_data/demos_{time.time_ns()}' + ('' if directory_mode else '.pkl'))
        if directory_mode:
            from .demo_collection import DemoCollection
            writer = DemoCollection(path, opts.get('env_contract')).__enter__()
        def collecting():
            return (not cancelled(stop_event)
                    and within_budget(steps, opts['max_steps'])
                    and within_budget(episodes, opts['episodes'])
                    and within_budget(successes, opts['successes_needed']))

        if collecting():
            obs, _ = env.reset()
            while collecting():
                if cancelled(stop_event):
                    break
                before = copy.deepcopy(obs)
                action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
                obs, reward, terminated, truncated, info = env.step(action)
                trajectory.append(make_transition(before, action, obs, reward,
                                  terminated, truncated, info, include_info=True))
                steps += 1
                if terminated or truncated:
                    success = bool(info.get('succeed', bool(reward)))
                    outcome = 'success' if success else 'timeout' if truncated else 'failure'
                    if writer is not None:
                        writer.write(trajectory, outcome)
                        saved_transitions += len(trajectory)
                    episodes += 1
                    if success:
                        if writer is None:
                            transitions.extend(trajectory)
                        successes += 1
                    episode_id = writer.next_id - 1 if writer is not None else episodes
                    total_successes = writer.successes if writer is not None else successes
                    total_failures = writer.failures if writer is not None else episodes - successes
                    print(f'[Demo] Episode {episode_id} {outcome.upper()} | '
                          f'Successes: {total_successes} | Failures: {total_failures}',
                          file=sys.stderr, flush=True)
                    trajectory = []
                    if collecting():
                        obs, _ = env.reset()
    finally:
        run_cleanup(lambda: dump_transitions(path, transitions)
                    if path is not None and not directory_mode else None,
                    env.close, lambda: writer.close() if writer is not None else None)
    return dict(path=str(Path(path).expanduser().absolute()), successes=successes,
                transitions=saved_transitions if directory_mode else len(transitions),
                steps=steps, episodes=episodes, cancelled=cancelled(stop_event))


def collect_reward(env, *, options, stop_event):
    """Collect binary info['label'] samples into success/failure pickle lists.

    The function owns and closes env. info['label_observation'] can select the
    observation matching the label; otherwise the historical pre-step image is
    used. An absent/None label
    skips the sample; it must never silently become a negative training example.
    """
    successes, failures = [], []
    paths = None
    steps = episodes = 0
    try:
        opts = normalize_options(options)
        directory = Path(opts['reward_data_path'] or 'classifier_data').expanduser()
        stamp = time.time_ns()
        paths = (directory / f'success_images_{stamp}.pkl',
                 directory / f'failure_images_{stamp}.pkl')
        def collecting():
            return (not cancelled(stop_event)
                    and within_budget(steps, opts['max_steps'])
                    and within_budget(episodes, opts['episodes'])
                    and within_budget(len(successes), opts['successes_needed']))

        if collecting():
            obs, _ = env.reset()
            while collecting():
                if cancelled(stop_event):
                    break
                before = copy.deepcopy(obs)
                action = np.zeros(env.action_space.shape, dtype=env.action_space.dtype)
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                label = info.get('label')
                if label is not None:
                    if label not in (0, 1):
                        raise ValueError('info["label"] must be binary (0 or 1) or None')
                    labelled_obs = info.get('label_observation', before)
                    transition = make_transition(labelled_obs, action, obs, reward,
                                                 terminated, truncated, info)
                    transition['labels'] = int(label)
                    (successes if label else failures).append(transition)
                if terminated or truncated:
                    episodes += 1
                    if collecting():
                        obs, _ = env.reset()
    finally:
        run_cleanup(lambda: dump_transitions(paths[0], successes) if paths is not None else None,
                    lambda: dump_transitions(paths[1], failures) if paths is not None else None,
                    env.close)
    return dict(success_path=str(paths[0].absolute()), failure_path=str(paths[1].absolute()),
                successes=len(successes), failures=len(failures), steps=steps, episodes=episodes,
                cancelled=cancelled(stop_event))

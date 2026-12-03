"""Callable HIL-SERL jobs for caller-provided Gymnasium environments/spaces.

All options are plain mappings. Every job accepts a threading.Event-compatible
stop_event. Environment jobs own/close their environment; offline jobs use only
spaces and never construct a robot environment. Observations are already stacked
(time, ...), just as required by the original HIL-SERL agents.
"""
from .collection import collect_demos, collect_reward
from .rl import create_agent, evaluate, run_actor, run_learner
from .reward import train_reward

__all__ = ['run_actor', 'run_learner', 'evaluate', 'collect_demos',
           'collect_reward', 'train_reward', 'create_agent']

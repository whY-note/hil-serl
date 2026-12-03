#!/usr/bin/env python3
"""Original Franka CLI; portable actor/learner jobs live in serl_launcher.training."""
import threading

from absl import app, flags
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.training import run_actor, run_learner, evaluate
from _training_frontend import config_options

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Name of experiment corresponding to folder.')
flags.DEFINE_integer('seed', 42, 'Random seed.')
flags.DEFINE_boolean('learner', False, 'Whether this is a learner.')
flags.DEFINE_boolean('actor', False, 'Whether this is an actor.')
flags.DEFINE_string('ip', 'localhost', 'IP address of the learner.')
flags.DEFINE_multi_string('demo_path', None, 'Path to the demo data.')
flags.DEFINE_string('checkpoint_path', None, 'Path to save checkpoints.')
flags.DEFINE_integer('eval_checkpoint_step', 0, 'Step to evaluate the checkpoint.')
flags.DEFINE_integer('eval_n_trajs', 0, 'Number of trajectories to evaluate.')
flags.DEFINE_boolean('save_video', False, 'Save video.')
flags.DEFINE_boolean('debug', False, 'Debug mode disables wandb logging.')
flags.DEFINE_boolean('resume', False, 'Explicitly resume a saved checkpoint and replay buffers.')
flags.DEFINE_integer('port_number', 5588, 'Learner request port.')
flags.DEFINE_integer('broadcast_port', 5589, 'Learner parameter broadcast port.')


def main(_):
    from experiments.mappings import CONFIG_MAPPING
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError('Experiment folder not found.')
    if FLAGS.learner == FLAGS.actor:
        raise ValueError('Choose exactly one of --learner or --actor')
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    options = config_options(
        config, seed=FLAGS.seed, ip=FLAGS.ip, demo_paths=FLAGS.demo_path or [],
        checkpoint_path=FLAGS.checkpoint_path,
        eval_checkpoint_step=FLAGS.eval_checkpoint_step, eval_n_trajs=FLAGS.eval_n_trajs,
        debug=FLAGS.debug, resume=FLAGS.resume, exp_name=FLAGS.exp_name,
        port_number=FLAGS.port_number, broadcast_port=FLAGS.broadcast_port)
    env = config.get_environment(fake_env=FLAGS.learner,
                                 save_video=FLAGS.save_video, classifier=True)
    stop_event = threading.Event()
    if FLAGS.learner:
        try:
            observation_space, action_space = env.observation_space, env.action_space
        finally:
            env.close()
        result = run_learner(observation_space, action_space, options=options, stop_event=stop_event)
        print(result)
        return
    env = RecordEpisodeStatistics(env)
    job = evaluate if FLAGS.eval_checkpoint_step else run_actor
    result = job(env, options=options, stop_event=stop_event)
    print(result)


if __name__ == '__main__':
    app.run(main)

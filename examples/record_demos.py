"""Compatibility CLI for collecting demonstrations with a Franka experiment."""
import threading

from absl import app, flags
from serl_launcher.training import collect_demos
from _training_frontend import config_options

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Name of experiment corresponding to folder.')
flags.DEFINE_integer('successes_needed', 20, 'Number of successful demos to collect.')
flags.DEFINE_string('demo_output_path', None, 'Output list-of-transitions pickle path.')


def main(_):
    from experiments.mappings import CONFIG_MAPPING
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError('Experiment folder not found.')
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=False, save_video=False, classifier=True)
    result = collect_demos(env, options=config_options(
        config, successes_needed=FLAGS.successes_needed,
        demo_output_path=FLAGS.demo_output_path), stop_event=threading.Event())
    print(result)


if __name__ == '__main__':
    app.run(main)

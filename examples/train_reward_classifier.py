"""Compatibility CLI: obtain experiment spaces, then train without an environment."""
import threading

from absl import app, flags
from serl_launcher.training import train_reward
from _training_frontend import config_options

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Name of experiment corresponding to folder.')
flags.DEFINE_integer('num_epochs', 150, 'Number of training epochs.')
flags.DEFINE_integer('batch_size', 256, 'Batch size.')
flags.DEFINE_string('reward_data_path', './classifier_data', 'Reward dataset directory.')
flags.DEFINE_string('classifier_path', './classifier_ckpt', 'Classifier checkpoint directory.')
flags.DEFINE_boolean('resume', False, 'Resume classifier checkpoint.')


def main(_):
    from experiments.mappings import CONFIG_MAPPING
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError('Experiment folder not found.')
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=True, save_video=False, classifier=False)
    try:
        observation_space, action_space = env.observation_space, env.action_space
    finally:
        env.close()
    result = train_reward(observation_space, action_space, options=config_options(
        config, num_epochs=FLAGS.num_epochs, batch_size=FLAGS.batch_size,
        reward_data_path=FLAGS.reward_data_path, classifier_path=FLAGS.classifier_path,
        resume=FLAGS.resume), stop_event=threading.Event())
    print(result)


if __name__ == '__main__':
    app.run(main)

"""Compatibility CLI: space-bar labels become the portable info['label'] field."""
import threading

import gymnasium as gym
from absl import app, flags
from serl_launcher.training import collect_reward
from _training_frontend import config_options

FLAGS = flags.FLAGS
flags.DEFINE_string('exp_name', None, 'Name of experiment corresponding to folder.')
flags.DEFINE_integer('successes_needed', 200, 'Number of successful transitions to collect.')
flags.DEFINE_string('reward_data_path', './classifier_data', 'Reward dataset directory.')


class KeyboardLabels(gym.Wrapper):
    def __init__(self, env, listener, pressed):
        super().__init__(env)
        self.listener, self.pressed = listener, pressed

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        info = dict(info)
        info['label'] = int(self.pressed.is_set())
        self.pressed.clear()
        return observation, reward, terminated, truncated, info

    def close(self):
        try:
            self.listener.stop()
            self.listener.join(timeout=2.)
        finally:
            self.env.close()


def main(_):
    from experiments.mappings import CONFIG_MAPPING
    from pynput import keyboard
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError('Experiment folder not found.')
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = config.get_environment(fake_env=False, save_video=False, classifier=False)
    pressed = threading.Event()

    def on_press(key):
        if key == keyboard.Key.space:
            pressed.set()

    listener = keyboard.Listener(on_press=on_press)
    try:
        listener.start()
    except BaseException:
        env.close()
        raise
    result = collect_reward(KeyboardLabels(env, listener, pressed), options=config_options(
        config, successes_needed=FLAGS.successes_needed,
        reward_data_path=FLAGS.reward_data_path), stop_event=threading.Event())
    print(result)


if __name__ == '__main__':
    app.run(main)

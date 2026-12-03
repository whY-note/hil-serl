"""MRUI RobotClient examples for the existing callable HIL-SERL training API."""

from pathlib import Path

HIL_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENDPOINT = "ipc:///tmp/mrui-franka-rl.sock"
MODES = ("collect-reward", "train-reward", "collect-demos", "learner", "actor", "evaluate")


def default_task_config():
    return HIL_ROOT.parent / "MRUI" / "configs" / "tasks" / "franka_dh_keyboard.yaml"

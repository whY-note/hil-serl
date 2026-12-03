"""One command line for collection, offline learning, acting and evaluation."""

import argparse
import json
import signal
import threading

from . import DEFAULT_ENDPOINT, MODES, default_task_config


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative (0 means unlimited)")
    return value


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=MODES)
    cli.add_argument("--task-config", default=str(default_task_config()))
    cli.add_argument("--task-name", default="task01",
                     help="Task directory under outputs/franka_hilserl (default: task01)")
    cli.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    cli.add_argument("--output-dir", help="Complete task output directory; overrides --task-name's default path")
    cli.add_argument("--instruction")
    cli.add_argument("--encoder-type")
    cli.add_argument("--ip", help="Agentlace learner host (default: localhost)")
    cli.add_argument("--max-steps", type=nonnegative_int,
                     help="Total environment steps / learner iterations (0 = unlimited; MRUI default)")
    cli.add_argument("--episodes", type=nonnegative_int,
                     help="Completed episodes for collection, actor or evaluation (0 = no extra cap)")
    cli.add_argument("--successes-needed", type=nonnegative_int,
                     help="Collection success target (0 = unlimited; MRUI default)")
    for name in (
        "batch-size",
        "seed",
        "cta-ratio",
        "replay-buffer-capacity",
        "training-starts",
        "steps-per-update",
        "checkpoint-period",
        "buffer-period",
        "num-epochs",
        "eval-n-trajs",
        "eval-checkpoint-step",
        "port-number",
        "broadcast-port",
    ):
        cli.add_argument("--" + name, type=int)
    for name in ("startup-timeout", "replay-wait-timeout"):
        cli.add_argument("--" + name, type=float)
    for name in ("checkpoint-path", "classifier-path", "reward-data-path"):
        cli.add_argument("--" + name)
    cli.add_argument("--demo-output-path", help="Demo collection directory; repeat to continue collecting")
    cli.add_argument(
        "--demo-path",
        action="append",
        dest="demo_paths",
        help="Demo collection directory or legacy pickle for learner; repeat to combine datasets",
    )
    cli.add_argument("--classifier-key", action="append", dest="classifier_keys")
    cli.add_argument("--resume", action="store_true", default=None)
    cli.add_argument("--debug", action=argparse.BooleanOptionalAction, default=None)
    return cli


def main(argv=None):
    command_line = parser()
    args = vars(command_line.parse_args(argv))
    mode = args.pop("mode")
    if mode in ("learner", "train-reward") and args["episodes"]:
        command_line.error("--episodes applies to collection, actor or evaluation; set it on the actor, not the learner")
    path = args.pop("task_config")
    task_name = args.pop("task_name")
    endpoint = args.pop("endpoint")
    output_dir = args.pop("output_dir")
    instruction = args.pop("instruction")
    from mrui.envs import TaskSpec

    from .adapter import job_options, run

    spec = TaskSpec.from_yaml(path)
    options = job_options(
        spec,
        task_name=task_name,
        output_dir=output_dir,
        overrides={key: value for key, value in args.items() if value is not None},
    )
    stop_event = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, lambda *_: stop_event.set())
    try:
        result = run(
            mode, spec, options, endpoint=endpoint, stop_event=stop_event, instruction=instruction
        )
        print(json.dumps(result, default=str, sort_keys=True))
        return result
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)

"""Plain HIL-SERL options for the MRUI Franka/DH keyboard task.

Robot/task configuration lives in MRUI; this file only configures learning.
"""

DEFAULT_OPTIONS = {
    "seed": 42,
    "encoder_type": "resnet-pretrained",
    "discount": 0.97,
    "batch_size": 256,
    "cta_ratio": 2,
    "max_steps": 0,
    "episodes": 0,
    "replay_buffer_capacity": 50000,
    "random_steps": 0,
    "training_starts": 100,
    "steps_per_update": 50,
    "log_period": 10,
    "checkpoint_period": 5000,
    "buffer_period": 1000,
    "successes_needed": 0,
    "num_epochs": 150,
    "eval_n_trajs": 10,
    "eval_checkpoint_step": 0,
    "debug": True,
    "resume": False,
    "ip": "localhost",
    "port_number": 5588,
    "broadcast_port": 5589,
    "startup_timeout": 30.0,
    "replay_wait_timeout": 300.0,
    "request_timeout_ms": 800,
}

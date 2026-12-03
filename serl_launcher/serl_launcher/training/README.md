# Callable training jobs

Install `serl_launcher` from this repository, then import from
`serl_launcher.training`. The module does not import experiment mappings, Franka,
ROS, or MRUI. Environment jobs accept any compatible Gymnasium environment;
offline jobs use only the supplied observation and action spaces.

```python
from threading import Event
from serl_launcher.training import run_actor, run_learner

stop = Event()
options = {
    "image_keys": ["wrist"],
    "setup_mode": "single-arm-learned-gripper",
    "encoder_type": "resnet",
    "demo_paths": ["demos.pkl"],
    "checkpoint_path": "checkpoints/run1",
    "debug": True,
}
# In separate processes, with matching options/spaces:
# run_learner(observation_space, action_space, options=options, stop_event=stop)
# run_actor(env, options=options, stop_event=stop)
```

All six jobs take keyword-only `options` (a flat mapping) and `stop_event`
(a `threading.Event` or equivalent with `is_set` and `wait`). `create_agent`
accepts spaces and keyword-only `options`. Defaults and supported fields are in
`common.DEFAULTS`; additional `env_contract` is a JSON-compatible dictionary
compared exactly between actor and learner before the actor resets or steps.

Run budgets use zero for unlimited: `max_steps` bounds environment interactions
(collection/actor/evaluation) or learner outer iterations; `episodes` bounds
completed collection/actor episodes, including failed/truncated ones;
`successes_needed` bounds collection successes (successful demos or positive
reward samples). Collection reports `episodes` as well as steps and successes.
Evaluation uses nonzero `episodes` in preference to `eval_n_trajs`, otherwise
retaining its finite evaluation default. Actor episode budgets restart for each
invocation, including resume; step indices retain their cumulative resume meaning.
A reached budget never triggers an extra environment reset. The learner has no
local environment episode counter; its caller must stop it separately.
Generic defaults remain one million steps and 20 collection successes for legacy
callers. The MRUI frontend overrides all three run budgets to zero by default.

Contracts should contain stable environment/action semantics, never run-specific
paths or timestamps. Legacy calls without a contract skip that request.

Observations must already be stacked: image `(T,H,W,C)` and state `(T,D)`.
The original hybrid algorithms require 7 actions for one arm and 14 for two;
the gripper component retains its original discrete SAC/DQN behavior. Learners
sample an even batch split equally between online and demonstration replay and
preserve the original critic-to-actor update ratio.

The environment owns action conversion. Each transition stores
`info["executed_action"]`, falling back to `intervene_action` and finally the
requested action, in the same algorithm coordinates accepted by `step`.
`dones` includes termination and truncation; `masks` is zero only on termination.
Human interventions are also queued to demonstration replay. Learned gripper
transitions carry `grasp_penalty` (zero when absent).

- `collect_demos` saves completed successful trajectories to `demo_output_path`
  as a list of transitions by default (`demo_output_format="legacy"`).
  `info["succeed"]` selects success, with reward as the legacy fallback.
  With `demo_output_format="episodes"`, `demo_output_path` is a collection
  directory and `env_contract` is required. Every completed success, failure,
  or timeout is saved durably before the next reset, under a versioned
  `episode_NNNNNN.pkl` packet. The packet contains `episode_id`, `contract_id`,
  `outcome`, and `transitions`; `contract_id` is the SHA-256 of the manifest's
  canonical JSON (sorted keys, compact separators). Reopening validates
  `mrui_contract.json`, takes a writer lock, and appends after the largest
  existing episode number. It returns `path`, counts for this invocation, and
  `cancelled`; `transitions` counts all saved outcomes in directory mode.
  Incomplete trajectories are excluded in both formats. MRUI uses directory
  mode by default, while the compatibility CLI retains legacy list output.
- `load_transitions` accepts mixed legacy pickle files and collection
  directories. Directory episodes are checked against their manifest and read
  in numeric order; only successful episodes enter demonstration replay.
  Missing manifests, invalid episode formats, and corrupt or foreign packets
  raise errors rather than silently omitting data.
- `collect_reward` writes success/failure pickle lists in `reward_data_path`.
  It reads binary `info["label"]`; absent/None labels are skipped. A supplied
  `info["label_observation"]` selects the image matching that label, otherwise
  the pre-step observation is used. The result includes `success_path`,
  `failure_path`, counts, and `cancelled`.
- `train_reward` reads labelled lists from a `reward_data_path` directory or
  single pickle. Legacy filenames containing `success`/`failure` infer labels
  when no `labels` field is present. Both classes are required. It saves the
  classifier to `classifier_path` and returns epochs, loss, and accuracy.
- `evaluate` restores `eval_checkpoint_step` or the latest available checkpoint
  in `checkpoint_path`, and returns episode counts, success rate, and returns.

All environment jobs close their supplied environment in `finally`. Collection
and actor buffers flush on completion, cancellation, or error. Actor persistence
uses `checkpoint_path/buffer` and `checkpoint_path/demo_buffer`; latest buffered
step controls actor resumption. `resume=True` restores learner/classifier
checkpoints and replay; existing checkpoints require explicit resume. No job
prompts for stdin. The caller is responsible for validating artifact contracts
before passing datasets/checkpoints.

Network startup has `startup_timeout` (30 seconds), `request_timeout_ms` (800),
and replay filling has `replay_wait_timeout` (300 seconds). Waits poll the stop
event. The actor waits for the learner's initial parameters before policy
sampling; an explicit `random_steps` exploration phase may precede publication.
Cancellation is observed between environment calls/JAX updates, so those calls
must also be bounded by the caller's environment implementation.

The existing frozen reward classifier and `resnet-pretrained` SAC require
`~/.serl/resnet10_params.pkl`. Missing weights cause an actionable error before
the legacy helper can enter its unbounded download. `encoder_type="resnet"`
uses no pretrained download for SAC. `debug=True` disables online W&B creation.
The original four experiment CLI scripts remain compatibility frontends.

Run the fast contracts and real local Agentlace lifecycle checks:

```bash
PYTHONPATH=serl_launcher python -m pytest tests/test_callable_training.py tests/test_agentlace_training.py
```

Run real tiny SAC, hybrid, and classifier update/checkpoint tests with
`RUN_TRAINING_SMOKE=1`. Set `JAX_PLATFORMS=cpu` for CPU. For the current local
GPU installation, launch with command-local `LD_LIBRARY_PATH=` so the matching
Python CUDA libraries take precedence over system CUDA 12.4/13.0, and set
`XLA_PYTHON_CLIENT_PREALLOCATE=false` when sharing the GPU. Loopback socket
permission is needed for the Agentlace tests. No test performs robot I/O.

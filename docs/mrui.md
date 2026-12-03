# An Example: MRUI Franka + DH + keyboard workflow

MRUI handles hardware and control; HIL-SERL handles collection, SAC/RLPD training,
and evaluation. They communicate over local IPC. Learner and classifier training
run without a robot service.

## 1. Install the adapter environment

Reuse the existing HIL-SERL JAX/Flax/CUDA environment. Keep the MRUI hardware
service in its working environment.

```bash
export MRUI_ROOT=/data1t/haowenYan/projects/MRUI
export HIL_ROOT=/data1t/haowenYan/projects/hil-serl
export HIL_PYTHON=/home/smartmore/miniconda3/envs/hil-serl/bin/python
cd "$HIL_ROOT"
uv venv --system-site-packages --python "$HIL_PYTHON" .venv-mrui
export ADAPTER_PYTHON="$HIL_ROOT/.venv-mrui/bin/python"
uv pip install --python "$ADAPTER_PYTHON" --no-deps -e "$MRUI_ROOT" -e "$HIL_ROOT/serl_launcher"
uv pip install --python "$ADAPTER_PYTHON" --no-deps "loguru==0.7.3"
export PYTHONPATH="$HIL_ROOT/serl_launcher:$MRUI_ROOT:$HIL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$ADAPTER_PYTHON" -c 'import gymnasium, cv2, yaml, loguru, msgpack, zmq; import serl_launcher; print(serl_launcher.__file__)'
"$ADAPTER_PYTHON" -m examples.mrui --help
```

Check that the printed `serl_launcher` path belongs to this checkout. The adapter
uses Python 3.10+ and needs no robot SDKs, ROS, or `serl_robot_infra`.

Default `resnet-pretrained` policies and reward classifiers require
`~/.serl/resnet10_params.pkl`; missing weights cause an error, with no automatic
download. If needed, provision the trusted file from
`examples/experiments/resnet10_params.pkl`. `--encoder-type resnet` avoids this
requirement for SAC only. Keep the same encoder across stages sharing artifacts.

## 2. Set paths in each adapter terminal

Run these exports in every collection, learner, actor, or evaluation terminal:

```bash
export MRUI_ROOT=/data1t/haowenYan/projects/MRUI
export HIL_ROOT=/data1t/haowenYan/projects/hil-serl
export ADAPTER_PYTHON="$HIL_ROOT/.venv-mrui/bin/python"
export PYTHONPATH="$HIL_ROOT/serl_launcher:$MRUI_ROOT:$HIL_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TASK_CONFIG="$MRUI_ROOT/configs/tasks/insert_typeC_random_init.yaml"
export OUTPUT_DIR="$HIL_ROOT/outputs/franka_hilserl/task01"
export ENDPOINT=ipc:///tmp/mrui-franka-rl.sock
cd "$HIL_ROOT"
```

Use the same task YAML, task name, and output directory throughout. The default
is `task01`; when switching tasks, pass `--task-name task02` to both the service
and adapter. `--output-dir` selects the complete task directory.

## 3. Start the MRUI service

Configure Franka IP, DH serial port, and camera serial numbers in
`MRUI/configs/franka_hilserl.yaml`. Set workspace, action scales, image crops,
and episode limits in the task YAML. The supplied task uses seven-dimensional
actions and `front`/`wrist` RGB observations.

In a terminal using the MRUI hardware environment:

```bash
export MRUI_ROOT=/data1t/haowenYan/projects/MRUI
cd "$MRUI_ROOT"
python -m mrui show configs/franka_hilserl.yaml
python -m mrui run configs/franka_hilserl.yaml robot_service \
  --instruction "Manipulate the task object with Franka and the DH gripper"
```

- On the first start, keep the robot stationary without contact and press **Z**
  to zero force. The saved task zero is reused; `--recalibrate-force` replaces it.
- Start the service before `collect-reward`, `collect-demos`, `actor`, or
  `evaluate`. Only one online job can use it at a time.
- Closing an online job also closes the service. Wait for exit, then rerun the
  service command before the next online job.
- If selecting another task/output directory, pass the matching `--task-name`
  and `--output-dir` to the service too.

### Keyboard controls

| Key | Action |
| --- | --- |
| Space after each reset | Start the episode; release before using Space again |
| Enter during actor execution | Toggle policy/manual control; releasing motion keys stays in manual mode |
| Space during demos/actor (`reward: manual`) | Mark success and end the episode |
| F during demos/actor | Mark failure and end the episode; overrides success |
| W/S, D/A, Up/Down | Translate X, Y, Z |
| U/O, I/K, J/L | Rotate |
| G | Operate the gripper |
| Ctrl-C | Stop and save completed data/replay/checkpoints |

Each actor episode starts in policy mode. Demo/reward collection is fully manual.
After a completed episode, reset runs automatically and waits for a fresh Space.
Reset/waiting key presses do not carry over; held Space/F must be released.

## 4. Collect reward labels and train the classifier (optional)

The supplied task uses `reward: manual`: skip this section. For
`reward: classifier`, start the service and collect both positive and negative
samples before collecting demos:

```bash
"$ADAPTER_PYTHON" -m examples.mrui collect-reward \
  --task-config "$TASK_CONFIG" --endpoint "$ENDPOINT" --output-dir "$OUTPUT_DIR" \
  --successes-needed 20 --max-steps 10000
"$ADAPTER_PYTHON" -m examples.mrui train-reward \
  --task-config "$TASK_CONFIG" --output-dir "$OUTPUT_DIR" \
  --num-epochs 150 --batch-size 256
```

During reward collection, hold Space for positive labels and release for negative
labels; absent labels are skipped. This stage needs no existing classifier.
Samples go to `reward_data/`, weights to `classifier/`. Repeat collection to add
samples; use `--resume` to continue an existing classifier.

## 5. Collect demonstrations

Start/restart the MRUI service from step 3, then run in an adapter terminal:

```bash
"$ADAPTER_PYTHON" -m examples.mrui collect-demos \
  --task-config "$TASK_CONFIG" --endpoint "$ENDPOINT" --output-dir "$OUTPUT_DIR"
```

With manual reward, Space marks success and F marks failure. With classifier
reward, trained classifier weights must already exist.

Every completed success, failure, or timeout is saved to `demos/episode_*.pkl`;
training reads only successful demos. Incomplete episodes are discarded. Repeat
the command to append without `--resume`; existing files are preserved. Only one
collector may write the directory. Progress prints after each saved episode.

Use `--demo-output-path "$OUTPUT_DIR/demos_more"` for a separate collection.
Learner accepts repeated `--demo-path` flags for directories or legacy pickle
files; legacy files require matching `.contract.json` sidecars.

## 6. Train with Learner and Actor

Start Learner in one adapter terminal:

```bash
"$ADAPTER_PYTHON" -m examples.mrui learner \
  --task-config "$TASK_CONFIG" --output-dir "$OUTPUT_DIR" \
  --demo-path "$OUTPUT_DIR/demos"
```

Start/restart the MRUI service from step 3. In a second adapter terminal, set the
step 2 variables and start Actor:

```bash
"$ADAPTER_PYTHON" -m examples.mrui actor \
  --task-config "$TASK_CONFIG" --endpoint "$ENDPOINT" --output-dir "$OUTPUT_DIR" \
  --startup-timeout 120
```

Actor waits for the initial model, executes the policy, and uploads replay;
manual interventions also enter demo replay. Learner trains from equal parts
online and demo replay. Both processes must use the same trainer protocol and
contract. Default Agentlace ports are `5588`/`5589`; change `--ip`,
`--port-number`, and `--broadcast-port` consistently.

- Resume: restart the service and add `--resume` to both Learner and Actor.
- Stop: Ctrl-C saves pending replay and the learner checkpoint. Stop Learner
  separately after Actor exits.
- Limits: `--max-steps N` bounds interactions/learner iterations;
  `--episodes N` bounds completed collection/actor episodes (including failures);
  `--successes-needed N` sets a collection success target. Zero means unlimited;
  the first reached limit stops the job. Learner does not accept `--episodes`.
- Actor resume keeps cumulative step indices; its episode budget starts anew.
- The supplied task allows 1,000 steps per episode (about 100 seconds at 10 Hz).
- `--startup-timeout` and `--replay-wait-timeout` bound startup/replay waits.

Defaults: batch size 256, critic-to-actor ratio 2, replay capacity 50,000,
training starts after 100 samples, model updates every 50 steps, checkpoints
every 5,000 learner steps, replay dumps every 1,000 actor steps. Debug mode
is on; `--no-debug` enables W&B. See
`examples/experiments/mrui_franka_dh_keyboard/config.py` for all defaults.
Episode summaries go to stderr; final result JSON goes to stdout.

## 7. Evaluate

Stop Actor and wait for service exit, then restart the service from step 3:

```bash
"$ADAPTER_PYTHON" -m examples.mrui evaluate \
  --task-config "$TASK_CONFIG" --endpoint "$ENDPOINT" --output-dir "$OUTPUT_DIR" \
  --eval-n-trajs 10
```

Evaluation uses the latest policy checkpoint and reports success rate and returns.
Use `--eval-checkpoint-step 4999` to select an existing checkpoint under `run/`.
Classifier reward also requires classifier weights.

## Output files and compatibility

Paths below are relative to `$OUTPUT_DIR`:

| Path | Contents |
| --- | --- |
| `run/` | Policy checkpoints, online `buffer/`, intervention `demo_buffer/` |
| `classifier/` | Reward classifier checkpoints |
| `reward_data/` | Positive/negative samples |
| `calibration/contact_force_baseline.json` | Reusable task force zero |
| `demos/episode_*.pkl` | Completed episodes with outcome and contract identity |
| `*/mrui_contract.json` | Task/model contracts |

Task/model contracts must match for collection, training, and evaluation.
Changing image crops, action scales, reward, camera keys, episode limits, or
encoder requires compatible artifacts in a new output directory. Existing files
with missing/mismatched manifests are rejected; no automatic migration occurs.
A new directory does not copy existing demos or classifiers.

## Small runs and tests

For a short hardware collection, add `--max-steps 2 --successes-needed 1` and use
a fresh output directory. For small training runs, reduce batch size (keep it
even), epochs, and steps. Learner still needs demos and online samples from Actor.

These tests use no hardware. The model test builds the real hybrid network;
set `MRUI_TASK_CONFIG` to override its task YAML if needed.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$ADAPTER_PYTHON" -m pytest tests/test_mrui_adapter.py -q
RUN_HIL_SERL_INTEGRATION=1 JAX_PLATFORMS=cpu \
  "$ADAPTER_PYTHON" -m pytest tests/test_mrui_model.py -s
```

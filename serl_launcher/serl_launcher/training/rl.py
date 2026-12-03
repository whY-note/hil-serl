"""Portable SAC/RLPD actor, learner, and evaluation jobs.

Heavy learning dependencies are imported inside jobs so collection and option
inspection do not initialize accelerators or load experiment/robot modules.
"""
import copy
import json
import pickle
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .common import (
    cancelled,
    dump_transitions,
    load_transitions,
    make_transition,
    normalize_options,
    require_pretrained_weights,
    run_cleanup,
    step_range,
    within_budget,
)


def create_agent(observation_space, action_space, *, options):
    """Create the existing SAC variant from stacked spaces, without robot I/O."""
    opts = normalize_options(options)
    from serl_launcher.utils.launcher import (
        make_sac_pixel_agent, make_sac_pixel_agent_hybrid_single_arm,
        make_sac_pixel_agent_hybrid_dual_arm,
    )
    makers = {
        'single-arm-fixed-gripper': make_sac_pixel_agent,
        'dual-arm-fixed-gripper': make_sac_pixel_agent,
        'single-arm-learned-gripper': make_sac_pixel_agent_hybrid_single_arm,
        'dual-arm-learned-gripper': make_sac_pixel_agent_hybrid_dual_arm,
    }
    if opts['setup_mode'] not in makers:
        raise ValueError(f'Unknown setup mode: {opts["setup_mode"]}')
    if not opts['image_keys']:
        raise ValueError('SAC pixel agents require image_keys')
    for key in opts['image_keys']:
        space = observation_space.spaces[key]
        if len(space.shape) != 4 or space.shape[0] < 1:
            raise ValueError(f'{key} must be a stacked (T,H,W,C) image space')
    if 'pretrained' in opts['encoder_type']:
        require_pretrained_weights()
    # Seed spaces as well as JAX so initialization does not depend on ambient RNG.
    observation_space.seed(opts['seed'])
    action_space.seed(opts['seed'])
    agent = makers[opts['setup_mode']](
        seed=opts['seed'], sample_obs=observation_space.sample(),
        sample_action=action_space.sample(), image_keys=opts['image_keys'],
        encoder_type=opts['encoder_type'], discount=opts['discount'])
    return agent


def _trainer_config(opts):
    from serl_launcher.utils.launcher import make_trainer_config
    config = make_trainer_config(port_number=opts['port_number'],
                                 broadcast_port=opts['broadcast_port'])
    config.request_types.extend(('validate-env', 'get-policy'))
    return config


def _contract_response(local, remote):
    if local is None or remote is None:
        return dict(accepted=False, error='Both actor and learner require env_contract for validation')
    try:
        left = json.dumps(local, sort_keys=True, allow_nan=False)
        right = json.dumps(remote, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        return dict(accepted=False, error=f'Environment contract is not JSON: {error}')
    if left != right:
        return dict(accepted=False, error='Actor and learner environment contracts differ')
    return dict(accepted=True)


def _close_zmq(endpoint):
    if endpoint is None:
        return
    socket = getattr(endpoint, 'socket', None)
    if socket is not None and not socket.closed:
        socket.close(linger=0)
    context = getattr(endpoint, 'context', None)
    if context is not None and not context.closed:
        context.destroy(linger=0)


def _close_client(client):
    """Agentlace TrainerClient.stop omits its REQ socket/context cleanup."""
    run_cleanup(client.stop,
                lambda: _close_zmq(getattr(client, 'req_rep_client', None)),
                lambda: _close_zmq(getattr(client, 'broadcast_client', None)))


def _close_server(server):
    """Stop the receiver before closing its sockets, then release PUB.

    Agentlace's stop() closes REP while its worker may still be in recv(),
    which can abort in native ZMQ code. Its receive timeout bounds the join.
    """
    def stop_requests():
        endpoint = getattr(server, 'req_rep_server', None)
        if endpoint is not None:
            endpoint.is_kill = True
        thread = getattr(server, 'thread', None)
        if thread is not None:
            thread.join(timeout=2.)
            if thread.is_alive():
                # A slow request callback must not cause unsafe socket closure.
                raise TimeoutError('Agentlace request worker did not stop within 2s')
        if endpoint is not None:
            server.stop()

    run_cleanup(stop_requests,
                lambda: _close_zmq(getattr(server, 'broadcast_server', None)))


def _connect_client(opts, data_stores, stop_event):
    from ._agentlace import BoundedTrainerClient
    deadline = time.monotonic() + opts['startup_timeout']
    last_error = None
    while not cancelled(stop_event) and time.monotonic() < deadline:
        # Retain the partially initialized instance to close sockets after a
        # failed constructor. Agentlace wait_for_server=True waits indefinitely.
        client = BoundedTrainerClient.__new__(BoundedTrainerClient)
        try:
            BoundedTrainerClient.__init__(
                client, opts['ip'], _trainer_config(opts), data_stores=data_stores,
                deadline=deadline,
                timeout_ms=min(opts['request_timeout_ms'],
                               max(1, int((deadline - time.monotonic()) * 1000))))
            return client
        except Exception as error:
            last_error = error
            _close_client(client)
            if 'Incompatible config' in str(error):
                raise
            stop_event.wait(min(.1, max(0., deadline - time.monotonic())))
    if cancelled(stop_event):
        return None
    raise TimeoutError(f'Learner at {opts["ip"]}:{opts["port_number"]} '
                       f'did not connect within {opts["startup_timeout"]}s') from last_error


def _restore(agent, opts, *, evaluation=False):
    """Restore only an explicitly requested resume/evaluation checkpoint."""
    from flax.training import checkpoints
    path = opts['checkpoint_path']
    if not path:
        if evaluation and opts['eval_checkpoint_step']:
            raise ValueError('eval_checkpoint_step requires checkpoint_path')
        return agent, 0
    path = str(Path(path).expanduser().absolute())
    latest = checkpoints.latest_checkpoint(path)
    if evaluation and opts['eval_checkpoint_step']:
        step = opts['eval_checkpoint_step']
        if not (Path(path) / f'checkpoint_{step}').exists():
            raise FileNotFoundError(f'Checkpoint {step} not found in {path}')
        state = checkpoints.restore_checkpoint(path, agent.state, step=step)
        return agent.replace(state=state), step + 1
    if latest and (opts['resume'] or evaluation):
        state = checkpoints.restore_checkpoint(path, agent.state)
        return agent.replace(state=state), int(Path(latest).name.removeprefix('checkpoint_')) + 1
    if latest:
        raise FileExistsError(f'Checkpoint exists in {path}; set resume=True or choose a new directory')
    return agent, 0


def _buffer_files(path, directory):
    if not path:
        return []
    return sorted((Path(path).expanduser() / directory).glob('transitions_*.pkl'),
                  key=lambda p: int(p.stem.removeprefix('transitions_')))


def _flush_actor(opts, transitions, interventions, step):
    if not opts['checkpoint_path']:
        return 0
    saved_steps = 0
    for name, data in (('buffer', transitions), ('demo_buffer', interventions)):
        if data:
            dump_transitions(Path(opts['checkpoint_path']) / name / f'transitions_{step}.pkl', data)
            if name == 'buffer':
                saved_steps += len(data)
            data.clear()
    return saved_steps


def _saved_actor_progress(files):
    """Recover totals from primary replay, excluding duplicated interventions."""
    successes = failures = saved_steps = 0
    for path in files:
        with path.open('rb') as stream:
            rows = pickle.load(stream)
        saved_steps += len(rows)
        for row in rows:
            if row['dones']:
                # A truncated episode retains its bootstrap mask and is a
                # failure even if its last transition has a positive reward.
                info = row.get('infos', {})
                success = (row['masks'] == 0. and not info.get('episode_failed', False)
                           and bool(info.get('succeed', row['rewards'] > 0.)))
                successes += int(success)
                failures += int(not success)
        del rows
    return successes, failures, saved_steps


def run_actor(env, *, options, stop_event):
    """Run a networked actor; persist every executed action and final buffer.

    All online experience is queued to actor_env. Human interventions additionally
    enter actor_env_intvn for the learner's 50/50 demonstration mixture.
    The function owns and closes env, even when startup fails.
    """
    class ActorCancelled(Exception):
        pass

    communications = None
    transitions, interventions = [], []
    count = episodes = 0
    step = -1
    opts = None
    try:
        opts = normalize_options(options)
        if cancelled(stop_event):
            return dict(steps=0, episodes=0, cancelled=True)
        if not opts['resume'] and any(_buffer_files(opts['checkpoint_path'], directory)
                                      for directory in ('buffer', 'demo_buffer')):
            raise FileExistsError('Actor replay files already exist; set resume=True or choose a new checkpoint_path')
        start = 0
        files = []
        if opts['resume']:
            files = _buffer_files(opts['checkpoint_path'], 'buffer')
            if files:
                start = int(files[-1].stem.removeprefix('transitions_')) + 1
        if not within_budget(start, opts['max_steps']):
            return dict(steps=0, episodes=0, cancelled=cancelled(stop_event))
        successes, failures, saved_steps = _saved_actor_progress(files)
        import jax
        from agentlace.data.data_store import QueuedDataStore
        agent = create_agent(env.observation_space, env.action_space, options=opts)
        agent, _ = _restore(agent, opts)
        from .actor_communications import ActorCommunications, UploadStore
        data_store = UploadStore(QueuedDataStore(50000), capacity=50000)
        intvn_store = UploadStore(QueuedDataStore(50000), capacity=50000)
        agent_lock = threading.Lock()
        policy_ready = threading.Event()

        def update_params(params):
            nonlocal agent
            with agent_lock:
                agent = agent.replace(state=agent.state.replace(params=params))
            policy_ready.set()

        communications = ActorCommunications(
            lambda: _connect_client(opts, {'actor_env': data_store, 'actor_env_intvn': intvn_store}, stop_event),
            _close_client, update_params, contract=opts.get('env_contract'))
        if not communications.start():
            return dict(steps=0, episodes=0, cancelled=True)
        # Only an explicitly configured random exploration phase may run before
        # the first learner policy. Contract validation still precedes all steps.
        def wait_for_policy():
            deadline = time.monotonic() + opts['startup_timeout']
            while not policy_ready.is_set() and not cancelled(stop_event):
                communications.check()
                if time.monotonic() >= deadline:
                    raise TimeoutError('Timed out waiting for the learner initial policy')
                stop_event.wait(min(.1, max(0., deadline - time.monotonic())))

        if start >= opts['random_steps']:
            wait_for_policy()
            if cancelled(stop_event):
                return dict(steps=0, episodes=0, cancelled=True)
        rng = jax.random.PRNGKey(opts['seed'])
        obs, _ = env.reset()
        running_return = 0.
        episode_length = 0
        intervention_count = intervention_steps = 0
        already_intervened = False
        episode_start = time.monotonic()
        for candidate in step_range(start, opts['max_steps']):
            communications.check()
            if cancelled(stop_event) or not within_budget(episodes, opts['episodes']):
                break
            before = copy.deepcopy(obs)
            def select_action(observation):
                nonlocal rng
                if candidate < opts['random_steps']:
                    return env.action_space.sample()
                wait_for_policy()
                if cancelled(stop_event):
                    raise ActorCancelled
                rng, key = jax.random.split(rng)
                with agent_lock:
                    sampling_agent = agent
                return np.asarray(jax.device_get(sampling_agent.sample_actions(
                    observations=jax.device_put(observation), seed=key, argmax=False)))

            # MRUI receives a callable through the complete Gym wrapper chain, so
            # episode statistics still observe every accepted step. Ordinary Gym
            # environments retain their array action API without a configuration switch.
            try:
                if callable(getattr(getattr(env, 'unwrapped', env), 'step_with_policy', None)):
                    action = select_action
                else:
                    action = select_action(obs)
                obs, reward, terminated, truncated, info = env.step(action)
            except ActorCancelled:
                break
            before = info.pop('action_observation', before)
            if callable(action):
                action = info['policy_action']
            step = candidate
            transition = make_transition(before, action, obs, reward, terminated, truncated, info)
            if 'learned-gripper' in opts['setup_mode']:
                transition.setdefault('grasp_penalty', 0.)
            replay_transition = transition
            if terminated or truncated:
                success = (not truncated and not info.get('episode_failed', False)
                           and bool(info.get('succeed', reward)))
                # Keep the exact outcome in local replay only. Uploaded rows
                # retain the learner's existing transition schema.
                replay_transition = {**transition, 'infos': {'succeed': success}}
            transitions.append(replay_transition)
            intervened = 'intervene_action' in info
            if intervened:
                intervention_steps += 1
                intervention_count += int(not already_intervened)
                interventions.append(copy.deepcopy(transition))
            data_store.insert(transition)
            if intervened:
                intvn_store.insert(transition)
            already_intervened = intervened
            count += 1
            episode_length += 1
            running_return += float(reward)
            if opts['buffer_period'] and (step + 1) % opts['buffer_period'] == 0:
                saved_steps += _flush_actor(opts, transitions, interventions, step)
            if terminated or truncated:
                episodes += 1
                successes += int(success)
                failures += int(not success)
                outcome = 'SUCCESS' if success else 'FAILURE'
                print(f'[Actor] Episode {successes + failures} completed | Result: {outcome} | '
                      f'Successes: {successes} | Failures: {failures} | Steps: {step + 1}',
                      file=sys.stderr, flush=True)
                stats_info = {k: v for k, v in info.items()
                              if k not in ('left', 'right', 'intervene_action', 'executed_action', 'label_observation')}
                episode = dict(stats_info.get('episode', {}))
                episode.update(intervention_count=intervention_count,
                               intervention_steps=intervention_steps,
                               **{'return': running_return, 'length': episode_length,
                                  'time': time.monotonic() - episode_start})
                stats_info['episode'] = episode
                communications.send_stats({'environment': stats_info})
                communications.request_update()
                running_return = 0.
                episode_length = 0
                intervention_count = intervention_steps = 0
                already_intervened = False
                episode_start = time.monotonic()
                if (not cancelled(stop_event)
                        and within_budget(step + 1, opts['max_steps'])
                        and within_budget(episodes, opts['episodes'])):
                    obs, _ = env.reset()
            elif (step + 1) % opts['steps_per_update'] == 0:
                communications.request_update()
            if opts['log_period'] and (step + 1) % opts['log_period'] == 0:
                communications.send_stats({'actor': {'steps': count, 'episodes': episodes}})
        return dict(steps=count, episodes=episodes, cancelled=cancelled(stop_event))
    finally:
        run_cleanup(env.close,
                    lambda: _flush_actor(opts, transitions, interventions, step) if opts is not None else None,
                    lambda: communications.close() if communications is not None else None)


def _require_evaluation_checkpoint(opts):
    if not opts['checkpoint_path']:
        raise ValueError('Evaluation requires checkpoint_path containing a saved checkpoint')
    from flax.training import checkpoints
    path = str(Path(opts['checkpoint_path']).expanduser().absolute())
    step = opts['eval_checkpoint_step']
    if step:
        if not (Path(path) / f'checkpoint_{step}').exists():
            raise FileNotFoundError(f'Checkpoint {step} not found in {path}')
    elif not checkpoints.latest_checkpoint(path):
        raise FileNotFoundError(f'No evaluation checkpoint found in {path}')


def evaluate(env, *, options, stop_event):
    """Evaluate stochastic policy trajectories, respecting Gymnasium truncation."""
    successes = episodes = steps = 0
    durations = []
    returns = []
    try:
        opts = normalize_options(options)
        if cancelled(stop_event):
            return dict(episodes=0, steps=0, success_rate=0., cancelled=True)
        _require_evaluation_checkpoint(opts)
        import jax
        agent = create_agent(env.observation_space, env.action_space, options=opts)
        agent, _ = _restore(agent, opts, evaluation=True)
        rng = jax.random.PRNGKey(opts['seed'])
        episode_limit = opts['episodes'] or opts['eval_n_trajs']
        while (episodes < episode_limit and within_budget(steps, opts['max_steps'])
               and not cancelled(stop_event)):
            obs, _ = env.reset()
            start = time.monotonic()
            total = 0.
            while within_budget(steps, opts['max_steps']) and not cancelled(stop_event):
                rng, key = jax.random.split(rng)
                action = np.asarray(jax.device_get(agent.sample_actions(
                    observations=jax.device_put(obs), seed=key, argmax=False)))
                obs, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
                if terminated or truncated:
                    episodes += 1
                    success = bool(info.get('succeed', reward))
                    successes += int(success)
                    returns.append(total)
                    if success:
                        durations.append(time.monotonic() - start)
                    break
        return dict(episodes=episodes, steps=steps, successes=successes,
                    success_rate=successes / episodes if episodes else 0., returns=returns,
                    average_success_time=float(np.mean(durations)) if durations else None,
                    cancelled=cancelled(stop_event))
    finally:
        run_cleanup(env.close)


def _insert_dataset(buffer, paths, include_grasp_penalty, *, stop_event):
    for transition in load_transitions(paths):
        if cancelled(stop_event):
            return False
        if include_grasp_penalty:
            transition.setdefault('grasp_penalty', 0.)
        buffer.insert(transition)
    return not cancelled(stop_event)


def _sampleable(buffer):
    # MemoryEfficientReplayBuffer.sample otherwise loops indefinitely if all
    # stored indices are frame padding/episode boundaries.
    valid = getattr(buffer, '_is_correct_index', None)
    return len(buffer) > 0 and (valid is None or bool(np.any(valid)))


def _wait_for_replay(replay, demo, opts, stop_event, server, agent):
    deadline = time.monotonic() + opts['replay_wait_timeout']
    next_publish = 0.
    while not cancelled(stop_event):
        if len(replay) >= opts['training_starts'] and _sampleable(replay) and _sampleable(demo):
            return True
        if time.monotonic() >= deadline:
            raise TimeoutError('Timed out waiting for online and demonstration replay data')
        if time.monotonic() >= next_publish:
            server.publish_network(agent.state.params)
            next_publish = time.monotonic() + 1.
        stop_event.wait(.1)
    return False


def run_learner(observation_space, action_space, *, options, stop_event):
    """Train existing SAC with 50/50 demo/online replay, without an environment."""
    if cancelled(stop_event):
        return dict(updates=0, cancelled=True)
    opts = normalize_options(options)
    if opts['batch_size'] % 2:
        raise ValueError('batch_size must be even for 50/50 demonstration replay')
    import jax
    import jax.numpy as jnp
    from flax.training import checkpoints
    from agentlace.trainer import TrainerServer
    from serl_launcher.agents.continuous.sac import SACAgent
    from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
    from serl_launcher.utils.train_utils import concat_batches
    from serl_launcher.utils.launcher import make_wandb_logger
    agent = create_agent(observation_space, action_space, options=opts)
    sharding = jax.sharding.PositionalSharding(jax.local_devices()).replicate()
    if opts['batch_size'] % len(jax.local_devices()):
        raise ValueError('batch_size must be divisible by device count')
    agent = jax.device_put(jax.tree_util.tree_map(jnp.array, agent), sharding)
    agent, start = _restore(agent, opts)
    include_grasp_penalty = 'learned-gripper' in opts['setup_mode']
    stack = max(observation_space.spaces[k].shape[0] for k in opts['image_keys'])
    if opts['replay_buffer_capacity'] <= stack + 1:
        raise ValueError('replay_buffer_capacity must exceed image stack size + 1')
    buffer_kwargs = dict(capacity=opts['replay_buffer_capacity'],
                         image_keys=opts['image_keys'], include_grasp_penalty=include_grasp_penalty)
    replay = MemoryEfficientReplayBufferDataStore(observation_space, action_space, **buffer_kwargs)
    demo = MemoryEfficientReplayBufferDataStore(observation_space, action_space, **buffer_kwargs)
    if not _insert_dataset(demo, opts['demo_paths'], include_grasp_penalty, stop_event=stop_event):
        return dict(updates=0, cancelled=True)
    if opts['resume']:
        for buffer, directory in ((replay, 'buffer'), (demo, 'demo_buffer')):
            if not _insert_dataset(buffer, _buffer_files(opts['checkpoint_path'], directory),
                                   include_grasp_penalty, stop_event=stop_event):
                return dict(updates=0, cancelled=True)
    if not _sampleable(demo):
        raise ValueError('At least one sampleable demonstration is required in demo_paths or resumed demo_buffer')
    logger = None
    server = None
    updates = 0
    step = start - 1
    last_saved = None
    try:
        if not opts['debug']:
            logger = make_wandb_logger(project='hil-serl', description=options.get('exp_name', 'callable'), debug=False)

        def stats_callback(kind, payload):
            if kind == 'get-policy':
                return {'params': agent.state.params}
            if kind == 'validate-env':
                return _contract_response(opts.get('env_contract'), payload)
            if kind != 'send-stats':
                raise ValueError(f'Invalid request type: {kind}')
            if logger is not None:
                logger.log(payload, step=max(0, step))
            return {}

        # Keep the partially initialized instance for cleanup if one port binds
        # successfully and the next constructor step fails.
        server = TrainerServer.__new__(TrainerServer)
        TrainerServer.__init__(server, _trainer_config(opts), request_callback=stats_callback)
        server.register_data_store('actor_env', replay)
        server.register_data_store('actor_env_intvn', demo)
        server.start(threaded=True)
        server.publish_network(agent.state.params)
        if not _wait_for_replay(replay, demo, opts, stop_event, server, agent):
            return dict(updates=0, cancelled=True)
        iterator_opts = dict(sample_args=dict(batch_size=opts['batch_size'] // 2,
                                             pack_obs_and_next_obs=True), device=sharding)
        replay_iterator = replay.get_iterator(**iterator_opts)
        demo_iterator = demo.get_iterator(**iterator_opts)
        critic_networks = {'critic'}
        if not isinstance(agent, SACAgent):
            critic_networks.add('grasp_critic')
        all_networks = frozenset(critic_networks | {'actor', 'temperature'})
        for candidate in step_range(start, opts['max_steps']):
            if cancelled(stop_event):
                break
            for critic_step in range(opts['cta_ratio']):
                if cancelled(stop_event):
                    break
                batch = concat_batches(next(replay_iterator), next(demo_iterator), axis=0)
                agent, update_info = agent.update(
                    batch, networks_to_update=(all_networks if critic_step == opts['cta_ratio'] - 1
                                               else frozenset(critic_networks)))
                updates += 1
                step = candidate
            if updates and (step + 1) % opts['steps_per_update'] == 0:
                agent = jax.block_until_ready(agent)
                server.publish_network(agent.state.params)
            if logger is not None and opts['log_period'] and (step + 1) % opts['log_period'] == 0:
                logger.log(update_info, step=step)
            if (opts['checkpoint_path'] and opts['checkpoint_period'] and updates
                    and (step + 1) % opts['checkpoint_period'] == 0):
                checkpoints.save_checkpoint(str(Path(opts['checkpoint_path']).expanduser().absolute()),
                                            agent.state, step=step, keep=100)
                last_saved = step
        return dict(updates=updates, steps=max(0, step - start + 1),
                    online_size=len(replay), demo_size=len(demo), cancelled=cancelled(stop_event))
    finally:
        def save_final_checkpoint():
            if updates and opts['checkpoint_path'] and last_saved != step:
                checkpoints.save_checkpoint(str(Path(opts['checkpoint_path']).expanduser().absolute()),
                                            agent.state, step=step, keep=100)
        run_cleanup(save_final_checkpoint,
                    lambda: _close_server(server) if server is not None else None,
                    lambda: logger.run.finish() if logger is not None else None)

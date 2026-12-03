"""Offline reward classifier training from supplied spaces and datasets."""
from pathlib import Path

from .common import cancelled, load_transitions, normalize_options, require_pretrained_weights


def _reward_samples(path):
    directory = Path(path).expanduser()
    paths = [directory] if directory.is_file() else sorted(directory.glob('*.pkl'))
    if not paths:
        raise FileNotFoundError(f'No reward transition pickle files in {directory}')
    for file in paths:
        for transition in load_transitions([file]):
            label = transition.get('labels', transition.get('infos', {}).get('label'))
            if label is None:
                if 'success' in file.name:
                    label = 1
                elif 'failure' in file.name:
                    label = 0
            if label not in (0, 1):
                raise ValueError(f'{file}: reward transitions need a binary labels field')
            transition['labels'] = int(label)
            yield transition


def train_reward(observation_space, action_space, *, options, stop_event):
    """Train the original frozen ResNet binary classifier with balanced replay.

    Requires the existing ~/.serl/resnet10_params.pkl pretrained cache. No
    environment is constructed and no unbounded network download is attempted.
    """
    if cancelled(stop_event):
        return dict(epochs=0, cancelled=True)
    opts = normalize_options(options)
    if opts['batch_size'] % 2:
        raise ValueError('batch_size must be even for balanced reward classification')
    if not opts['classifier_keys']:
        raise ValueError('classifier_keys must not be empty')
    if not opts['reward_data_path']:
        raise ValueError('reward_data_path is required')
    require_pretrained_weights()
    
    import jax
    import jax.numpy as jnp
    import flax.linen as nn
    from flax.training import checkpoints
    import optax
    from serl_launcher.data.replay_buffer import ReplayBuffer
    from serl_launcher.networks.reward_classifier import create_classifier
    from serl_launcher.utils.train_utils import concat_batches
    from serl_launcher.vision.data_augmentations import batched_random_crop
    
    buffers = [ReplayBuffer(observation_space, action_space,
                            capacity=opts['replay_buffer_capacity'], include_label=True)
               for _ in range(2)]
    for transition in _reward_samples(opts['reward_data_path']):
        if cancelled(stop_event):
            return dict(epochs=0, cancelled=True)
        buffers[transition['labels']].insert(transition)
    if not all(len(buffer) for buffer in buffers):
        raise ValueError('Reward classifier needs both positive and negative samples')
    device = jax.sharding.PositionalSharding(jax.local_devices()).replicate()
    iterators = [buffer.get_iterator(sample_args={'batch_size': opts['batch_size'] // 2},
                                    device=device) for buffer in buffers]
    sample = concat_batches(next(iterators[1]), next(iterators[0]), axis=0)
    rng = jax.random.PRNGKey(opts['seed'])
    rng, key = jax.random.split(rng)
    classifier = create_classifier(key, sample['observations'], opts['classifier_keys'])
    path = str(Path(opts['classifier_path'] or 'classifier_ckpt').expanduser().absolute())
    latest = checkpoints.latest_checkpoint(path)
    start = 0
    if latest:
        if not opts['resume']:
            raise FileExistsError(f'Classifier checkpoint exists in {path}; set resume=True')
        classifier = checkpoints.restore_checkpoint(path, classifier)
        start = int(Path(latest).name.removeprefix('checkpoint_'))

    @jax.jit
    def train_step(state, batch, key):
        def loss_fn(params):
            logits = state.apply_fn({'params': params}, batch['observations'],
                                    rngs={'dropout': key}, train=True)
            return optax.sigmoid_binary_cross_entropy(logits, batch['labels']).mean()
        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        logits = state.apply_fn({'params': state.params}, batch['observations'],
                                train=False, rngs={'dropout': key})
        accuracy = jnp.mean((nn.sigmoid(logits) >= .5) == batch['labels'])
        return state.apply_gradients(grads=grads), loss, accuracy

    epochs = 0
    loss = accuracy = None
    try:
        for epoch in range(start, opts['num_epochs']):
            if cancelled(stop_event):
                break
            batch = concat_batches(next(iterators[1]), next(iterators[0]), axis=0)
            obs = batch['observations']
            for pixel_key in opts['classifier_keys']:
                rng, key = jax.random.split(rng)
                obs = obs.copy(add_or_replace={pixel_key: batched_random_crop(
                    obs[pixel_key], key, padding=4, num_batch_dims=2)})
            batch = batch.copy(add_or_replace={'observations': obs,
                                              'labels': batch['labels'][..., None]})
            rng, key = jax.random.split(rng)
            classifier, loss, accuracy = train_step(classifier, batch, key)
            epochs += 1
    finally:
        if epochs:
            checkpoints.save_checkpoint(path, classifier, step=start + epochs,
                                        overwrite=True)
    return dict(epochs=epochs, checkpoint_path=path,
                loss=float(loss) if loss is not None else None,
                accuracy=float(accuracy) if accuracy is not None else None,
                cancelled=cancelled(stop_event))

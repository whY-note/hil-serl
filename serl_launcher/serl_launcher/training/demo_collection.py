"""Durable, resumable episode datasets; independent of robot and learning SDKs."""
import fcntl
import hashlib
import json
import os
import pickle
import re
import tempfile
from pathlib import Path

FORMAT = 'hil-serl-demo-episode-v1'
MANIFEST = 'mrui_contract.json'
OUTCOMES = ('success', 'failure', 'timeout')
EPISODE_NAME = re.compile(r'episode_([0-9]+)\.pkl')


def _canonical(contract):
    if contract is None:
        raise ValueError('Demo collection requires an env_contract mapping')
    if not isinstance(contract, dict):
        raise TypeError('Demo collection requires an env_contract mapping')
    return json.dumps(contract, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _mkdir_durable(path):
    missing = []
    parent = path
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    path.mkdir(parents=True, exist_ok=True)
    for created in reversed(missing):
        _sync_directory(created.parent)


def _publish(path, data):
    """Publish a complete, durable file exclusively, never replacing old data."""
    fd, temporary = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        os.unlink(temporary)
        _sync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def validate_collection(path, contract=None, *, create=False):
    """Check identity before hardware startup; only empty collections can be claimed."""
    path = Path(path).expanduser().absolute()
    if path.exists() and not path.is_dir():
        raise ValueError(f'{path}: demonstration collection must be a directory')
    expected = _canonical(contract) if contract is not None else None
    manifest = path / MANIFEST
    if not manifest.exists() and create:
        if expected is None:
            raise ValueError('Demo collection requires an env_contract mapping')
        if any(path.glob('*.pkl')):
            raise ValueError(f'missing RL contract manifest: {manifest}')
        _mkdir_durable(path)
        try:
            _publish(manifest, expected + b'\n')
        except FileExistsError:
            pass  # Another process may have published the same contract.
    if not manifest.is_file():
        raise ValueError(f'missing RL contract manifest: {manifest}')
    try:
        recorded = json.loads(manifest.read_text())
        actual = _canonical(recorded)
    except (ValueError, TypeError) as error:
        raise ValueError(f'{manifest}: invalid RL contract manifest') from error
    if expected is not None and actual != expected:
        raise ValueError(f'RL artifact contract mismatch: {manifest}')
    return recorded


def episode_paths(path):
    indexed = []
    for filename in Path(path).glob('episode_*.pkl'):
        match = EPISODE_NAME.fullmatch(filename.name)
        if match is None or int(match[1]) < 1:
            raise ValueError(f'{filename}: invalid episode filename')
        indexed.append((int(match[1]), filename))
    if len({number for number, _ in indexed}) != len(indexed):
        raise ValueError(f'{path}: duplicate episode numbers')
    return sorted(indexed)


class DemoCollection:
    """One writer per directory; its lock lasts until the collector closes."""

    def __init__(self, path, contract):
        self.path = Path(path).expanduser().absolute()
        self.contract = contract
        self._lock = None

    def __enter__(self):
        # Validate the required contract before creating a directory or taking control.
        self.contract_id = hashlib.sha256(_canonical(self.contract)).hexdigest()
        _mkdir_durable(self.path)
        self._lock = (self.path / '.collection.lock').open('a')
        try:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'{self.path}: another collection writer holds the lock') from error
            validate_collection(self.path, self.contract, create=True)
            self.next_id = 1
            self.successes = self.failures = 0
            for packet in _read_episodes(self.path, self.contract_id):
                self.next_id = packet['episode_id'] + 1
                self.successes += int(packet['outcome'] == 'success')
                self.failures += int(packet['outcome'] != 'success')
        except BaseException:
            self.close()
            raise
        return self

    def write(self, transitions, outcome):
        if self._lock is None:
            raise RuntimeError('Demo collection writer is closed')
        if outcome not in OUTCOMES or not transitions or not transitions[-1].get('dones'):
            raise ValueError('Only completed episodes with a known outcome can be saved')
        packet = {'format': FORMAT, 'episode_id': self.next_id, 'contract_id': self.contract_id,
                  'outcome': outcome, 'transitions': transitions}
        path = self.path / f'episode_{self.next_id:06d}.pkl'
        _publish(path, pickle.dumps(packet, protocol=pickle.HIGHEST_PROTOCOL))
        self.next_id += 1
        self.successes += int(outcome == 'success')
        self.failures += int(outcome != 'success')
        return path

    def close(self):
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def __exit__(self, *_):
        self.close()


def _read_episodes(path, contract_id):
    """Yield validated episode packets in filename order."""
    for number, filename in episode_paths(path):
        try:
            with filename.open('rb') as stream:
                packet = pickle.load(stream)
            if not isinstance(packet, dict) or packet.get('format') != FORMAT:
                raise ValueError('unknown episode format')
            if packet.get('contract_id') != contract_id:
                raise ValueError('episode contract identity mismatch')
            if type(packet.get('episode_id')) is not int or packet['episode_id'] != number:
                raise ValueError('episode number differs from filename')
            if packet.get('outcome') not in OUTCOMES:
                raise ValueError('unknown episode outcome')
            transitions = packet.get('transitions')
            if (not isinstance(transitions, list) or not transitions
                    or not all(isinstance(row, dict) for row in transitions)
                    or not transitions[-1].get('dones')):
                raise ValueError('expected a completed list of transitions')
        except Exception as error:
            raise ValueError(f'{filename}: invalid demo episode: {error}') from error
        yield packet


def read_collection(path):
    """Validate every sealed episode and yield only successful demonstrations."""
    contract_id = hashlib.sha256(_canonical(validate_collection(path))).hexdigest()
    for packet in _read_episodes(path, contract_id):
        if packet['outcome'] == 'success':
            yield from packet['transitions']

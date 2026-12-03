"""Atomic sidecar contracts for training artifacts shared across processes."""

import json
import os
import tempfile
from pathlib import Path

from serl_launcher.training.demo_collection import validate_collection


def ensure_contract(path, contract, *, create=False):
    contract = json.loads(json.dumps(contract, sort_keys=True, allow_nan=False))
    path = Path(path)
    if not path.exists() and create:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish a complete file exclusively; concurrent actor/learner cannot overwrite a contract.
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                json.dump(contract, stream, sort_keys=True, indent=2, allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    if not path.exists():
        raise ValueError(
            f"missing RL contract manifest: {path}; use data created for this environment"
        )
    if json.loads(path.read_text()) != contract:
        raise ValueError(f"RL artifact contract mismatch: {path}")


def prepare_artifacts(options, mode):
    contract = options.get("env_contract")
    if contract is None:
        return
    modes = {
        "checkpoint_path": ("learner", "actor", "evaluate"),
        "classifier_path": ("train_reward", "collect_demos", "actor", "evaluate"),
    }
    for key in ("checkpoint_path", "classifier_path"):
        if mode not in modes[key]:
            continue
        directory = options.get(key)
        if not directory:
            continue
        path = Path(directory)
        checkpoints = list(path.glob("checkpoint_*")) if path.exists() else []
        exists = bool(checkpoints) or any(
            (path / name).exists() for name in ("buffer", "demo_buffer")
        )
        if (
            key == "classifier_path"
            and mode not in ("train_reward",)
            and options.get("reward") != "classifier"
        ):
            continue
        if key == "classifier_path" and mode == "collect_reward":
            continue
        if key == "checkpoint_path" and mode == "evaluate" and not checkpoints:
            raise FileNotFoundError(f"trained policy checkpoint missing: {path}")
        if key == "classifier_path" and mode != "train_reward" and not checkpoints:
            raise FileNotFoundError(f"trained classifier checkpoint missing: {path}")
        create = not exists and (key == "checkpoint_path" or mode == "train_reward")
        ensure_contract(path / "mrui_contract.json", contract, create=create)
    if mode == "learner":
        for filename in options.get("demo_paths", ()):
            path = Path(filename).expanduser()
            if path.is_dir():
                validate_collection(path, contract)
                continue
            if not path.is_file():
                raise ValueError(f"demonstration file does not exist: {filename}")
            ensure_contract(str(path) + ".contract.json", contract)
    if mode in ("collect_reward", "train_reward"):
        directory = Path(options["reward_data_path"])
        ensure_contract(
            directory / "mrui_contract.json",
            contract,
            create=mode == "collect_reward" and not any(directory.glob("*.pkl")),
        )
    if mode == "collect_demos":
        filename = Path(options["demo_output_path"]).expanduser()
        if options.get("demo_output_format", "legacy") == "episodes":
            validate_collection(filename, contract, create=True)
            return
        if filename.exists():
            raise FileExistsError(
                f"demonstration output already exists; choose a new path: {filename}"
            )
        ensure_contract(str(filename) + ".contract.json", contract, create=not filename.exists())

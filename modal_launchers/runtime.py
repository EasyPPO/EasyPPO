"""Container operations. Heavy dependencies are imported only by remote entrypoints."""

import json
import os
import subprocess
from pathlib import Path

from miles.utils.file_utils import atomic_write_text
from miles.utils.volume_io import volume_access
from modal_launchers.config import check_manifest


def commit_volume():
    # The hook runs in the training driver, inside the mounted Modal container.
    import modal

    volume = modal.Volume.from_name(os.environ["EASYPPO_MODAL_VOLUME"])
    nodes = int(os.environ.get("EASYPPO_MODAL_NODES", "1"))
    if nodes > 1:
        from modal_launchers.multinode import commit_cluster_volume

        commit_cluster_volume(volume, nodes=nodes, head_ip=os.environ["MASTER_ADDR"])
    else:
        with volume_access(exclusive=True):
            volume.commit()


def prepare_run(config, judge_url):
    check_manifest(
        config,
        wandb_project=config.wandb_project,
        wandb_entity=os.environ.get("WANDB_ENTITY"),
    )
    subprocess.run(
        [
            "python3",
            f"{config.source}/scripts/make_miles_frontiersmith_data.py",
            "--source-dir",
            f"{config.source}/Frontier-CS",
            "--tasks-dir",
            f"{config.data}/harbor",
            "--out",
            config.data,
            "--judge-url",
            judge_url,
        ],
        check=True,
    )
    commit_volume()


def check_models(config):
    # Conversion layout is owned by Miles. Import its version only in the remote
    # preflight, where the training dependencies are installed.
    from miles.utils.external_utils.command_utils.base_backend import CONVERSION_VERSION, CONVERSION_VERSION_FILE

    model = Path(config.models) / config.generation.model_name
    converted = Path(config.models) / f"{config.generation.model_name}_torch_dist"
    for path in (
        model / "config.json",
        model / "tokenizer_config.json",
        converted / "latest_checkpointed_iteration.txt",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run --action prepare first")
    step = (converted / "latest_checkpointed_iteration.txt").read_text().strip()
    if step != "release" or not (converted / "release").is_dir():
        raise ValueError("Base conversion must be a completed Megatron release checkpoint")
    stamp = converted / CONVERSION_VERSION_FILE
    if not stamp.is_file() or stamp.read_text().strip() != CONVERSION_VERSION:
        raise ValueError(
            f"Base checkpoint uses an incompatible conversion layout; run --action prepare for layout {CONVERSION_VERSION}"
        )
    index = model / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if any(not (model / shard).is_file() for shard in shards):
        raise FileNotFoundError("Model weights are incomplete")


def train(config, judge_url, judge_token, *, run_command=subprocess.run):
    os.chdir(config.source)
    os.environ.update(FRONTIERCS_JUDGE_TOKEN=judge_token, WANDB_RUN_ID=config.run_id, WANDB_RESUME="allow")
    # Ray inherits the credentials from its parent. Never serialize API keys in
    # --extra-env-vars, since the framework logs that command.
    command = config.command()
    command += [
        "--frontier-judge-url",
        judge_url,
        "--extra-env-vars",
        json.dumps(
            {
                "WANDB_RUN_ID": config.run_id,
                "WANDB_RESUME": "allow",
                "EASYPPO_MODAL_VOLUME": config.volume,
            }
        ),
    ]
    try:
        run_command(command, check=True)
        atomic_write_text(
            Path(config.output, "training_complete.json"), json.dumps({"rounds": config.num_rollout}) + "\n"
        )
    finally:
        # On failure the cluster may already be terminating; flush this node's
        # pending writes without waiting for unavailable peers.
        import modal

        modal.Volume.from_name(config.volume).commit()

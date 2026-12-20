"""Train Qwen3.5-9B with asynchronous Terminus-2 PPO on a Miles Ray cluster.

Use shared AgentPick/TB2.1 JSONL, converted weights and a run directory.
See Claude.md, Terminal Bench, for cluster setup and both critic commands.
"""

import argparse
import math
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from examples.easyppo import async_ppo


@dataclass
class ScriptArgs(async_ppo.ScriptArgs):
    dataset: str = "tmax"
    model_name: str = "Qwen3.5-9B"
    hf_repo: str = "Qwen/Qwen3.5-9B"
    hf_revision: str = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    megatron_model_type: str = "qwen3.5-9B"
    num_nodes: int = 2
    trainer_num_nodes: int | None = None
    num_gpus_per_node: int = 8
    eval_num_gpus: int | None = None
    tensor_model_parallel_size: int = 2
    rollout_gpus_per_engine: int = 1
    terminal_environment: str = "modal"
    terminal_agent_protocol: str = "terminus-2"
    rollout_batch_size: int = 32
    samples_per_prompt: int = 12
    critic_steps_per_rollout: int = 8
    critic_return_std_floor: float | None = None
    num_rollout: int = 150
    eval_interval: int = 10
    eval_samples_per_prompt: int = 3
    eval_temperature: float | None = None
    eval_top_p: float | None = None
    eval_top_k: int | None = None
    save_interval: int = 5
    max_keep: int = 3
    actor_lr_warmup_iters: int = 0
    use_rollout_logprobs: bool = True
    compact_threshold: int = 24576
    summary_tokens: int = 6144
    max_tokens_per_gpu: int = 180 * 1024
    critic_max_tokens_per_gpu: int = 250 * 1024
    score_centering_candidates: int = 32
    score_centering_recompute_loss: bool = False
    max_total_tokens: int = 100 * 1024
    max_context_tokens: int = 32768
    max_new_tokens: int = 8192
    max_steps: int = 250
    actor_lr: float = 2e-6
    weight_decay: float = 0
    seed: int = 42
    sglang_mem_fraction_static: float = 0.92
    eval_trials_per_gpu: int = 100
    sglang_server_concurrency: int = 512
    async_max_concurrent_samples: int = 600

    def __post_init__(self):
        if self.critic_return_std_floor is None:
            if self.samples_per_prompt < 2:
                raise ValueError("The binary return-STD floor requires at least two samples per prompt")
            # EasyPPO Appendix B.3: binary rewards in {0, 1}, nominal group size.
            self.critic_return_std_floor = 0.5 / math.sqrt(self.samples_per_prompt)
        if self.num_nodes < 1 or self.num_gpus_per_node < 1:
            raise ValueError("Node and per-node GPU counts must be positive")
        total = self.num_nodes * self.num_gpus_per_node
        if self.eval_num_gpus is None:
            self.eval_num_gpus = max(1, total // 8)
        if self.trainer_num_nodes is None and self.trainer_gpus_per_node is None:
            tp = self.tensor_model_parallel_size
            if tp < 1:
                raise ValueError("Tensor parallel size must be positive")
            target = total // 2 if self.critic_context_mode == "full_detach" else 3 * total // 8
            trainer_gpus = max(1, target // tp) * tp
            # Ray places one worker per slot. Express the trainer world as equal-sized groups.
            widths = range(1, min(trainer_gpus, self.num_gpus_per_node) + 1)
            self.trainer_gpus_per_node = max(width for width in widths if trainer_gpus % width == 0)
            self.trainer_num_nodes = trainer_gpus // self.trainer_gpus_per_node
        elif self.trainer_num_nodes is None:
            self.trainer_num_nodes = 1
        super().__post_init__()


def _resolve_sandbox_options(parser, opts):
    if opts.num_nodes < 1:
        parser.error("--num-nodes must be at least 1")
    docker = opts.terminal_environment == "docker"
    if docker and opts.launch_modal:
        parser.error("--launch-modal requires --terminal-environment modal")
    if not docker and (opts.docker_runtime is not None or opts.docker_pids_limit is not None
                       or opts.terminal_memory_mb is not None or opts.terminal_docker_compose):
        parser.error("--docker-runtime, --docker-pids-limit, --terminal-memory-mb and "
                     "--terminal-docker-compose require --terminal-environment docker")
    if opts.docker_runtime is not None and not opts.docker_runtime.strip():
        parser.error("--docker-runtime must be non-empty")
    if docker and opts.docker_pids_limit is None:
        opts.docker_pids_limit = 1024
    if opts.docker_pids_limit is not None and opts.docker_pids_limit < 0:
        parser.error("--docker-pids-limit must be nonnegative")
    for name, default, minimum in (
        ("eval_trials_per_gpu", 16 if docker else ScriptArgs.eval_trials_per_gpu, 1),
        ("async_max_concurrent_samples", 64 * opts.num_nodes if docker else ScriptArgs.async_max_concurrent_samples,
         ScriptArgs.samples_per_prompt),
        ("terminal_train_workers_per_node", 8 if docker else 32, 1),
        ("terminal_eval_workers_per_node", 4, 1),
        ("terminal_worker_max_concurrency", None, 1),
        ("terminal_memory_mb", None, 1),
    ):
        value = getattr(opts, name)
        if value is None:
            setattr(opts, name, default)
        elif value < minimum:
            parser.error(f"--{name.replace('_', '-')} must be at least {minimum}")


def main(default_mode=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--critic-context-mode", required=default_mode is None, default=default_mode, choices=["full_detach", "actor-summary"])
    parser.add_argument("--score-centering", action=argparse.BooleanOptionalAction, default=ScriptArgs.score_centering, help="Use the Miles score-centering actor loss with PPO critic advantages.")
    parser.add_argument("--prepare-model-only", action="store_true", help="Download the pinned base model and convert its Miles checkpoint.")
    parser.add_argument("--tasks-dir", type=Path)
    parser.add_argument("--prompt-data", type=Path, help="Prepared AgentPick training JSONL")
    parser.add_argument("--eval-data", type=Path, help="Prepared TB2.1 evaluation JSONL")
    parser.add_argument("--num-critic-only-steps", type=int, default=ScriptArgs.num_critic_only_steps)
    parser.add_argument("--num-rollout", type=int, default=ScriptArgs.num_rollout)
    parser.add_argument(
        "--max-tokens-per-gpu",
        type=int,
        default=ScriptArgs.max_tokens_per_gpu,
        help="Maximum input tokens per actor microbatch.",
    )
    parser.add_argument("--critic-max-tokens-per-gpu", type=int, default=ScriptArgs.critic_max_tokens_per_gpu,
                        help="Critic microbatch token budget and maximum chronological training history for both critic modes.")
    parser.add_argument("--num-nodes", type=int, default=ScriptArgs.num_nodes)
    parser.add_argument("--num-gpus-per-node", type=int, default=ScriptArgs.num_gpus_per_node)
    parser.add_argument("--trainer-num-nodes", type=int, default=ScriptArgs.trainer_num_nodes)
    parser.add_argument("--trainer-gpus-per-node", type=int)
    parser.add_argument("--tensor-model-parallel-size", type=int, default=ScriptArgs.tensor_model_parallel_size)
    parser.add_argument("--eval-num-gpus", type=int, default=ScriptArgs.eval_num_gpus)
    parser.add_argument("--terminal-environment", choices=("modal", "docker"), default=ScriptArgs.terminal_environment)
    parser.add_argument("--eval-trials-per-gpu", type=int)
    parser.add_argument("--async-max-concurrent-samples", type=int)
    parser.add_argument("--terminal-train-workers-per-node", type=int)
    parser.add_argument("--terminal-eval-workers-per-node", type=int)
    parser.add_argument("--terminal-worker-max-concurrency", type=int)
    parser.add_argument("--terminal-worker-placement", choices=("gpu", "cpu", "all"), default="gpu")
    parser.add_argument("--docker-runtime")
    parser.add_argument("--docker-pids-limit", type=int)
    parser.add_argument("--terminal-memory-mb", type=int)
    parser.add_argument("--terminal-docker-compose", action="append", default=[])
    parser.add_argument("--use-distributed-post", action=argparse.BooleanOptionalAction, default=True,
                        help="Dispatch rollout HTTP POSTs through Ray actors.")
    parser.add_argument("--ray-hostfile", default=ScriptArgs.ray_hostfile)
    parser.add_argument("--run-id", help="Reuse the same ID and output directory to resume.")
    parser.add_argument("--max-keep", type=int, default=ScriptArgs.max_keep, help="Keep this many complete PPO checkpoints; 0 keeps all.")
    parser.add_argument("--save-interval", type=int, default=ScriptArgs.save_interval, help="Rollout batches between complete checkpoints.")
    parser.add_argument("--async-save", action=argparse.BooleanOptionalAction, default=True, help="Use Megatron background checkpoint writers.")
    parser.add_argument("--checkpoint-commit-hook", help="Commit shared checkpoint and eval snapshot storage.")
    parser.add_argument("--trials-dir", default="", help="Optional separate location for live trial logs.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--gpu-arch", choices=["blackwell", "hopper"], default="blackwell")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--launch-modal", action="store_true", help="Provision the training nodes on Modal.")
    parser.add_argument("--modal-volume", help="Existing Modal volume with the model, datasets and run directory.")
    parser.add_argument("--modal-mount", default="/shared/easyppo", help="Mount point for the training volume.")
    parser.add_argument("--modal-sandbox-secret", help="Modal secret holding Harbor sandbox credentials.")
    opts = parser.parse_args()
    _resolve_sandbox_options(parser, opts)
    if opts.modal_volume and not opts.launch_modal and os.environ.get("EASYPPO_MODAL_VOLUME") != opts.modal_volume:
        parser.error("Use --launch-modal when requesting a Modal volume")
    if opts.launch_modal and opts.prepare_model_only:
        parser.error("--launch-modal runs training with an already prepared model")
    if opts.prepare_model_only:
        args = ScriptArgs(model_dir=opts.model_dir)
        model = str(Path(args.model_dir) / args.model_name)
        backend = args.create_backend()
        backend.exec_command_cpu(shlex.join(["hf", "download", args.hf_repo, "--revision", args.hf_revision, "--local-dir", model]))
        backend.convert_checkpoint(model_name=args.model_name, megatron_model_type=args.megatron_model_type, num_gpus_per_node=1, dir_dst=args.model_dir, hf_checkpoint=model, megatron_path=args.megatron_path)
        return
    if not all((opts.tasks_dir, opts.output_dir, opts.prompt_data, opts.eval_data)):
        parser.error("training requires --tasks-dir, --output-dir, --prompt-data and --eval-data")
    args = ScriptArgs(
        num_nodes=opts.num_nodes,
        num_gpus_per_node=opts.num_gpus_per_node,
        trainer_num_nodes=opts.trainer_num_nodes,
        trainer_gpus_per_node=opts.trainer_gpus_per_node,
        tensor_model_parallel_size=opts.tensor_model_parallel_size,
        eval_num_gpus=opts.eval_num_gpus,
        terminal_environment=opts.terminal_environment,
        terminal_memory_mb=opts.terminal_memory_mb,
        terminal_docker_compose=opts.terminal_docker_compose,
        eval_trials_per_gpu=opts.eval_trials_per_gpu,
        async_max_concurrent_samples=opts.async_max_concurrent_samples,
        ray_hostfile=opts.ray_hostfile,
        join_ray_workers=opts.num_nodes > 1,
        model_dir=opts.model_dir,
        output_dir=str(opts.output_dir),
        tasks_dir=str(opts.tasks_dir),
        prompt_data=str(opts.prompt_data),
        eval_data=str(opts.eval_data),
        critic_context_mode=opts.critic_context_mode,
        trials_dir=opts.trials_dir,
        score_centering=opts.score_centering,
        max_tokens_per_gpu=opts.max_tokens_per_gpu,
        critic_max_tokens_per_gpu=opts.critic_max_tokens_per_gpu,
        num_rollout=opts.num_rollout,
        num_critic_only_steps=opts.num_critic_only_steps,
        save_interval=opts.save_interval,
        **({"run_id": opts.run_id} if opts.run_id else {}),
    )
    if opts.launch_modal:
        from modal_launchers.terminus import launch

        if not opts.modal_volume:
            parser.error("--launch-modal requires --modal-volume")
        async_ppo._validate_dataset(args, dataset="tmax")
        async_ppo._validate(args)
        launch(opts, args, [arg for arg in sys.argv[1:] if arg != "--launch-modal"])
        return
    async_ppo._execute(
        args,
        dataset="tmax",
        script_path=__file__,
        extra_args=(
            "--fully-async",
            # Keep control actors on the head for volume leases and dedicated CPU sandbox nodes.
            *(("--pin-rollout-manager-to-head",)
              if os.environ.get("MILES_VOLUME_IO_LOCK") or opts.terminal_worker_placement == "cpu" else ()),
            *(("--checkpoint-commit-hook", "modal_launchers.runtime.commit_volume") if opts.modal_volume else ()),
            "--terminal-train-workers-per-node", str(opts.terminal_train_workers_per_node),
            "--terminal-eval-workers-per-node", str(opts.terminal_eval_workers_per_node),
            *(("--terminal-cpu-only",) if opts.terminal_environment == "docker" else ()),
            *(("--terminal-docker-runtime", opts.docker_runtime) if opts.docker_runtime else ()),
            *(("--terminal-docker-pids-limit", str(opts.docker_pids_limit)) if opts.docker_pids_limit else ()),
            *(("--terminal-worker-max-concurrency", str(opts.terminal_worker_max_concurrency))
              if opts.terminal_worker_max_concurrency is not None else ()),
            *(("--terminal-worker-placement", opts.terminal_worker_placement) if opts.terminal_worker_placement != "gpu" else ()),
            "--terminal-archive-trials",
            "--observe-training-entropy",
            "--log-passrate",
            "--log-multi-turn",
            "--balance-data",
            "--balance-by-flops",
            "--allow-partial-train-step",
            "--async-min-group-draws", "6",
            "--ppo-prompt-mean",
            "--normalize-advantages",
            "--async-data-buffer-selection", "random",
            "--eval-max-concurrent-trials-per-gpu", str(args.eval_trials_per_gpu),
            *(("--eval-sglang-max-running-requests", str(args.eval_trials_per_gpu)) if args.eval_num_gpus else ()),
            *(("--use-distributed-post",) if opts.use_distributed_post else ()),
            "--max-keep", str(opts.max_keep),
            "--use-checkpoint-opt-param-scheduler",
            *(("--async-save", "--use-persistent-ckpt-worker") if opts.async_save else ()),
            *(("--checkpoint-commit-hook", opts.checkpoint_commit_hook) if opts.checkpoint_commit_hook else ()),
            "--critic-max-tokens-per-gpu", str(args.critic_max_tokens_per_gpu),
            *(("--log-probs-backend", "fused") if args.score_centering else ()),
            "--pause-generation-mode",
            "in_place",
            "--async-max-concurrent-samples",
            str(args.async_max_concurrent_samples),
            "--async-initial-active-groups", "64",
            "--async-max-active-groups", "160",
            "--async-data-buffer-capacity-factor", "5",
            "--max-weight-staleness",
            "5",
            "--sglang-max-running-requests",
            "512",
            "--sglang-attention-backend",
            "triton" if opts.gpu_arch == "blackwell" else "fa3",
            "--sglang-linear-attn-backend",
            "triton",
            "--linear-attention-backend",
            "fla",
        ),
    )


if __name__ == "__main__":
    main()

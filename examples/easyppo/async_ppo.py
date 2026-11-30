"""Shared Qwen3.5-27B terminal recipe and one-step asynchronous launch helpers.

Dataset-specific run_* wrappers own the CLI. Synchronous launch helpers reuse
these parameter blocks while choosing the synchronous driver and PPO actor loss.
"""

import json
import math
import os
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import agentic_critic
from agentic_critic.fcs_env import DEFAULT_MAX_SUBMISSIONS, DEFAULT_MAX_TURNS
from examples.easyppo.frontiersmith import DEFAULT_SGLANG_SERVER_CONCURRENCY, DOCKER_JUDGE_URL
from miles.utils.external_utils import command_utils as U
from miles.utils.external_utils.command_utils.base_backend import BaseCommandBackend
from miles.utils.workers.types import ClusterBackend


@dataclass(frozen=True)
class _Recipe:
    batch: int
    oversample: int


_RECIPES = {"frontiersmith": _Recipe(32, 35), "tmax": _Recipe(32, 35)}


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: U.create_run_id())
    action: Literal["prepare", "train", "all"] = "all"
    num_nodes: int = 8
    num_gpus_per_node: int = 8
    join_ray_workers: bool = True
    ray_hostfile: str = "/root/mpi_rack_hostfile"
    trainer_num_nodes: int = 2
    trainer_gpus_per_node: int | None = None
    eval_num_gpus: int = 0
    rollout_num_gpus: int = 0
    dataset: Literal["frontiersmith", "tmax"] = "frontiersmith"
    model_dir: str = "/root/models"
    data_dir: str = "/root/datasets"
    model_name: str = "Qwen3.5-27B"
    megatron_model_type: str = "qwen3.5-27B"
    hf_repo: str = "Qwen/Qwen3.5-27B"
    hf_revision: str = "fc05daec18b0a78c049392ed2e771dde82bdf654"
    megatron_path: str = "/root/Megatron-LM"
    prompt_data: str = ""
    eval_data: str = ""
    tasks_dir: str = ""
    frontier_source_dir: str = ""
    frontier_judge_url: str = ""
    frontier_judge_timeout: int = 3600
    terminal_environment: Literal["docker", "daytona", "modal", "shared-judge"] = "docker"
    terminal_agent_protocol: Literal["terminal", "terminus-2"] = "terminal"
    terminal_memory_mb: int | None = None
    terminal_docker_compose: list[str] = field(default_factory=list)
    fcs_max_submissions: int = DEFAULT_MAX_SUBMISSIONS
    fcs_max_turns: int = DEFAULT_MAX_TURNS
    skip_eval_before_train: bool = False
    trials_dir: str = ""
    critic_context_mode: Literal["full_detach", "actor-summary"] = "full_detach"
    critic_load: str = ""
    critic_weights_only: bool = False
    num_rollout: int = 200
    num_critic_only_steps: int = 30
    samples_per_prompt: int = 16
    critic_steps_per_rollout: int = 4
    critic_return_std_floor: float = 0.075
    rollout_batch_size: int = 0
    over_sampling_batch_size: int = 0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    actor_lr_warmup_iters: int = 0
    actor_lr: float = 1e-6
    critic_lr: float = 5e-6
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8
    weight_decay: float = 0.01
    clip_grad: float = 1.0
    policy_clip: float = 0.2
    policy_clip_high: float = 0.28
    use_rollout_logprobs: bool = False
    score_centering: bool = True
    score_centering_candidates: int = 128
    score_centering_is: Literal["none", "tis", "mis"] = "tis"
    score_centering_tis_clip: float = 2.0
    score_centering_mis_low: float = 0.5
    score_centering_mis_high: float = 5.0
    score_centering_chunk_size: int = 128
    score_centering_recompute_loss: bool = True
    value_clip: float = 0.2
    value_loss_coef: float = 0.5
    max_context_tokens: int = 32768
    compaction: Literal["summary", "keep_last_turns", "none"] = "summary"
    compact_threshold: int = 24576
    max_new_tokens: int = 8192
    max_total_tokens: int = 120000
    fcs_summary_thinking: bool = True
    summary_tokens: int = 2048
    continue_on_length: bool = False
    max_steps: int = 300
    command_timeout: int = 120
    max_output_chars: int = 16000
    reward_mode: Literal["native", "test-count"] = "native"
    reward_key: str = "reward"
    pass_count_key: str = "passing_assertions"
    reward_divisor: float = 20.0
    max_tokens_per_gpu: int = 262144
    tensor_model_parallel_size: int = 4
    rollout_gpus_per_engine: int = 4
    sglang_mem_fraction_static: float = 0.7
    sglang_server_concurrency: int = DEFAULT_SGLANG_SERVER_CONCURRENCY
    eval_interval: int = 10
    eval_samples_per_prompt: int = 5
    eval_temperature: float | None = 1.0
    eval_top_p: float | None = 1.0
    eval_top_k: int | None = -1
    eval_max_tasks: int = 0
    eval_subset_seed: int = 42
    save_interval: int = 10
    seed: int = 1234
    chat_template_path: str = field(
        default_factory=lambda: str(Path(agentic_critic.__file__).with_name("qwen3_5_interleaved.jinja"))
    )

    def __post_init__(self):
        if self.dataset not in _RECIPES:
            raise ValueError("Choose frontiersmith or tmax")
        if not self.frontier_judge_url:
            self.frontier_judge_url = (
                "http://127.0.0.1:8081" if self.terminal_environment == "shared-judge" else DOCKER_JUDGE_URL
            )
        recipe = _RECIPES[self.dataset]
        if self.rollout_batch_size == 0:
            self.rollout_batch_size = recipe.batch
        if self.over_sampling_batch_size == 0:
            self.over_sampling_batch_size = max(recipe.oversample, self.rollout_batch_size)
        if self.colocate and self.trainer_num_nodes == 0:
            self.trainer_num_nodes = self.num_nodes
        if self.trainer_gpus_per_node is None:
            self.trainer_gpus_per_node = self.num_gpus_per_node
        if self.rollout_num_gpus == 0:
            self.rollout_num_gpus = self.num_nodes * self.num_gpus_per_node
            if not self.colocate:
                self.rollout_num_gpus -= self.trainer_num_nodes * self.trainer_gpus_per_node + self.eval_num_gpus

    @property
    def colocate(self) -> bool:
        return False

    @property
    def train_data(self) -> str:
        return self.prompt_data or str(Path(self.data_dir) / f"{self.dataset}.train.jsonl")

    @property
    def validation_data(self) -> str:
        filename = "fcs.eval.jsonl" if self.dataset == "frontiersmith" else "tb21.eval.jsonl"
        return self.eval_data or str(Path(self.data_dir) / filename)

    @property
    def eval_name(self) -> str:
        name = "fcs" if self.dataset == "frontiersmith" else "tb21"
        return name + "_quick" if self.eval_max_tasks else name

    @property
    def task_root(self) -> str:
        return self.tasks_dir or str(Path(self.data_dir) / "harbor")

    @property
    def source_dir(self) -> str:
        return self.frontier_source_dir or str(U.repo_base_dir / "Frontier-CS")

    @property
    def trial_root(self) -> str:
        return self.trials_dir or str(Path(self.output_dir) / self.run_id / "trials")

    @property
    def checkpoint_root(self) -> str:
        return str(Path(self.output_dir) / self.run_id / "checkpoints")


def _validate(args: ScriptArgs) -> None:
    if args.num_nodes <= 0 or args.num_gpus_per_node <= 0:
        raise ValueError("Node and per-node GPU counts must be positive")
    total_gpus = args.num_nodes * args.num_gpus_per_node
    if not 0 < args.trainer_gpus_per_node <= args.num_gpus_per_node or args.eval_num_gpus < 0:
        raise ValueError("Invalid per-node trainer GPU count or eval GPU reservation")
    if (
        args.cluster_backend != ClusterBackend.RAY
        and args.trainer_num_nodes > 1
        and args.trainer_gpus_per_node != args.num_gpus_per_node
    ):
        raise ValueError("This cluster backend requires whole nodes for multi-node trainers")
    trainer_gpus = args.trainer_num_nodes * args.trainer_gpus_per_node
    if args.colocate:
        if trainer_gpus != total_gpus or args.rollout_num_gpus != total_gpus or args.eval_num_gpus:
            raise ValueError(
                "Synchronous PPO shares all allocated GPUs: trainer nodes and rollout GPUs must cover the full allocation"
            )
    else:
        if not 0 < args.trainer_num_nodes <= args.num_nodes or trainer_gpus >= total_gpus:
            raise ValueError("Reserve positive, separate trainer and rollout node allocations")
        if trainer_gpus + args.rollout_num_gpus + args.eval_num_gpus != total_gpus or args.rollout_num_gpus <= 0:
            raise ValueError("Training GPUs plus dedicated rollout GPUs and eval GPUs must equal the allocation")
    if args.rollout_gpus_per_engine <= 0 or args.rollout_num_gpus % args.rollout_gpus_per_engine:
        raise ValueError("Rollout GPUs must divide into complete inference engines")
    if args.rollout_gpus_per_engine not in (1, 2, 4, 8):
        raise ValueError(f"{args.model_name} rollout TP must divide its attention and recurrent heads")
    if args.sglang_server_concurrency <= 0:
        raise ValueError("SGLang server concurrency must be positive")
    if args.tensor_model_parallel_size <= 0 or trainer_gpus % args.tensor_model_parallel_size:
        raise ValueError("Training GPUs must divide into complete tensor-parallel groups")
    # DP partitions episodes; one prompt's responses may span several ranks.
    global_batch_size = args.rollout_batch_size * args.samples_per_prompt
    if args.rollout_batch_size <= 0 or global_batch_size % (trainer_gpus // args.tensor_model_parallel_size):
        raise ValueError("Rollout episode batch must be positive and divisible by trainer DP size")
    if args.samples_per_prompt <= 1 or args.critic_steps_per_rollout <= 0:
        raise ValueError("Inverse-std training requires repeated samples and positive critic steps")
    if args.rollout_batch_size % args.critic_steps_per_rollout:
        raise ValueError("Critic mini-batches must contain complete prompt groups")
    critic_mini_batch = args.rollout_batch_size * args.samples_per_prompt // args.critic_steps_per_rollout
    if critic_mini_batch % (trainer_gpus // args.tensor_model_parallel_size):
        raise ValueError("Each critic mini-batch must distribute equal episode counts across trainer DP")
    if not math.isfinite(args.critic_return_std_floor) or args.critic_return_std_floor <= 0:
        raise ValueError("Critic inverse-std floor must be finite and positive")
    if args.eval_max_tasks < 0 or args.eval_subset_seed < 0:
        raise ValueError("Evaluation task limit and subset seed must be nonnegative")
    if args.eval_samples_per_prompt <= 0:
        raise ValueError("Evaluation samples per prompt must be positive")
    if args.terminal_environment == "shared-judge":
        if args.dataset != "frontiersmith":
            raise ValueError("shared-judge requires the FrontierSmith submit-only protocol")
        if args.terminal_memory_mb is not None or args.terminal_docker_compose:
            raise ValueError("Docker Compose and sandbox memory options require a sandbox environment")
    if args.terminal_memory_mb is not None and args.terminal_memory_mb <= 0:
        raise ValueError("Terminal sandbox memory must be positive")
    if args.fcs_max_submissions < 1 or args.fcs_max_turns < 1:
        raise ValueError("FCS submission and turn limits must be positive")
    if args.dataset not in ("frontiersmith", "tmax"):
        raise ValueError("Choose frontiersmith or tmax")
    if not args.colocate and args.over_sampling_batch_size < args.rollout_batch_size:
        raise ValueError("Oversampling batch cannot be smaller than the collected batch")
    if args.num_rollout <= 0 or not 0 <= args.num_critic_only_steps <= args.num_rollout:
        raise ValueError("Critic-only budget must be between zero and the positive rollout budget")
    if args.critic_context_mode not in ("full_detach", "actor-summary"):
        raise ValueError("Choose full_detach or actor-summary")
    if args.critic_weights_only and not args.critic_load:
        raise ValueError("--critic-weights-only requires --critic-load and a fresh run-id")
    if args.max_tokens_per_gpu < args.max_context_tokens:
        raise ValueError("Training token budget must fit at least one actor context")
    if args.eval_interval <= 0 or args.save_interval <= 0:
        raise ValueError("Evaluation and checkpoint intervals must be positive")
    if min(args.actor_lr, args.critic_lr, args.adam_eps, args.clip_grad, args.value_loss_coef) <= 0:
        raise ValueError("Learning rates, Adam epsilon, gradient clip and value coefficient must be positive")
    if not 0 < args.top_p <= 1 or args.temperature <= 0 or not 0 < args.sglang_mem_fraction_static < 1:
        raise ValueError("Invalid rollout sampling or SGLang memory setting")
    if args.top_k != -1 and args.top_k <= 0:
        raise ValueError("top-k must be -1 (disabled) or positive")
    if not 0 < args.adam_beta1 < 1 or not 0 < args.adam_beta2 < 1 or args.weight_decay < 0:
        raise ValueError("Invalid Adam betas or weight decay")
    if (not args.score_centering and not 0 < args.policy_clip < 1) or args.value_clip < 0:
        raise ValueError("Invalid policy/value clipping")
    if not math.isfinite(args.policy_clip_high) or args.policy_clip_high < 0:
        raise ValueError("Invalid upper policy clipping")
    if args.score_centering:
        if args.temperature != 1 or args.top_p != 1 or args.top_k != -1:
            raise ValueError("Terminal score centering requires unfiltered training sampling at temperature one")
        if args.score_centering_candidates <= 0 or args.score_centering_chunk_size <= 0:
            raise ValueError("Score centering requires positive candidate/chunk counts")
        if args.score_centering_is not in ("none", "tis", "mis"):
            raise ValueError("Choose score-centering-is none, tis or mis")
        if (
            not math.isfinite(args.score_centering_tis_clip)
            or args.score_centering_tis_clip <= 0
            or not math.isfinite(args.score_centering_mis_low)
            or not math.isfinite(args.score_centering_mis_high)
            or not 0 < args.score_centering_mis_low <= args.score_centering_mis_high
        ):
            raise ValueError("Invalid official score-centering importance-weight bounds")
    if args.reward_mode not in ("native", "test-count") or args.reward_divisor <= 0:
        raise ValueError("Invalid terminal reward mode or divisor")
    # Validate the same budget contract the online terminal wrapper consumes.
    # Optional terminal dependencies are loaded only when the launcher runs.
    from agentic_critic.terminal_env import TerminalConfig

    TerminalConfig(
        max_steps=args.max_steps,
        max_context_tokens=args.max_context_tokens,
        max_new_tokens=args.max_new_tokens,
        max_total_tokens=args.max_total_tokens,
        compaction=args.compaction,
        compact_threshold=args.compact_threshold,
        summary_tokens=args.summary_tokens,
        fcs_summary_thinking=args.fcs_summary_thinking,
        continue_on_length=args.continue_on_length,
        command_timeout=args.command_timeout,
        max_output_chars=args.max_output_chars,
    )


def _validate_dataset(args: ScriptArgs, *, dataset: str) -> None:
    if args.dataset != dataset:
        raise ValueError(f"This launcher requires --dataset {dataset}")


def _prepare(args: ScriptArgs, *, dataset: str) -> None:
    _validate_dataset(args, dataset=dataset)
    _validate(args)
    backend = args.create_backend()
    backend.exec_command_cpu(shlex.join(["mkdir", "-p", args.model_dir, args.data_dir]))
    if args.dataset == "frontiersmith":
        script, options = (
            "make_miles_frontiersmith_data.py",
            [
                "--source-dir",
                args.source_dir,
                "--tasks-dir",
                args.task_root,
                "--out",
                args.data_dir,
                "--judge-url",
                args.frontier_judge_url,
                "--judge-timeout",
                str(args.frontier_judge_timeout),
            ],
        )
    else:
        script, options = (
            "make_miles_terminal_data.py",
            [
                "--dataset",
                "tmax",
                "--tasks-dir",
                args.task_root,
                "--out",
                args.data_dir,
                "--tokenizer",
                str(Path(args.model_dir) / args.model_name),
            ],
        )
    hf_path = str(Path(args.model_dir) / args.model_name)
    backend.exec_command_cpu(
        shlex.join(["hf", "download", args.hf_repo, "--revision", args.hf_revision, "--local-dir", hf_path])
    )
    backend.exec_command_cpu(shlex.join(["python", str(U.repo_base_dir / "scripts" / script), *options]))
    backend.convert_checkpoint(
        model_name=args.model_name,
        megatron_model_type=args.megatron_model_type,
        num_gpus_per_node=args.num_gpus_per_node,
        dir_dst=args.model_dir,
        hf_checkpoint=hf_path,
        megatron_path=args.megatron_path,
    )


def _checkpoint_args(args: ScriptArgs) -> list[str]:
    fields = [
        "--hf-checkpoint",
        str(Path(args.model_dir) / args.model_name),
        "--ref-load",
        str(Path(args.model_dir) / (args.model_name + "_torch_dist")),
        "--load",
        args.checkpoint_root,
        "--save",
        args.checkpoint_root,
        "--critic-save",
        args.checkpoint_root + "_critic",
        "--critic-load",
        args.critic_load or args.checkpoint_root + "_critic",
        "--save-interval",
        str(args.save_interval),
    ]
    if args.critic_weights_only:
        fields += ["--finetune", "--no-load-optim", "--no-load-rng"]
    return fields


def _rollout_args(args: ScriptArgs) -> list[str]:
    eval_config = {
        "datasets": [
            {
                "name": args.eval_name,
                "path": args.validation_data,
                "max_samples": args.eval_max_tasks or None,
                "sample_seed": args.eval_subset_seed,
            }
        ]
    }
    return [
        "--prompt-data",
        args.train_data,
        "--input-key",
        "prompt",
        "--metadata-key",
        "metadata",
        "--custom-generate-function-path",
        "agentic_critic.miles_terminal.generate",
        "--rollout-shuffle",
        "--seed",
        str(args.seed),
        "--num-rollout",
        str(args.num_rollout),
        "--rollout-batch-size",
        str(args.rollout_batch_size),
        "--over-sampling-batch-size",
        str(args.over_sampling_batch_size),
        "--n-samples-per-prompt",
        str(args.samples_per_prompt),
        "--global-batch-size",
        str(args.rollout_batch_size * args.samples_per_prompt),
        "--rollout-temperature",
        str(args.temperature),
        "--rollout-top-p",
        str(args.top_p),
        "--rollout-top-k",
        str(args.top_k),
        "--rollout-max-response-len",
        str(args.max_new_tokens),
        "--rollout-max-context-len",
        str(args.max_context_tokens),
        "--update-weights-interval",
        "1",
        "--eval-config",
        U.encode_pseudo_file(json.dumps(eval_config)),
        "--eval-interval",
        str(args.eval_interval),
        "--no-eval-on-epoch",
        *(["--skip-eval-before-train"] if args.skip_eval_before_train else []),
        "--no-save-on-epoch",
        "--n-samples-per-eval-prompt",
        str(args.eval_samples_per_prompt),
        *(["--eval-temperature", str(args.eval_temperature)] if args.eval_temperature is not None else []),
        *(["--eval-top-p", str(args.eval_top_p)] if args.eval_top_p is not None else []),
        *(["--eval-top-k", str(args.eval_top_k)] if args.eval_top_k is not None else []),
        "--eval-max-response-len",
        str(args.max_new_tokens),
    ]


def _terminal_args(args: ScriptArgs) -> list[str]:
    protocol = []
    if args.dataset == "frontiersmith":
        protocol = [
            "--terminal-agent-protocol", "fcs-submit",
            "--fcs-max-submissions", str(args.fcs_max_submissions),
            "--fcs-max-turns", str(args.fcs_max_turns),
        ]
    elif args.terminal_agent_protocol != "terminal":
        protocol = ["--terminal-agent-protocol", args.terminal_agent_protocol]
    return [
        *protocol,
        *(["--chat-template-path", args.chat_template_path] if args.chat_template_path else []),
        "--terminal-enable-thinking",
        *(["--terminal-continue-on-length"] if args.continue_on_length else []),
        "--terminal-tasks-dir",
        args.task_root,
        "--terminal-trials-dir",
        args.trial_root,
        "--terminal-environment",
        args.terminal_environment,
        *(["--fcs-judge-url", args.frontier_judge_url] if args.terminal_environment == "shared-judge" else []),
        *(["--terminal-memory-mb", str(args.terminal_memory_mb)] if args.terminal_memory_mb is not None else []),
        *[value for path in args.terminal_docker_compose for value in ("--terminal-docker-compose", path)],
        "--terminal-compaction",
        args.compaction,
        "--terminal-compact-threshold",
        str(args.compact_threshold),
        "--terminal-max-context-tokens",
        str(args.max_context_tokens),
        "--terminal-max-new-tokens",
        str(args.max_new_tokens),
        "--terminal-max-total-tokens",
        str(args.max_total_tokens),
        *([] if args.fcs_summary_thinking else ["--no-terminal-fcs-summary-thinking"]),
        "--terminal-summary-tokens",
        str(args.summary_tokens),
        "--terminal-max-steps",
        str(args.max_steps),
        "--terminal-command-timeout",
        str(args.command_timeout),
        "--terminal-max-output-chars",
        str(args.max_output_chars),
        "--terminal-reward-mode",
        args.reward_mode,
        "--terminal-reward-key",
        args.reward_key,
        "--terminal-pass-count-key",
        args.pass_count_key,
        "--terminal-reward-divisor",
        str(args.reward_divisor),
    ]


def _algorithm_args(args: ScriptArgs, *, keep_old_actor: bool = True) -> list[str]:
    argv = [
        "--advantage-estimator",
        "ppo",
        "--gamma",
        "1",
        "--lambd",
        "1",
        "--critic-context-mode",
        args.critic_context_mode,
        "--num-critic-only-steps",
        str(args.num_critic_only_steps),
        "--critic-num-steps-per-rollout",
        str(args.critic_steps_per_rollout),
        "--critic-return-std-floor",
        str(args.critic_return_std_floor),
        *(["--filter-truncated-in-actor-loss"] if args.dataset == "frontiersmith" or args.terminal_agent_protocol != "terminus-2" else []),
        "--value-clip",
        str(args.value_clip),
        "--value-loss-coef",
        str(args.value_loss_coef),
        "--entropy-coef",
        "0",
        "--kl-coef",
        "0",
        "--calculate-per-token-loss",
        "--log-critic-explained-variance",
        "--optimizer",
        "adam",
        "--lr",
        str(args.actor_lr),
        "--critic-lr",
        str(args.critic_lr),
        "--adam-beta1",
        str(args.adam_beta1),
        "--adam-beta2",
        str(args.adam_beta2),
        "--adam-eps",
        str(args.adam_eps),
        "--weight-decay",
        str(args.weight_decay),
        "--clip-grad",
        str(args.clip_grad),
        "--lr-decay-style",
        "constant",
        "--lr-warmup-iters",
        str(args.actor_lr_warmup_iters),
        "--critic-lr-warmup-iters",
        "0",
    ]
    if args.score_centering:
        argv += [
            "--loss-type",
            "score_centering",
            "--use-rollout-logprobs",
            # This Miles base predates the upstream SC auto-enable. Use the
            # existing SGLang flag explicitly, matching the official recipe.
            "--sglang-enable-fp32-lm-head",
            "--rollout-top-logprobs-num",
            str(args.score_centering_candidates),
            "--score-centering-is",
            args.score_centering_is,
            "--log-probs-chunk-size",
            str(args.score_centering_chunk_size),
        ]
        if args.score_centering_is == "tis":
            argv += ["--score-centering-tis-clip", str(args.score_centering_tis_clip)]
        elif args.score_centering_is == "mis":
            argv += [
                "--score-centering-mis-low",
                str(args.score_centering_mis_low),
                "--score-centering-mis-high",
                str(args.score_centering_mis_high),
            ]
        if args.score_centering_recompute_loss:
            argv += ["--recompute-loss-function"]
    else:
        if args.use_rollout_logprobs:
            argv += ["--use-rollout-logprobs"]
        elif keep_old_actor:
            argv += ["--keep-old-actor"]
        argv += [
            "--eps-clip",
            str(args.policy_clip),
            "--eps-clip-high",
            str(args.policy_clip_high),
        ]
    return argv


def _resource_args(args: ScriptArgs) -> list[str]:
    placement = (
        ["--colocate", "--offload-rollout"] if args.colocate else ["--rollout-num-gpus", str(args.rollout_num_gpus)]
    )
    if args.eval_num_gpus:
        placement += [
            "--eval-num-gpus",
            str(args.eval_num_gpus),
            "--eval-hf-dir",
            str(Path(args.output_dir) / args.run_id / "eval-snapshots"),
        ]
    return [
        "--actor-num-nodes",
        str(args.trainer_num_nodes),
        "--actor-num-gpus-per-node",
        str(args.trainer_gpus_per_node),
        "--critic-num-nodes",
        str(args.trainer_num_nodes),
        "--critic-num-gpus-per-node",
        str(args.trainer_gpus_per_node),
        "--num-gpus-per-node",
        str(args.num_gpus_per_node),
        *placement,
        "--rollout-num-gpus-per-engine",
        str(args.rollout_gpus_per_engine),
        "--sglang-mem-fraction-static",
        str(args.sglang_mem_fraction_static),
        "--sglang-server-concurrency",
        str(args.sglang_server_concurrency),
        "--tensor-model-parallel-size",
        str(args.tensor_model_parallel_size),
        *(["--sequence-parallel"] if args.tensor_model_parallel_size > 1 else []),
        "--pipeline-model-parallel-size",
        "1",
        "--context-parallel-size",
        "1",
        "--use-distributed-optimizer",
        "--optimizer-cpu-offload",
        "--overlap-cpu-optimizer-d2h-h2d",
        "--use-precision-aware-optimizer",
        "--offload-train",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        str(args.max_tokens_per_gpu),
        "--recompute-granularity",
        "full",
        "--recompute-method",
        "uniform",
        "--recompute-num-layers",
        "1",
        "--attention-dropout",
        "0",
        "--hidden-dropout",
        "0",
        "--attention-backend",
        "flash",
        "--accumulate-allreduce-grads-in-fp32",
        "--attention-softmax-in-fp32",
    ]


def _ray_worker_startup(args: ScriptArgs, backend: BaseCommandBackend) -> Callable[[], None] | None:
    if (
        args.cluster_backend != ClusterBackend.RAY
        or not args.join_ray_workers
        or U.get_bool_env_var("MILES_SCRIPT_EXTERNAL_RAY")
    ):
        return None
    master_addr = os.environ.get("MASTER_ADDR")
    if not master_addr:
        raise ValueError("Set MASTER_ADDR to the Ray head address reachable from every host in --ray-hostfile")
    head_host = os.environ.get("MLP_WORKER_0_HOST")
    return lambda: backend.ssh_start_ray_workers(
        master_addr=master_addr,
        num_gpus_per_node=args.num_gpus_per_node,
        hostfile=shlex.quote(args.ray_hostfile),
        head_host=head_host,
    )


def _execute(args: ScriptArgs, *, dataset: str, script_path: str, extra_args: tuple[str, ...] = ()) -> None:
    _validate_dataset(args, dataset=dataset)
    _validate(args)
    argv = (
        _checkpoint_args(args)
        + _rollout_args(args)
        + _terminal_args(args)
        + _algorithm_args(args)
        + _resource_args(args)
        + list(extra_args)
        + shlex.split(U.get_default_wandb_args(script_path, run_id=args.run_id))
    )
    backend = args.create_backend()
    backend.execute_train(
        train_args=shlex.join(argv),
        train_script="train_async.py",
        num_gpus_per_node=args.num_gpus_per_node,
        megatron_model_type=args.megatron_model_type,
        megatron_path=args.megatron_path,
        extra_env_vars={"PYTHONPATH": args.megatron_path},
        before_ray_job_submit=_ray_worker_startup(args, backend),
    )

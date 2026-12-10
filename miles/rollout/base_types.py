from __future__ import annotations

import abc
from argparse import Namespace
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from miles.rollout.data_source import DataSource
from miles.rollout.filter_hub.base_types import iter_samples
from miles.utils.types import Sample

if TYPE_CHECKING:
    from miles.rollout.inference_rollout.inference_rollout_common import GenerateState


@dataclass(frozen=True)
class RolloutFnConstructorInput:
    args: Namespace
    # TODO may refactor DataSource API
    data_source: DataSource


@dataclass(frozen=True)
class RolloutFnBaseInput:
    rollout_id: int

    @property
    def evaluation(self):
        raise NotImplementedError


# subclassing for different data in the future
@dataclass(frozen=True)
class RolloutFnTrainInput(RolloutFnBaseInput):
    # engine weight version, None before the first weight update
    weight_version: int | None = None
    # which policy model asked for this rollout; None when the run trains one policy
    trainer_model_id: str | None = None

    @property
    def evaluation(self):
        return False


@dataclass(frozen=True)
class RolloutFnEvalInput(RolloutFnBaseInput):
    invocation_id: str = field(default_factory=lambda: uuid4().hex)
    generate_state: GenerateState | None = None
    weight_version: str | None = None
    hf_dir: str | None = None

    @property
    def evaluation(self):
        return True


def compute_kv_cache_namespace(args: Namespace, input: RolloutFnBaseInput) -> str | None:
    if not args.namespaced_radix_cache:
        return None
    if input.evaluation:
        assert isinstance(input, RolloutFnEvalInput)
        return f"eval:-:{input.rollout_id}:{input.invocation_id}"
    return f"train:{input.trainer_model_id or '-'}:{input.rollout_id}"


def stamp_kv_cache_namespace(samples: Sample | list[Any], *, namespace: str | None) -> None:
    if namespace is None:
        return
    if isinstance(samples, list):
        for item in samples:
            stamp_kv_cache_namespace(item, namespace=namespace)
    elif samples.kv_cache_namespace is None:
        samples.kv_cache_namespace = namespace


_train_submission_ids = count()


def stamp_train_kv_cache_namespaces(groups: list[list[Sample]], *, namespace: str | None) -> None:
    if namespace is None:
        return
    for group in groups:
        # Resuming a partial group keeps its started siblings' namespace.
        # A reset/retried group gets a fresh salt even within the same rollout.
        existing = {s.kv_cache_namespace for s in iter_samples(group) if s.kv_cache_namespace is not None}
        if len(existing) > 1:
            raise ValueError("Training prompt group carries conflicting KV cache namespaces")
        group_namespace = existing.pop() if existing else f"{namespace}:g{next(_train_submission_ids)}"
        stamp_kv_cache_namespace(group, namespace=group_namespace)


# TODO make it frozen
@dataclass
class RolloutFnTrainOutput:
    samples: list[list[Sample]]
    metrics: dict[str, Any] = None


# TODO make it frozen
@dataclass
class RolloutFnEvalOutput:
    data: dict[str, dict[str, Any]]
    metrics: dict[str, Any] = None


RolloutFnInput = RolloutFnTrainInput | RolloutFnEvalInput
RolloutFnOutput = RolloutFnTrainOutput | RolloutFnEvalOutput


class BaseRolloutFn(abc.ABC):
    def __init__(self, input: RolloutFnConstructorInput) -> None:
        self.constructor_input = input

    @abc.abstractmethod
    def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        raise NotImplementedError

    def save(self, directory: Path) -> None:
        return None

    def load(self, directory: Path) -> None:
        return None

    async def dispose(self) -> None:
        return None


@dataclass(frozen=True)
class GenerateFnInput:
    state: GenerateState
    sample: Sample
    sampling_params: dict[str, Any]
    evaluation: bool

    @property
    def args(self) -> Namespace:
        return self.state.args


@dataclass(frozen=True)
class GenerateFnOutput:
    # One generate may lead to multiple samples, such as multi-agent, tree-like exploration, or
    # multi-turn with removing thinking tokens.
    samples: Sample | list[Sample]


def call_rollout_fn(fn, *args, evaluation: bool, **kwargs):
    """Legacy rollout function call interface. Used when MILES_USE_LEGACY_ROLLOUT_V1 is enabled."""
    output = fn(*args, **kwargs, evaluation=evaluation)

    # compatibility for legacy version
    if not isinstance(output, (RolloutFnTrainOutput, RolloutFnEvalOutput)):
        output = RolloutFnEvalOutput(data=output) if evaluation else RolloutFnTrainOutput(samples=output)

    return output

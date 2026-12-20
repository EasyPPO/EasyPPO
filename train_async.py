import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from miles.backends.training_utils.checkpoint.joint_checkpoint import (
    add_checkpoint_arguments,
    finalize_checkpoint,
    prepare_checkpoint_retention,
    prepare_rollout_checkpoint,
)
from miles.ray.placement_group import (
    create_rollout_components,
    create_training_models,
    maybe_start_api_server,
    update_weights,
)
from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.utils.arguments import parse_args, validate_async_off_policy_correction
from miles.utils.async_utils import Disposer, eager_create_task
from miles.utils.data import remove_rollout_data_refs, remove_train_output_refs
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.misc import should_run_periodic_action
from miles.utils.orchestration_utils import init_orchestration_script

from miles.utils.tracking_utils.tracking import log_rollout_perf

if TYPE_CHECKING:
    from miles.ray.train.group import TrainerController

logger = logging.getLogger(__name__)


@dataclass
class _PendingCheckpoint:
    rollout_id: int
    model_cells: list[tuple["TrainerController", tuple[str, str]]]
    model_drain_time: float = 0.0

    async def drain_model(self, model: "TrainerController") -> None:
        for index, (writer, cell) in enumerate(self.model_cells):
            if writer is not model:
                continue
            started = time.monotonic()
            await model.finish_async_checkpoint(*cell)
            self.model_drain_time += time.monotonic() - started
            self.model_cells.pop(index)
            return

    async def drain_models(self) -> None:
        while self.model_cells:
            await self.drain_model(self.model_cells[0][0])


# The framework supports other asynchronous approaches such as fully async (see miles/rollout/fully_async_rollout.py).
async def train(args, *, disposer: Disposer):
    assert not args.colocate or args.fully_async, "Colocation is only supported for async training with --fully-async."
    max_keep = prepare_checkpoint_retention(args)
    validate_async_off_policy_correction(args)
    _worker_manager = init_orchestration_script(args, disposer=disposer)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    inference_controller, rollout_executor, num_rollout_per_epoch = await create_rollout_components(args)
    disposer.add(inference_controller, rollout_executor)

    # create the actor and critic models
    actor_model, critic_model = await create_training_models(args, rollout_executor)
    disposer.add(critic_model, actor_model)

    disposer.add(
        maybe_start_api_server(args, trainer_models={"actor": actor_model}, inference_controller=inference_controller)
    )
    disposer.add(rollout_executor)
    maybe_start_mini_ft_controller(args)

    # always update weight first so that sglang has the loaded weights from training.
    await update_weights(args, actor_model, rollout_executor, inference_controller)

    if args.check_weight_update_equal:
        await inference_controller.check_weights(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await inference_controller.onload_kv()

    eval_dispatcher = EvalDispatcher(args, actor_model, rollout_executor)
    disposer.add_exit(eval_dispatcher.close)

    recover_evals = max_keep and args.eval_interval and args.eval_uses_snapshots and args.eval_hf_dir
    if recover_evals:
        previous = args.start_rollout_id - 1
        previous_eval_due = 0 <= previous < args.num_rollout and should_run_periodic_action(
            previous,
            args.eval_interval,
            num_rollout_per_epoch if getattr(args, "eval_on_epoch", True) else None,
            args.num_rollout,
        )
        await inference_controller.prepare_eval()
        await eval_dispatcher.resume_groups(args.start_rollout_id, previous_eval_due=previous_eval_due)
    elif args.eval_interval is not None and args.start_rollout_id == 0 and not args.skip_eval_before_train:
        await inference_controller.prepare_eval()
        await eval_dispatcher.dispatch(0, hf_dir=args.hf_checkpoint)

    async def save_training_model(model, rollout_id, force_sync, defer):
        if args.use_critic and args.offload_train:
            await model.onload()
        cell = None
        if defer:
            cell = await model.start_async_checkpoint(rollout_id)
        else:
            await model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic and args.offload_train:
            await model.offload()
        return cell

    async def publish_pending(pending: _PendingCheckpoint):
        started = time.monotonic()
        await rollout_executor.finish_rollout_save()
        rollout_drain_time = time.monotonic() - started
        await pending.drain_models()
        log_rollout_perf(
            args, pending.rollout_id, checkpoint_drain_wait_time=pending.model_drain_time + rollout_drain_time
        )
        finalize_checkpoint(args, pending.rollout_id, max_keep)

    async def offload_train():
        if args.use_critic:
            return
        if args.offload_train:
            await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def prepare_and_generate(rollout_id):
        try:
            await inference_controller.prepare_rollout(rollout_id)
            return await rollout_executor.get(rollout_id)
        except Exception as exc:
            exc.add_note(f"Preparing or collecting rollout {rollout_id}")
            raise

    # async train loop.
    if args.start_rollout_id >= args.num_rollout:
        # The final checkpoint is committed before final evaluation. Finish that
        # evaluation when a timeout interrupted it, without collecting another batch.
        if (
            not recover_evals and max_keep and args.num_rollout > 0
            and args.start_rollout_id == args.num_rollout and args.eval_interval
        ):
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(args.num_rollout - 1, force=True)
        return
    rollout_data_next_future = await eager_create_task(prepare_and_generate(args.start_rollout_id))
    pending_checkpoint = None
    actor_cpu_offload = bool(getattr(args, "optimizer_cpu_offload", False))
    critic_cpu_offload = actor_cpu_offload and bool(getattr(args, "critic_optimizer_cpu_offload", True))
    active_slots = args.fully_async and args.async_max_active_groups is not None
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        # Sync the last generation
        if rollout_data_next_future is not None:
            rollout_data_curr_ref = await rollout_data_next_future

        has_next_rollout = rollout_id + 1 < args.num_rollout
        weight_update_due = (rollout_id + 1) % args.update_weights_interval == 0

        # The producer keeps generating without a pending get(). Drain after
        # weight publication and, under the active cap, after releasing this batch.
        defer_next_drain = args.fully_async and has_next_rollout and (weight_update_due or active_slots)
        if args.colocate:
            await inference_controller.pause_generation(mode=args.pause_generation_mode)
            await inference_controller.flush_cache()
            if args.offload_rollout:
                await inference_controller.offload_kv()
                await inference_controller.offload_weights()
        else:
            # Start the next rollout early.
            if has_next_rollout and not defer_next_drain:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        # Join each writer just before its optimizer can mutate the saved CPU tensors.
        values = None
        if args.use_critic:
            if pending_checkpoint is not None and critic_cpu_offload:
                await pending_checkpoint.drain_model(critic_model)
            values = await critic_model.train(rollout_id, rollout_data_curr_ref.for_critic())
            if args.offload_train:
                await critic_model.offload()
        if not args.use_critic or rollout_id >= args.num_critic_only_steps:
            if pending_checkpoint is not None and actor_cpu_offload:
                await pending_checkpoint.drain_model(actor_model)
            await actor_model.train(rollout_id, rollout_data_curr_ref, external_data=values)
            if args.use_critic and args.offload_train:
                await actor_model.offload()
        if args.use_critic:
            remove_train_output_refs(values)
        remove_rollout_data_refs(args, rollout_data_curr_ref)
        if active_slots and not weight_update_due:
            await rollout_executor.release_trained_groups()
            if has_next_rollout and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        # Join the rollout writer and any remaining model writers before a save or volume commit.
        if pending_checkpoint is not None:
            await publish_pending(pending_checkpoint)
            pending_checkpoint = None

        eval_dispatcher.flush_progress()

        eval_due = should_run_periodic_action(
            rollout_id,
            args.eval_interval,
            num_rollout_per_epoch if getattr(args, "eval_on_epoch", True) else None,
            args.num_rollout,
        )
        debug_exit_due = (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        )
        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if external_save or should_run_periodic_action(
            rollout_id,
            args.save_interval,
            num_rollout_per_epoch if getattr(args, "save_on_epoch", True) else None,
            args.num_rollout,
        ):
            force_sync = external_save or not has_next_rollout
            defer = (
                max_keep > 0
                and getattr(args, "async_save", False)
                and args.train_backend == "megatron"
                and not debug_exit_due
                and not force_sync
                and not (
                    eval_due
                    and args.eval_uses_snapshots
                    and args.eval_hf_dir is not None
                    and getattr(args, "checkpoint_commit_hook", None)
                )
            )
            force_sync = force_sync or (max_keep > 0 and not defer)
            # Capture the rollout before model saves. Deferred writers join before joint publication.
            if max_keep > 0:
                prepare_rollout_checkpoint(args)
                await rollout_executor.save(rollout_id, background=defer)
            actor_cell = await save_training_model(actor_model, rollout_id, force_sync, defer)
            model_cells = [(actor_model, actor_cell)]
            if args.use_critic:
                critic_cell = await save_training_model(critic_model, rollout_id, force_sync, defer)
                model_cells.append((critic_model, critic_cell))
            if defer:
                pending_checkpoint = _PendingCheckpoint(rollout_id, model_cells)
            elif max_keep > 0:
                finalize_checkpoint(args, rollout_id, max_keep)
            else:
                await rollout_executor.save(rollout_id)
            if external_save:
                os.remove(args.save_trigger_sentinel)

        if args.colocate:
            await offload_train()
            if args.offload_rollout:
                await inference_controller.onload_weights()
        if weight_update_due:
            if not args.fully_async:
                # sync generate before update weights to prevent update weight in the middle of generation
                rollout_data_curr_ref = (await x) if (x := rollout_data_next_future) is not None else None
                rollout_data_next_future = None
            await update_weights(args, actor_model, rollout_executor, inference_controller, rollout_id=rollout_id)
            if active_slots:
                await rollout_executor.release_trained_groups()
            if defer_next_drain and not args.colocate:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))
        if args.colocate:
            if args.offload_rollout:
                await inference_controller.onload_kv()
            await inference_controller.continue_generation()
            if rollout_id + 1 < args.num_rollout:
                rollout_data_next_future = await eager_create_task(prepare_and_generate(rollout_id + 1))

        if eval_due:
            await inference_controller.prepare_eval()
            await eval_dispatcher.dispatch(rollout_id, force=rollout_id == args.num_rollout - 1)

        if debug_exit_due:
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break


async def run_training(args):
    async with Disposer() as disposer:
        try:
            await train(args, disposer=disposer)
        except (Exception, asyncio.CancelledError):
            logger.exception("Async training driver exiting before worker cleanup")
            raise


if __name__ == "__main__":
    args = parse_args(add_custom_arguments=add_checkpoint_arguments)
    asyncio.run(run_training(args))

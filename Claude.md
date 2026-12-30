# Qwen3.5-9B PPO

**Current runs use Terminal Bench only.** Choose where Harbor runs its sandboxes.

- [Local Docker](#local-docker-launch-dedicated-cpu-sandbox-nodes) (`--terminal-environment docker`): use dedicated 0-GPU Ray nodes in production (`--terminal-worker-placement cpu`). GPU nodes run training and inference, with the Miles control plane pinned to the head. Use Docker on one GPU host (`--terminal-worker-placement gpu`) for small development runs.
- [Modal](#modal-launch-remote-modal-sandboxes) (`--terminal-environment modal`, default): run elastic sandboxes on Modal with a self-managed GPU cluster or with Modal GPU nodes provisioned by `modal_launchers.terminal` or `--launch-modal`.

See [Resource planning](#resource-planning) for GPU splits, CPU node counts and sandbox concurrency.

Run from the repository root in a Miles training image with Megatron installed.
Set `MODEL_DIR`, `DATA_DIR` and `RUN_DIR` to shared directories accessible at
the same paths on every worker. On an existing Ray cluster, run the launchers
on the head node with `MILES_SCRIPT_EXTERNAL_RAY=1`, `MASTER_ADDR` set to its
worker-reachable address and `RAY_ADDRESS` set to its Ray Jobs HTTP endpoint.

```bash
python -m pip install -e '.[agentic,terminal]'
```

## FCS

**Configure.** Train synchronous PPO from `HuanzhiMao/Qwen3.5-9B-FrontierCS-SFT-DSv3.1`
on 200 FrontierSmith tasks. Set `NUM_NODES` and `GPUS_PER_NODE` to the allocation.
Training and rollout share GPUs with offload. Training uses TP2 and rollout uses
one GPU per engine with four concurrent trials. Set `JUDGE_URL` to the judge's
internal HTTP address reachable from every worker.

**Prepare.** Start the CPU judge on its host, then run the preparation command
on the training cluster to generate Harbor tasks and JSONL, download the model,
and convert its checkpoint on GPU.

```bash
(cd Frontier-CS/algorithmic && FRONTIERCS_JUDGE_BIND_IP=0.0.0.0 docker compose up -d --build)
curl --fail "$JUDGE_URL/problems"
```

```bash
FCS=(
  examples/easyppo/run_qwen3_5_9b_sync_frontiersmith.py
  --num-nodes "$NUM_NODES" --num-gpus-per-node "$GPUS_PER_NODE"
  --frontier-judge-url "$JUDGE_URL"
  --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" --output-dir "$RUN_DIR"
)
python "${FCS[@]}" --action prepare
```

**Launch.** Select `full_detach` or `actor-summary`. Each batch contains 32 prompts
× 16 trajectories, split into four critic mini-batches of 128. The actor updates
once per batch after 30 critic-only batches. Generation uses a 131,072-token
context, 24,576 tokens per action, an 8,192-token summary cap, a 12,000-token
compaction threshold and a 150,000-token episode budget.

```bash
MODE=full_detach
python "${FCS[@]}" --action train --critic-context-mode "$MODE" --run-id "fs-9b-$MODE" \
  --num-rollout 100 --num-critic-only-steps 30 --critic-steps-per-rollout 4 \
  --rollout-batch-size 32 --samples-per-prompt 16 \
  --eval-interval 10 --eval-max-tasks 0 --eval-samples-per-prompt 3 \
  --save-interval 5 --max-keep 2
```

Evaluation uses all 180 Frontier-CS tasks with three trials each at startup and
every ten batches. Reuse the run ID and output directory to resume. For a
Modal-hosted FCS cluster, use the [Modal launch instructions](modal_launchers/README.md)
with `--model-size 9b`.

## Terminal Bench

For Slurm allocations, see [Slurm launch and GPU architecture notes](#slurm-launch-and-gpu-architecture-notes).

- [Local Docker](#local-docker-launch-dedicated-cpu-sandbox-nodes) (`--terminal-environment docker`). In production, use `--terminal-worker-placement cpu` to run Harbor on dedicated 0-GPU nodes in the same Ray cluster. GPU nodes handle training and inference, with Miles control actors pinned to the head. For small development runs on a single GPU host, use `--terminal-worker-placement gpu`.
- [Modal](#modal-launch-remote-modal-sandboxes) (`--terminal-environment modal`, default). Harbor starts remote sandboxes on demand. Use a self-managed GPU cluster or provision GPU nodes on Modal with `modal_launchers.terminal` or `--launch-modal`.

Choose the CPU allocation and concurrency caps for either mode in [Resource planning](#resource-planning).

### Local Docker launch (dedicated CPU sandbox nodes)

This production example uses two 8×B200 GPU nodes and 200–300 vCPU across
dedicated 0-GPU sandbox nodes. The GPU head hosts the Miles control plane.

#### 1. Prepare the hosts

Use the same Linux x86-64 Miles checkout and a shared writable filesystem
mounted at the same absolute path on every node. Allow Ray and rollout HTTP
traffic across the private cluster and NCCL traffic between GPU nodes.
Use a checkout outside `/tmp`. Replace the example addresses and paths.

```bash
set -eo pipefail
export TB_ROOT=/shared/easyppo
export MASTER_ADDR=10.0.0.10 WORKER_IP=10.0.0.11  # GPU head and GPU worker
test -d "$TB_ROOT" && test -w "$TB_ROOT" || exit 1
git rev-parse HEAD
git status --short
```

Install the NVIDIA driver and Container Toolkit on GPU hosts. Install Docker
Engine on all hosts for the Ray runtime containers. On **each CPU host**,
provide Buildx and Compose v2 and size the image cache and local staging disk.
Allow a Compose network per simultaneous trial plus headroom. For example,
an unused `{"default-address-pools":[{"base":"10.240.0.0/16","size":24}]}`
in `/etc/docker/daemon.json` provides 256 subnets. Choose a range clear of
cluster routes and merge changes before starting workloads. Check file
descriptor, inotify and conntrack limits against peak per-host concurrency.

```bash
docker info && docker compose version && docker buildx version
df -h "$TB_ROOT" /tmp "$(docker info --format '{{.DockerRootDir}}')"
df -i "$TB_ROOT" /tmp "$(docker info --format '{{.DockerRootDir}}')"
ulimit -n
sysctl fs.inotify.max_user_watches fs.inotify.max_user_instances \
  net.netfilter.nf_conntrack_count net.netfilter.nf_conntrack_max
```

Build the CUDA 13 image once and distribute it to every node. The build
driver reads `release-lock.json`. With an existing
matching [Miles runtime](examples/easyppo/USAGE.md#installation), set
`IMAGE` to that image and skip the build.

```bash
python3 -m venv "$HOME/.venvs/tb-image"
"$HOME/.venvs/tb-image/bin/python" -m pip install typer
"$HOME/.venvs/tb-image/bin/python" docker/build.py \
  --variant cu13-x86 --image-tag custom --custom-tag tb-local --output type=docker
export IMAGE=radixark/miles:tb-local
```

Use the same runtime image on the CPU nodes to match Python, Ray and worker
dependencies. Set `TB_ROLE=gpu` on both GPU hosts and `TB_ROLE=cpu` on every
sandbox host in the current shell. The CPU Ray container needs the host
daemon socket and host-local `/tmp` mounted at `/tmp`. The daemon resolves
Harbor bind paths on its host. Give socket access only to the trusted Ray
container. Supply W&B credentials on the GPU hosts if needed.

```bash
case "${TB_ROLE:?set TB_ROLE to gpu or cpu}" in
  gpu) role_args=(--gpus all) ;;
  cpu) role_args=(--mount type=bind,src=/tmp,dst=/tmp
                  --mount type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock) ;;
  *) exit 1 ;;
esac
docker run -d --rm --name tb-ray "${role_args[@]}" --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --mount "type=bind,src=$PWD,dst=/workspace/EasyPPO" \
  --mount "type=bind,src=$TB_ROOT,dst=$TB_ROOT" \
  -e TB_ROOT -e MASTER_ADDR -e WORKER_IP -e HF_TOKEN \
  -e WANDB_API_KEY -e WANDB_ENTITY -e WANDB_BASE_URL -e MILES_WANDB_KEY_FROM_ENV=1 \
  -e PYTHONUNBUFFERED=1 -e NVTE_FLASH_ATTN_V4=1 \
  -e PYTHONPATH=/workspace/EasyPPO:/root/Megatron-LM \
  -w /workspace/EasyPPO --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
docker exec -it tb-ray bash
```

#### 2. Install and check the Ray runtime

Inside **every Ray container**, install the project from the same checkout.
Keep the Python and Ray versions identical across roles.

```bash
set -eo pipefail
cd /workspace/EasyPPO
python -m pip install -e '.[agentic,terminal]' pyarrow typed-argument-parser
python -c 'import miles, ray, harbor, transformers, zstandard; print(ray.__version__)'
```

On **each CPU node**, install the Docker CLI with Compose v2 and Buildx if
needed, then check socket access and limits as the Ray user.

```bash
docker info >/dev/null && docker compose version && docker buildx version
ulimit -n
python -c 'from agentic_critic.harbor_docker import TerminalDockerEnvironment'
```

On **each GPU node**, check the training stack. The paths, commits and PyTorch
version below apply to the image built with `release-lock.json`.

```bash
python modal_launchers/patch_transformer_engine.py
python - <<'PY'
import json, subprocess, torch, ray, harbor, fla, zstandard
import megatron.core, radix_transfer_plugins.stashes.token_output
from agentic_critic.harbor_docker import TerminalDockerEnvironment
lock = json.load(open("release-lock.json"))
for path, key in [("/root/Megatron-LM", "megatron_commit"), ("/sgl-workspace/sglang", "sglang_commit")]:
    rev = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    assert rev == lock[key], (path, rev, lock[key])
assert torch.cuda.device_count() == 8, torch.cuda.device_count()
assert torch.__version__.split("+")[0] == "2.14.1", torch.__version__
print(torch.__version__, ray.__version__, torch.cuda.get_device_name(0))
PY
python -m examples.easyppo.terminus_full_detach --help >/dev/null
```

If any check fails, fix the image or mount on that host before starting Ray.
Run the remaining steps inside the indicated Ray containers.

#### 3. Prepare shared assets on the head

Run the next three blocks in the head container. For a prepared root,
set the paths and verify the existing files. Skip the downloads, conversion
and dataset generation. Local Docker needs no Modal credentials.

##### Set shared paths

Run from the repository root. Replace `/shared/easyppo` with a writable mount
visible at the same path on every GPU and CPU node.

```bash
export TB_ROOT="${TB_ROOT:-/shared/easyppo}"
export MODEL_DIR="$TB_ROOT/models" DATA_DIR="$TB_ROOT/data" RUN_DIR="$TB_ROOT/runs"
mkdir -p "$MODEL_DIR" "$DATA_DIR" "$RUN_DIR"
```

##### Prepare the base model

Run once in the Miles training image with the `hf` CLI and Megatron at
`/root/Megatron-LM`. `--prepare-model-only` downloads `Qwen/Qwen3.5-9B`
at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` on CPU, then uses
one GPU on one node for Megatron checkpoint conversion.

```bash
python -m examples.easyppo.terminus_full_detach --prepare-model-only --model-dir "$MODEL_DIR"
test -s "$MODEL_DIR/Qwen3.5-9B/config.json"
test -s "$MODEL_DIR/Qwen3.5-9B/model.safetensors.index.json"
grep -qx release "$MODEL_DIR/Qwen3.5-9B_torch_dist/latest_checkpointed_iteration.txt"
```

Both critic modes use these same artifacts. SGLang and the tokenizer load
`$MODEL_DIR/Qwen3.5-9B`. Fresh actor and critic runs initialize from
`$MODEL_DIR/Qwen3.5-9B_torch_dist`. Training saves their checkpoints separately
under `$RUN_DIR/<run-id>/checkpoints` and `$RUN_DIR/<run-id>/checkpoints_critic`.

##### Prepare the training and evaluation data

**Mandatory storage cleanup for Terminal Bench-only allocations.** Before
launching or resuming, inspect the shared data mount and confirm no active FCS
or FrontierSmith job uses it. Delete the obsolete prepared FCS/FrontierSmith
task directories (`$DATA_DIR/harbor/frontier-cs` and
`$DATA_DIR/harbor/frontiersmith`) and their obsolete generated JSONL/manifest
files. Do not prepare either dataset for Terminal Bench runs. Do not delete
the active AgentPick or TB2.1 task directories, model files, or checkpoints.
Use `du --inodes --max-depth=3 "$DATA_DIR"` to verify the reclaimed inode
count. If FCS training is needed again, regenerate its prepared data with the
FCS instructions above; do not delete the tracked Frontier-CS source checkout.

Prepare both datasets once on the shared mount, starting with a new
`$DATA_DIR/harbor/agentpick-csk4gby2` directory path.

```bash
python scripts/make_miles_agentpick_data.py --tasks-dir "$DATA_DIR/harbor"
python scripts/make_miles_terminal_data.py --dataset terminal-bench-2.1 \
  --tasks-dir "$DATA_DIR/harbor" --out "$DATA_DIR"
wc -l "$DATA_DIR/harbor/agentpick-csk4gby2/train.jsonl" "$DATA_DIR/tb21.eval.jsonl"
```

AgentPick prepares 542 csk4gby2 training rows. To rebuild, prepare both
datasets under a fresh task root and pass that root and its manifests to the
launcher. Each AgentPick task image
adds the Terminus tmux layer to its source Dockerfile. The manifest carries
the service entrypoint where present and the protected paths and commands.
Each row's `agentpick_workdir` (final Dockerfile `WORKDIR`, default `/app`)
selects `AgentPickVerifier`, which reads the fresh `/logs/verifier/reward.txt`.

The training agent and verifier run as root. The agent timeout is 2,400 s.
The verifier uses the task's validated timeout (default 600 s). A timeout in
its 60 s pre-grade setup (`rc == 124`) discards the training draw as an
unscored infrastructure failure. The agent follows the task network policy.
Verification allows public egress. Task configs record CPU, memory and disk
allocations. Modal enforces CPU and memory and supplies the sandbox disk.

The 89 rows in `tb21.eval.jsonl` point to tasks under
`$DATA_DIR/harbor/terminal-bench-2-1-tmux`. Each derived image adds tmux to the official task image or
Dockerfile and checks `tmux -V` at build time. Rerunning the TB2.1 command
reuses the prepared task tree and rewrites `tb21.eval.jsonl`.

#### 4. Join GPU and CPU nodes to one Ray cluster

Use a dedicated allocation. The launcher cleans old training processes in
its submission container even with external Ray. If all nodes are already
joined with the mounts and runtime above, proceed to step 5.

**Head only** on a new cluster, with the Jobs API bound to loopback:

```bash
unset RAY_ADDRESS
ray start --head --node-ip-address="$MASTER_ADDR" --port=6379 \
  --num-gpus=8 --include-dashboard=true --dashboard-host=127.0.0.1 \
  --dashboard-port=8265 --disable-usage-stats
```

**Each additional GPU node**, after the head reports ready. Set `WORKER_IP` to
that node's private address.

```bash
unset RAY_ADDRESS
ray start --address="$MASTER_ADDR:6379" --node-ip-address="$WORKER_IP" \
  --num-gpus=8 --disable-usage-stats
```

**Each CPU sandbox node**, using its own private IP and the number of vCPUs
allocated to Ray on that host (example for one node):

```bash
export CPU_IP=10.0.0.21 CPU_VCPUS=112
unset RAY_ADDRESS
ray start --address="$MASTER_ADDR:6379" --node-ip-address="$CPU_IP" \
  --num-gpus=0 --num-cpus="$CPU_VCPUS" --disable-usage-stats
```

#### 5. Check the cluster from the GPU head

List all expected CPU node IPs. For four GPU nodes, add the two extra worker
IPs to `gpu_ips` below. This checks shared assets on every node
and probes Compose bind mounts on each CPU node. Allow a first pull of
`busybox:1.36` or pre-stage it on the sandbox hosts.

```bash
export CPU_IPS="10.0.0.21 10.0.0.22"
export MILES_SCRIPT_EXTERNAL_RAY=1
unset RAY_ADDRESS
ray status --address="$MASTER_ADDR:6379"
python - <<'PY'
import json, os, subprocess, tempfile, uuid
from pathlib import Path
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray.init(address=os.environ["MASTER_ADDR"] + ":6379")
nodes = [n for n in ray.nodes() if n["Alive"]]
gpu_ips = {os.environ["MASTER_ADDR"], os.environ["WORKER_IP"]}
cpu_ips = set(os.environ["CPU_IPS"].split())
assert cpu_ips and gpu_ips.isdisjoint(cpu_ips)
assert {n["NodeManagerAddress"] for n in nodes} == gpu_ips | cpu_ips, nodes
for n in nodes:
    r = n["Resources"]
    if n["NodeManagerAddress"] in gpu_ips:
        assert r.get("GPU") == 8, r
    else:
        assert r.get("GPU", 0) == 0 and r["CPU"] > 12, r  # 8 train + 4 eval workers, plus HTTP actors

@ray.remote(max_retries=0)
def check(root, shared, model_dir, nonce, sandbox_host):
    model = Path(model_dir) / "Qwen3.5-9B"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    assert all((model / f).is_file() for f in set(index["weight_map"].values()))
    tracker = Path(str(model) + "_torch_dist") / "latest_checkpointed_iteration.txt"
    assert tracker.read_text().strip() == "release", tracker
    data = Path(root)
    for name, count in [("harbor/agentpick-csk4gby2/train.jsonl", 542), ("tb21.eval.jsonl", 89)]:
        rows = [json.loads(line) for line in (data / name).read_text().splitlines()]
        assert len(rows) == count, (name, len(rows))
        for row in rows:
            task = data / "harbor" / row["metadata"]["task_path"]
            assert (task / "task.toml").is_file() and (task / "environment").is_dir(), task
    assert (Path(shared) / "head").read_text() == nonce, shared
    ip = ray.util.get_node_ip_address()
    (Path(shared) / ip).write_text(nonce)
    if not sandbox_host:
        return ip
    from agentic_critic.harbor_docker import TerminalDockerEnvironment
    subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, check=True, timeout=20)
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        project = "tbcheck" + uuid.uuid4().hex[:12]
        spec = {"services": {"probe": {"image": "busybox:1.36",
                "volumes": [f"{task}:/task:ro", f"{tmp}:/out"],
                "command": ["sh", "-ec", "test -r /task/task.toml && echo ok > /out/check"]}}}
        path = Path(tmp) / "compose.json"
        path.write_text(json.dumps(spec))
        cmd = ["docker", "compose", "-p", project, "-f", str(path)]
        try:
            subprocess.run(cmd + ["run", "--rm", "probe"], check=True, timeout=180)
            assert (Path(tmp) / "check").read_text().strip() == "ok"
        finally:
            subprocess.run(cmd + ["down", "--remove-orphans"], check=True, timeout=45)
    return ip

with tempfile.TemporaryDirectory(dir=os.environ["RUN_DIR"]) as shared:
    nonce = uuid.uuid4().hex
    (Path(shared) / "head").write_text(nonce)
    refs = [check.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False))
            .remote(os.environ["DATA_DIR"], shared, os.environ["MODEL_DIR"], nonce,
                    n["NodeManagerAddress"] in cpu_ips) for n in nodes]
    ready = ray.get(refs, timeout=360)
    assert set(ready) == gpu_ips | cpu_ips, ready
    assert all((Path(shared) / ip).read_text() == nonce for ip in ready)
    print("Shared storage verified on", ready, "and Docker on", sorted(cpu_ips))
PY
export RAY_ADDRESS=http://127.0.0.1:8265
ray job list --address="$RAY_ADDRESS"
```

Expect every listed IP and eight GPUs per GPU node. Resolve any errors before
submission. A permanently broken node can discard every draw it receives.

#### 6. Submit and verify on the head

Submit from the GPU Ray head with the shared paths from step 3 and
`MILES_SCRIPT_EXTERNAL_RAY=1` and `RAY_ADDRESS` from step 5.
`--num-nodes` counts only GPU nodes. `--terminal-worker-placement cpu`
automatically pins Miles control actors to the head and selects only
0-GPU nodes for train and eval trial workers.

```bash
export NUM_NODES="${NUM_NODES:-2}" GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TB_DOCKER=(--terminal-environment docker --terminal-worker-placement cpu
           --async-max-concurrent-samples 192 --eval-trials-per-gpu 32)
TB_COMMON=(
  --tasks-dir "$DATA_DIR/harbor" --model-dir "$MODEL_DIR" --output-dir "$RUN_DIR"
  --prompt-data "$DATA_DIR/harbor/agentpick-csk4gby2/train.jsonl"
)
TB_PATHS=("${TB_COMMON[@]}" --eval-data "$DATA_DIR/tb21.eval.jsonl")
TB=("${TB_PATHS[@]}" --num-nodes "$NUM_NODES" --num-gpus-per-node "$GPUS_PER_NODE")
```

**Optional one-batch test.** This uses the normal training batch and
one evaluation task. It enables the actor immediately to exercise both
optimizers. It still consumes the full GPU allocation. Give each attempt
a fresh ID. Keep the small manifest until the Ray job finishes.

```bash
SMOKE_DIR=$(mktemp -d "$RUN_DIR/tbcheck-XXXXXXXX")
head -n 1 "$DATA_DIR/tb21.eval.jsonl" > "$SMOKE_DIR/eval.jsonl"
python -m examples.easyppo.terminus_full_detach "${TB_COMMON[@]}" \
  --eval-data "$SMOKE_DIR/eval.jsonl" --num-nodes "$NUM_NODES" --num-gpus-per-node "$GPUS_PER_NODE" \
  "${TB_DOCKER[@]}" --run-id "$(basename "$SMOKE_DIR")" \
  --num-rollout 1 --num-critic-only-steps 0 --save-interval 1 --no-async-save \
  2>&1 | tee "$SMOKE_DIR/launch.log"
grep -qx 0 "$SMOKE_DIR/checkpoints/latest_complete_ppo_checkpoint.txt"
```

The final check succeeds when the joint checkpoint tracker records step
zero. Check the test log for a completed train batch, actor and critic
updates and the final evaluation. A zero score alone does not verify
a working evaluator. Inspect `eval/tb21/terminal_infra_failures` too.

**Full run.** Wait for the test job to finish. Pick a fresh ID for a
new experiment. Reuse a production ID only to resume its checkpoint.

```bash
export RUN_ID=tb21-docker-2n-001
python -m examples.easyppo.terminus_full_detach "${TB[@]}" \
  "${TB_DOCKER[@]}" --run-id "$RUN_ID" \
  2>&1 | tee -a "$RUN_DIR/$RUN_ID.launch.log"
```

From a second head shell, use `docker exec -it tb-ray bash` and
`ray job list --address=http://127.0.0.1:8265` to identify the job.
Follow it with `ray job logs --address=http://127.0.0.1:8265 --follow JOB_ID`.
Check that `rollout/step` advances and critic updates appear. A fresh
full run starts with critic warmup. The first actor update is due at
rollout 30. In W&B, look for the run ID under `miles-terminus_ppo`.
Watch the infrastructure counters below. If they keep climbing with no
completed groups, check the affected node's Docker logs, networks and disk.
Before resubmitting, confirm the old Ray job has stopped. For this dedicated
cluster only, after all jobs finish, run `ray stop` on the CPU and GPU workers, then
on the head. Exit the containers and run `docker stop tb-ray` on each host.

**Local Docker setup.** `--terminal-environment docker` runs Harbor on the
selected Ray workers. The launcher sets `override_gpus=0` and applies
`pids_limit=1024` to the main task container. Use `--docker-pids-limit 0`
to omit that limit, `--terminal-memory-mb` to override task memory, and
repeat `--terminal-docker-compose PATH` to add Compose overlays in order.

- Configure host networking, limits and bind mounts on each sandbox host in [step 1](#1-prepare-the-hosts) and [step 2](#2-install-and-check-the-ray-runtime).
- For stronger user-space kernel isolation, install and register the gVisor OCI runtime on each selected Docker host. Confirm `runsc` appears in `docker info`, then pass `--docker-runtime runsc`. Its default systrap platform runs without `/dev/kvm`. [gVisor platforms](https://gvisor.dev/docs/user_guide/platforms/)

### Modal launch (remote Modal sandboxes)

Harbor runs the task containers on Modal. GPU nodes need no Docker daemon
for sandboxes. By default each GPU node hosts 32 training and 4 evaluation
workers that orchestrate remote trials. Allow 64 vCPU and 1 TiB RAM per GPU
node. The full-detach critic reads chronological history with gradients
detached at segment boundaries. The actor-summary critic reads the actor's
summarized context.

**Shared paths for the Python recipes.** Both recipes use the prepared Qwen
model, converted checkpoint, AgentPick manifest and TB2.1 manifest. For a
fresh root, follow the [shared asset preparation](#3-prepare-shared-assets-on-the-head).
Set these paths on the self-managed head or, for `--launch-modal`, on the
submitting client using the intended Volume mount path.

```bash
export TB_ROOT=/shared/easyppo
export MODEL_DIR="$TB_ROOT/models" DATA_DIR="$TB_ROOT/data" RUN_DIR="$TB_ROOT/runs"
TB_MODAL=(
  --num-gpus-per-node 8 --model-dir "$MODEL_DIR" --output-dir "$RUN_DIR"
  --tasks-dir "$DATA_DIR/harbor" --prompt-data "$DATA_DIR/harbor/agentpick-csk4gby2/train.jsonl"
  --eval-data "$DATA_DIR/tb21.eval.jsonl"
)
```

#### A. Self-managed GPU cluster

Install the Miles training runtime and `harbor[modal]==0.24.0` on each GPU node.
Make `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` available to Ray trial workers
on every node. Join the GPU nodes to the same Ray cluster. On the head, export
`MASTER_ADDR` with its worker-reachable address, `MILES_SCRIPT_EXTERNAL_RAY=1`
and `RAY_ADDRESS` with its Ray Jobs HTTP endpoint.

Run one command for the allocation and critic. Both recipes default to
`--terminal-environment modal`.

```bash
# 16 GPUs (2 × 8)
python -m examples.easyppo.terminus_full_detach "${TB_MODAL[@]}" --num-nodes 2 --run-id tb21-9b-full-detach
python -m examples.easyppo.terminus_actor_summary "${TB_MODAL[@]}" --num-nodes 2 --run-id tb21-9b-actor-summary

# 32 GPUs (4 × 8)
python -m examples.easyppo.terminus_full_detach "${TB_MODAL[@]}" --num-nodes 4 --run-id tb21-full-detach-4n
python -m examples.easyppo.terminus_actor_summary "${TB_MODAL[@]}" --num-nodes 4 --run-id tb21-actor-summary-4n
```

#### B. Modal-hosted GPU cluster

**Standalone launcher.** From an authenticated Modal client, select 2, 4 or 8
eight-GPU nodes and either `full_detach` or `actor-summary`. The launcher uses
the selected environment's W&B secret (`wandb-personal` by default).
`--action all` prepares the model and 542-task csk4gby2 AgentPick dataset,
validates the runtime, runs a sandbox preflight and submits training.

```bash
NODES=4 MODE=full_detach
uv run --no-sync modal run --env YOUR_MODAL_ENV -d -m modal_launchers.terminal \
  --nodes "$NODES" --mode "$MODE" --run-id "tb21-modal-${MODE}-${NODES}n" --action all
```

**Python recipe with a prepared Volume.** Use either recipe with
`--launch-modal`. On the submitting client, set `TB_ROOT` and `TB_MODAL` as
above using absolute paths under the Volume mount. The existing Volume must
contain the prepared model and datasets. Pass a Modal secret containing
`MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`, or export both variables on the
client and omit `--modal-sandbox-secret`.

```bash
python -m examples.easyppo.terminus_full_detach "${TB_MODAL[@]}" --num-nodes 2 \
  --launch-modal --modal-volume YOUR_PREPARED_VOLUME --modal-mount "$TB_ROOT" \
  --modal-sandbox-secret YOUR_SANDBOX_SECRET --run-id tb21-modal-recipe-full-detach-2n
```

Both hosted launchers request 64 vCPU and 1 TiB RAM per GPU node and register
64 CPUs with each Ray raylet. The driver commits background evaluation results
between checkpoint writes and at evaluation drain. Megatron checkpoint writers
and trial archive writers hold shared Volume locks through publication.
Commit and reload take the lock exclusively.

### Slurm launch and GPU architecture notes

Request exclusive GPU nodes (`--exclusive`). Even with external Ray, Miles
cleans old `sglang`, `miles` and `redis` processes on the submission node.
Use the same runtime, checkout and shared paths on every node. For offline
compute nodes, download the pinned HF model and generate AgentPick and TB2.1
on a connected host using the [step 3 paths](#3-prepare-shared-assets-on-the-head).
Run `--prepare-model-only` in a **one-GPU Slurm job** for Megatron conversion.
For offline conversion, keep the complete HF download at `$MODEL_DIR/Qwen3.5-9B`
and set `HF_HUB_OFFLINE=1` in that job. [HF offline mode](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)

The defaults target **191.5 GB B200** GPUs with `--gpu-arch blackwell`,
`NVTE_FLASH_ATTN_V4=1`, and 184,320 actor / 256,000 critic tokens per GPU.
On **H200 (141 GB) or H100 (80 GB)**, set `GPU_ARCH=hopper` in the template
to pass `--gpu-arch hopper` explicitly and select SGLang FA3. Leave
`NVTE_FLASH_ATTN_V4` unset in the runtime. Reduce `--max-tokens-per-gpu`
and `--critic-max-tokens-per-gpu` to fit memory, especially on H100. The
critic budget also caps accepted history length. For rollout memory pressure,
adjust `--async-max-concurrent-samples` and `--eval-trials-per-gpu`.

Save the template as `tb.sbatch` in the shared checkout. Export the step 3 paths
and a stable `RUN_ID`. Set the site's GPU partition and time limit. Submit one
example after preparing its Docker hosts or Modal credentials. Either critic
works with either sandbox.

```bash
# Local Docker with two dedicated CPU nodes, 16 GPUs, full_detach
CPU_NODES=2 sbatch -N2 tb.sbatch --terminal-environment docker --terminal-worker-placement cpu
# Modal sandboxes with Slurm GPUs, 32 GPUs, actor-summary
CPU_NODES=0 sbatch -N4 tb.sbatch --terminal-environment modal --critic-context-mode actor-summary
```

Use the site's private IPv4 hostname mapping and job-specific or site-assigned
ports. For Enroot/Pyxis, add `--container-image=...` and `--container-mounts=...`
to `step`. For Apptainer, set `runtime` to the site's `apptainer exec` command
with GPU support and shared mounts. Both Ray and the head submission run inside
that runtime. Set `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME` before submission
if the site requires a specific interface.

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --exclusive
#SBATCH --mem=0
set -euo pipefail
: "${MODEL_DIR:?}" "${DATA_DIR:?}" "${RUN_DIR:?}" "${RUN_ID:?}" "${CPU_NODES:?set expected CPU node count}"
mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
head=${hosts[0]}
export GPU_NODES=${#hosts[@]} GPU_ARCH=${GPU_ARCH:-blackwell}
MASTER_ADDR=$(getent ahostsv4 "$head" | awk 'NR == 1 {print $1}')
export MASTER_ADDR="${MASTER_ADDR:?no private IPv4 address for head}"
offset=$((SLURM_JOB_ID % 1000))
export RAY_PORT=$((6379 + offset)) DASHBOARD_PORT=$((8265 + offset))
unset RAY_ADDRESS
unset NVTE_FLASH_ATTN_V4
if [[ $GPU_ARCH == blackwell ]]; then export NVTE_FLASH_ATTN_V4=1; fi
cluster_dir=$(mktemp -d "$RUN_DIR/ray-$SLURM_JOB_ID.XXXXXX")
export HEAD_FILE="$cluster_dir/ray_head_addr.txt"
echo "CPU jobs for this allocation should read $HEAD_FILE"
step=(srun --ntasks-per-node=1 --cpu-bind=none)
runtime=()

workers=$((GPU_NODES - 1))
"${step[@]}" -N "$workers" -n "$workers" --exclude="$head" "${runtime[@]}" bash -eu -c '
  until [[ -s $HEAD_FILE ]]; do sleep 2; done
  ip=$(getent ahostsv4 "$SLURMD_NODENAME" | awk "NR == 1 {print \$1}")
  exec ray start --address="$MASTER_ADDR:$RAY_PORT" --node-ip-address="${ip:?}" \
    --num-gpus=8 --disable-usage-stats --block
' </dev/null &

"${step[@]}" -N1 -n1 -w "$head" "${runtime[@]}" bash -eu -s -- "$@" <<'HEAD'
ray start --head --node-ip-address="$MASTER_ADDR" --port="$RAY_PORT" --num-gpus=8 \
  --include-dashboard=true --dashboard-host=127.0.0.1 --dashboard-port="$DASHBOARD_PORT" --disable-usage-stats
printf '%s:%s\n' "$MASTER_ADDR" "$RAY_PORT" > "$HEAD_FILE.tmp"
mv "$HEAD_FILE.tmp" "$HEAD_FILE"
python - <<'PY'
import os, time, ray
ray.init(address=f"{os.environ['MASTER_ADDR']}:{os.environ['RAY_PORT']}")
expected = sorted([8] * int(os.environ["GPU_NODES"]) + [0] * int(os.environ["CPU_NODES"]))
for _ in range(300):
    actual = sorted(n["Resources"].get("GPU", 0) for n in ray.nodes() if n["Alive"])
    if actual == expected:
        break
    time.sleep(2)
else:
    raise SystemExit(f"Ray GPUs per live node: expected {expected}, found {actual}")
PY
export MILES_SCRIPT_EXTERNAL_RAY=1 RAY_ADDRESS="http://127.0.0.1:$DASHBOARD_PORT"
python -m examples.easyppo.terminus_full_detach --num-nodes "$GPU_NODES" --num-gpus-per-node 8 \
  --gpu-arch "$GPU_ARCH" --run-id "$RUN_ID" --model-dir "$MODEL_DIR" --output-dir "$RUN_DIR" \
  --tasks-dir "$DATA_DIR/harbor" --prompt-data "$DATA_DIR/harbor/agentpick-csk4gby2/train.jsonl" \
  --eval-data "$DATA_DIR/tb21.eval.jsonl" "$@"
HEAD
```

For **0-GPU nodes in a CPU partition**, co-allocate GPU and CPU components
with `sbatch [GPU options] : [CPU options] script`. Use the GPU component's
nodelist and launch the CPU step below in the background with `--het-group=1`
before the foreground head step. [Slurm heterogeneous jobs](https://slurm.schedmd.com/heterogeneous_jobs.html)

Alternatively, export the printed `HEAD_FILE` path in a separate CPU job on
the same network and shared mount. Use the matching CPU runtime and set CPUs
per task in the allocation. Keep the CPU job alive through training. The head
waits up to ten minutes for all requested nodes.

With `--terminal-worker-placement cpu`, only CPU sandbox nodes need Docker Engine
and Compose v2 access, so Slurm GPU nodes need no Docker daemon access.
If the CPU partition disallows Docker daemons, use `--terminal-environment modal`.
Mounting `/var/run/docker.sock` grants control of the host daemon, so mount it
only in trusted Ray worker containers on exclusive CPU nodes, never in task containers.
Use `--docker-runtime runsc` (gVisor) for untrusted task code and check each CPU
node's `default-address-pools`, inotify and conntrack limits, `ulimit -n`, and free disk space.
If Slurm kills the job at its wall-time limit, remove any Compose containers,
networks, and `/tmp` staging directories it left on each CPU host before resubmitting.

```bash
srun --ntasks-per-node=1 bash -eu -c '
  until [[ -s $HEAD_FILE ]]; do sleep 2; done
  unset RAY_ADDRESS
  exec ray start --address="$(cat "$HEAD_FILE")" --num-gpus=0 \
    --num-cpus="${SLURM_CPUS_PER_TASK:?}" --disable-usage-stats --block
'
```

After a wall-time limit, resubmit with the same `--run-id` and shared
`--output-dir` to resume automatically from the latest complete checkpoint.
The default `--save-interval 5` saves every five rollout batches.

### Resume and branching

Reuse the same run ID and output directory to continue an interrupted run.
For an older two-node `full_detach` run created with six trainer GPUs, pass
`--trainer-num-nodes 1 --trainer-gpus-per-node 6` to the recipe to retain
that topology. The separate `modal_launchers.terminal` entrypoint checks
the saved allocation in `modal_run.json` and rejects a changed split for the same run ID.

To branch from the critic-warmup checkpoint at step 29, use a fresh `--run-id`
such as `tb21-9b-full-detach-from-step29` so the new curve identifies its source.
Populate its `checkpoints` and `checkpoints_critic` directories with the step-29
actor, critic and rollout state. In the new copy, set both model trackers
(`latest_checkpointed_iteration.txt`) and the actor directory’s
`latest_complete_ppo_checkpoint.txt` to `29`. Use the new ID as
`WANDB_RUN_ID` (the Modal launcher sets it from `--run-id`). Verify that the
new W&B curve shows the first resumed training rollout at `rollout/step = 30`.

### Resource planning

**GPU allocation.** The node count and critic context determine the default
split. Actor and critic share the trainer GPUs. Trainer TP defaults
to 2 with sequence parallelism. Rollout and evaluation use one GPU per engine.

| GPU allocation | Critic context | Trainer (nodes × GPUs) | Training rollout | Dedicated eval |
|---|---|---|---:|---:|
| 2 × 8 (16 GPUs) | `full_detach` (full history) | 8 (1 × 8), TP2 × DP4 | 6 | 2 |
| 2 × 8 (16 GPUs) | `actor-summary` | 6 (1 × 6), TP2 × DP3 | 8 | 2 |
| 4 × 8 (32 GPUs) | `full_detach` (full history) | 16 (2 × 8), TP2 × DP8 | 12 | 4 |
| 4 × 8 (32 GPUs) | `actor-summary` | 12 (2 × 6), TP2 × DP6 | 16 | 4 |

Set trainer capacity with `--trainer-num-nodes`, `--trainer-gpus-per-node`
and `--tensor-model-parallel-size`. Reserve evaluation GPUs with `--eval-num-gpus`.

**TB2.1 evaluation timeouts.** For tasks with an agent timeout in `task.toml`,
[Harbor evaluation](agentic_critic/harbor_terminal.py) uses 5,400 seconds
(90 minutes) per attempt on both Docker and Modal. A shorter caller cap
still applies. Tasks without a timeout keep Harbor's default behavior.
Setup, verification and cleanup can extend the total trial duration.

**Sandbox concurrency and host sizing.** Set the cluster-wide training cap with
`--async-max-concurrent-samples`. Training admits whole groups of 12.
`--eval-trials-per-gpu` limits concurrent trials and SGLang requests per eval
GPU. Each evaluation has 89 tasks × 3 repeats = **267 trials**. With four eval
GPUs, `--eval-trials-per-gpu 68` provides 272 slots and fits all 267 trials
in one wave. A cap of 100 provides 400 slots with the same peak of 267 active
evaluation containers. Size for training and evaluation running together.

| GPU allocation | Sandbox placement | CPU capacity and example node splits | Training cap (active) | Eval cap per GPU × GPUs (active) | Combined concurrency |
|---|---|---|---:|---:|---:|
| 16 GPUs (2 × 8) | Local Docker, dedicated CPU (baseline) | 200–300 vCPU total (2 × 128 or 3 × 96) | 192–240 | 32–40 × 2 (64–80) | 256–320 |
| 16 GPUs (2 × 8) | Local Docker, dedicated CPU (full throughput) | 512–640 vCPU total (4 × 128 or 4 × 160) | 600 | 100 × 2 (200) | 800 |
| 32 GPUs (4 × 8) | Local Docker, dedicated CPU (baseline) | 512–640 vCPU total (4 × 128, 5 × 128 or 4 × 160) | 480–600 | 68 × 4 (267, one wave) | ~747–867 |
| 32 GPUs (4 × 8) | Local Docker, dedicated CPU (full throughput) | 768–1,024+ vCPU total (6–8 × 128 or 4–6 × 192) | 960–1,200 | 68–100 × 4 (267) | ~1,227–1,467 |
| 8 GPUs (1 × 8) | Local Docker on GPU host (development only) | 128 vCPU / 1 TiB RAM / 1–2 TB NVMe | 64 (60) | 16 × 1 (16) | 80 slots (76 active) |
| 16 GPUs (2 × 8) | Modal, remote sandboxes | 64 vCPU / 1 TiB RAM per GPU node for orchestration | 600 | 100 × 2 (200) | 800 |
| 32 GPUs (4 × 8) | Modal, remote sandboxes | 64 vCPU / 1 TiB RAM per GPU node for orchestration | 600 (1,200 with 1,500+ sandbox quota) | 100 × 4 (267) | 867 active (1,467 at 1,200 train) |

For dedicated Docker nodes, 200–300 vCPU is a starting allocation for 16 GPUs.
At 32 GPUs this leaves the 12–16 rollout GPUs underfed. Start at 512 vCPU and
plan for 768–1,024+ vCPU for full throughput. Use 96–192 vCPU and 512 GiB–1 TiB
RAM per CPU node. Reserve at least 12–16 vCPU per node for Ray workers, HTTP
actors and the Docker daemon. Budget roughly 1.0–1.5 concurrent containers per
remaining vCPU, 2–3 GiB RAM per active container and about 2 TB of local NVMe
per node for the layers of 631 task images (542 AgentPick + 89 TB2.1) and
`/tmp` staging. Start at the lower caps for compile- and test-heavy tasks.
Raise caps as measured CPU, memory and disk I/O allow during evaluation.

The dedicated CPU rows use explicit caps. Docker defaults to 64 training
slots per GPU node and 16 trials per eval GPU. For development on one GPU
host, `--terminal-worker-placement gpu` (the default) requires the same
socket, mounts and Docker setup on that host. Sandboxes share CPU, memory
and disk I/O with critic optimizer offload, SGLang and checkpoint writes.

Each persistent trial worker reserves one Ray CPU and can own multiple trials.
Docker defaults to 8 training and 4 eval workers per selected node, Modal to
32 and 4. Set these with `--terminal-train-workers-per-node` and
`--terminal-eval-workers-per-node`. `--terminal-worker-max-concurrency` caps
concurrent calls per worker within its role. Use `--terminal-worker-placement all`
to include every node advertising CPU.

### Training defaults and diagnostics

Set `--max-tokens-per-gpu` for actor packs and `--critic-max-tokens-per-gpu`
for critic packs and the chronological history limit.

| Setting | Default |
|---|---|
| Async rollout | 32 prompts × 12 trajectories per batch. The finished-group buffer holds five batches (`--async-data-buffer-capacity-factor 5`). Admission covers retries, generation, finished groups and training. It starts at 64 groups (`--async-initial-active-groups`) and grows by each drained batch’s group count up to 160 (`--async-max-active-groups`). Training releases those slots after weight publication, or after training when no update is due. Each training rollout engine serves up to 512 requests. HTTP POST actors are pinned per live Ray node, including CPU sandbox nodes (disable with `--no-use-distributed-post`). Weight publication uses `in_place`. Each training prompt group shares its own radix cache namespace. Maximum weight staleness is 5 updates. |
| Generation | Terminus-2 XML, up to 250 turns, 32,768 context tokens, up to 8,192 new tokens per action. Incremental tmux observations collapse repeated command and heredoc echo, keeping the closing line and any pending input visible. The episode budget is 102,400 generated tokens including summaries. Training warns when the remaining budget reaches or falls below 24,576 and 8,192 tokens. Other turns after the first warning show a one-line status. Evaluation omits budget notices. |
| Compaction | At 24,576 context tokens, request a plain-text handoff covering key findings, modified files, commands and results, unresolved issues and next steps. Allow up to 6,144 new tokens including thinking. Resume with the original task, visible summary and, when available, the tails of the last visible action and observation (up to 2,000 and 4,000 characters, shortened to fit). See the summary format and failure handling below. Completion confirmations skip budget notices and defer compaction if at least 1,024 context tokens remain for the reply. |
| Updates | 150 batches, first 30 critic-only. Eight critic updates of 48 trajectories each for a full batch (LR 5e-6, value clip 0.2, value loss coefficient 0.5). One actor update per subsequent batch (LR 2e-6, no warmup). |
| Critic resources | The critic inherits optimizer CPU offload by default. Pass `--no-critic-optimizer-cpu-offload` to keep its optimizer on GPU. On B200, the full-detach critic uses two-pass FA4 for detached attention gradients. `--balance-by-flops` distributes episodes by estimated compute. |
| Critic weighting | Inverse prompt return STD with floor `1 / (2 * sqrt(n))` for binary rewards in {0, 1}. The configured group size n = 12 gives 0.1443375673, including for partial groups. |
| Actor loss | Give each prompt equal weight in advantage normalization and actor loss reduction (`--normalize-advantages --ppo-prompt-mean`). Score centering with PPO advantages, sampled rollout log probabilities, top-32 candidates and TIS clipped at 2. Fused log probabilities with in-place backward. W&B logs actor entropy as `train/entropy_loss` with entropy coefficient 0. |
| Memory and kernels | Per-GPU input budgets are 184,320 tokens per actor microbatch and 256,000 per critic microbatch. At TP2 with sequence parallelism, full-size fused score-centering actor packs and GDN critic packs require full, uniform activation recomputation one layer at a time on 191.5 GB B200s (`--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`). SGLang uses a 0.92 static memory fraction, Triton dense attention on Blackwell and FA3 with `--gpu-arch hopper`. Trainer linear attention uses FLA. |
| Evaluation and checkpoints | Evaluate the base model before training, then every 10 batches and at the final batch on 89 tasks × 3 trials (temperature 1.0, top-p 1.0, top-k -1, inherited from training). The default 150 batches have periodic evaluations at zero-based rollout IDs 009, 019, 029, 039, 049, 059, 069, 079, 089, 099, 109, 119, 129, 139 and 149. If two evaluations are pending, wait for the oldest. Save every 5 batches and at the final batch. Background checkpoint writing is enabled by default (`--async-save --use-persistent-ckpt-worker`; pass `--no-async-save` to write synchronously). Evaluation-snapshot saves with a commit hook and the final save are synchronous. Keep the latest three complete actor, critic and rollout checkpoint sets plus the last critic-only checkpoint (step 29 by default). |

**Terminus compaction.** The [handoff and resume prompts](agentic_critic/harbor_terminus.py)
request one nonempty `<summary>...</summary>` block with free-form text. The
harness checks the wrapper and rejects nested terminal protocol tags, extra
text outside the block and truncated summaries. The content is not graded.
Only the body goes into the new actor context, followed by
available action and observation tails and a reminder to resume XML actions.
Training and evaluation allow up to five attempts per compaction, all from
the same prompt. The trajectory retains only the first valid summary or the
last failed attempt and records the attempt count. After five format failures,
training ends with `SummaryFormatError` and zero reward for every segment.
Evaluation keeps recent turns and retains verifier scoring. A length stop
at the episode token budget ends the episode immediately.
W&B reports `summary_format_error/{count,ratio}` under `rollout/` and
`eval/tb21/` for episodes that exhausted the summary attempts at least once. The denominator
includes all episodes reporting this flag, even if no compaction occurred.

Both critic modes drop draws whose complete chronological history exceeds the
critic token budget, including on resume. Modal and Docker retry transient sandbox
startup failures once. Training discards draws with trial infrastructure
failures. After filtering out stale groups, the collector samples 32 completed
groups uniformly at random without replacement from those with at least 6
surviving draws each (`--async-data-buffer-selection random`).
Each optimizer step uses its actual trajectory count. The critic uses fewer steps if eight would leave a
data-parallel rank empty. A batch
smaller than the DP rank count is skipped. Each rank must fit the same number
of nonempty microbatches within its token budget. Evaluation counts
infrastructure failures as zero in mean reward and pass@k. Model decode
errors, authentication failures and explicit cancellation propagate.

A missing local task mount, denied Docker socket, or failed Compose exec
before the guest shell starts affects only the current draw. Check
`terminal_infra_failure_type` and `terminal_abort_reason` in its metadata.
Commands that reached the guest retain their normal exit status. The worker
waits for cleanup before releasing Compose overlays. Final Compose down
has a 30-second timeout per attempt and one retry. Check Docker access on
each worker before launch, since a broken host can keep discarding draws.

At rollout metrics collection, W&B reports cumulative history drops in
`critic_overlength/dropped` and interval drops in
`rollout/fully_async/critic_overlength_dropped`. Training infrastructure
failures have cumulative counts in `infra/failed_draws` and
`infra/by_type/<exception>`. Counts by exception type appear under
`rollout/fully_async/terminal_infra_failures` per interval and
`eval/tb21/terminal_infra_failures` per evaluation.

W&B reports `episode_turns/mean` under `rollout/` and `eval/tb21/` for Terminus.
It averages Harbor's turn counter once per episode with a recorded count, including
episodes that hit the turn limit. Summary calls and retries add no extra turns.

W&B reports `episode_token_limit/{count,ratio}` and `turn_limit/{count,ratio}` under `rollout/` and `eval/tb21/`. Each episode with a recorded exit status counts once, including across compaction. Each pass@k averages prompts with at least k observed draws. At each training dequeue, `rollout/fully_async/queue_reward_sum_at_get` sums episode rewards across all groups left after staleness filtering, including the batch being taken.

**Trial diagnostics.** Terminus launchers stage each trial under node-local
`/tmp` and hand only completed or torn-down trial directories to one archive
writer per node and role. Writers publish immutable `archives/train` and
`archives/eval` tar.zst shards (128 trial roots or 30 seconds, zstd level 1),
then remove the staged files. Unreadable container logs are skipped with
a warning and the affected trial directory stays on the host. Backpressure bounds the staging queue. Writers
flush at graceful shutdown or evaluation completion. Top-32 score-centering
candidates stay in training `Sample` objects and rollout checkpoint state.
Diagnostic NPZ files omit them. A hard kill can lose unflushed trial logs.
Archive or remove obsolete historical trial trees after verifying they are
no longer used.

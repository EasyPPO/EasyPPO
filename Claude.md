# Qwen3.5-9B PPO

**Current runs use Terminal Bench only.** For two GPU nodes with local sandboxes,
start with the [local Docker E2E launch](#local-docker-e2e-launch).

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

### Local Docker E2E launch

Use this path for Qwen3.5-9B, AgentPick and TB2.1 on two dedicated Linux
x86-64 hosts with eight B200s each. Both run a training container and local
Harbor sandboxes. The first host is the Ray head. The second is the worker.
Run the numbered steps in order. Keep one Bash session per container.
The full-detach example uses the [two-node allocation](#resource-planning).
Keep both nodes on the same revision and give the head and worker distinct
private IPs. Existing managed Ray users can start at step 3 if the runtime,
mounts and worker credentials already match.

#### 1. Prepare both hosts

Start with NVIDIA drivers, NVIDIA Container Toolkit, Docker Engine with
Buildx and Compose v2, Python 3, Git and a shared writable filesystem.
Use a private interconnect allowing Ray and NCCL traffic between the two
hosts. Run from the same EasyPPO `miles` checkout on each host, including
any uncommitted changes. For a fresh checkout see [Environment](README.md#1-environment).
Use a local checkout outside `/tmp` on each node. Replace the example IPs and mount below.
Choose a fresh Terminal Bench root or reuse already verified assets.

```bash
set -eo pipefail
export TB_ROOT=/shared/easyppo
export MASTER_ADDR=10.0.0.10
export WORKER_IP=10.0.0.11
test -d "$TB_ROOT" && test -w "$TB_ROOT" || exit 1
git rev-parse HEAD
git status --short
docker info
docker compose version
docker buildx version
df -h "$TB_ROOT" /tmp "$(docker info --format '{{.DockerRootDir}}')"
df -i "$TB_ROOT" /tmp
```

Check [sandbox capacity and Docker setup](#resource-planning) before
allocating GPUs. For the default two-node run, allow at least 80 simultaneous
Compose projects per host plus headroom. If a new host needs more networks,
one example Docker daemon setting is
`"default-address-pools": [{"base":"10.240.0.0/16","size":24}]`.
Use a site-approved unused range. Merge it into the existing daemon config
and schedule any required daemon restart before running jobs. Never restart
a shared daemon for this check. Stop here on a socket permission error.

Build the CUDA 13 image on each host or distribute a single build through
your registry. The build driver reads `release-lock.json`. With an existing
matching [Miles runtime](examples/easyppo/USAGE.md#installation), set
`IMAGE` to that image and skip the build.

```bash
python3 -m venv "$HOME/.venvs/tb-image"
"$HOME/.venvs/tb-image/bin/python" -m pip install typer
"$HOME/.venvs/tb-image/bin/python" docker/build.py \
  --variant cu13-x86 --image-tag custom --custom-tag tb-local --output type=docker
export IMAGE=radixark/miles:tb-local
```

Run the following on **both hosts**. The host daemon resolves task paths and
the worker's `/tmp/easyppo-trial-*` directories by absolute name. This example
shares host `/tmp` and gives the trusted training container control of the
host Docker daemon. Use dedicated machines. Keep the socket out of task
containers. Supply `WANDB_API_KEY` through your environment on both hosts
before container startup if you want W&B. The launcher skips W&B without it.
The example assumes `tb-ray` is unused on both hosts.

```bash
docker run -d --rm --name tb-ray --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --mount "type=bind,src=$PWD,dst=/workspace/EasyPPO" \
  --mount "type=bind,src=$TB_ROOT,dst=$TB_ROOT" \
  --mount type=bind,src=/tmp,dst=/tmp \
  --mount type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock \
  -e TB_ROOT -e MASTER_ADDR -e WORKER_IP -e HF_TOKEN \
  -e WANDB_API_KEY -e WANDB_ENTITY -e WANDB_BASE_URL -e MILES_WANDB_KEY_FROM_ENV=1 \
  -e PYTHONUNBUFFERED=1 -e NVTE_FLASH_ATTN_V4=1 \
  -e PYTHONPATH=/workspace/EasyPPO:/root/Megatron-LM \
  -w /workspace/EasyPPO --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
docker exec -it tb-ray bash
```

#### 2. Install and check the runtime inside both containers

```bash
set -eo pipefail
cd /workspace/EasyPPO
if ! docker compose version >/dev/null 2>&1; then
  apt-get update
  DEBIAN_FRONTEND=noninteractive apt-get install -y docker.io docker-compose-v2
fi
docker info >/dev/null
docker compose version
python -m pip install -e '.[agentic,terminal]' pyarrow typed-argument-parser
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
All following commands run inside the training containers.

#### 3. Prepare shared assets on the head

Run the next three blocks in the head container. For a prepared root,
set the paths and verify the existing files. Skip the downloads, conversion
and dataset generation. Local Docker needs no Modal credentials.

##### Set shared paths

Run from the repository root. Replace `/shared/easyppo` with a writable mount
visible at the same path on the GPU nodes and any dedicated CPU trial workers.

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

For Modal sandboxes, install `harbor[modal]==0.24.0` and configure Modal
credentials on the trial workers. Prepare
both datasets once on the shared mount, starting with a new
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

#### 4. Join the two Ray nodes

Use a dedicated allocation. The launcher cleans old training processes
in its submission container even with external Ray. For an existing
two-node Ray cluster with the same environment, skip the two `ray start`
commands and use its head address and Jobs endpoint below. This path
requires no SSH between containers.

**Head only** on a new cluster, with the Jobs API bound to loopback:

```bash
unset RAY_ADDRESS
ray start --head --node-ip-address="$MASTER_ADDR" --port=6379 \
  --num-gpus=8 --include-dashboard=true --dashboard-host=127.0.0.1 \
  --dashboard-port=8265 --disable-usage-stats
```

**Worker only**, after the head reports ready:

```bash
unset RAY_ADDRESS
ray start --address="$MASTER_ADDR:6379" --node-ip-address="$WORKER_IP" \
  --num-gpus=8 --disable-usage-stats
```

#### 5. Check both workers from the head

Run the remaining steps on the head. These checks assume only the two GPU
hosts are attached. Each Ray task checks all manifest paths, then uses
Compose to read a real task file and write a receipt to local staging.
Allow a first pull of `busybox:1.36` or pre-stage it on both daemons.

```bash
export MILES_SCRIPT_EXTERNAL_RAY=1
export RAY_ADDRESS=http://127.0.0.1:8265
ray status --address="$MASTER_ADDR:6379"
ray job list --address="$RAY_ADDRESS"
python - <<'PY'
import json, os, subprocess, tempfile, uuid
from pathlib import Path
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray.init(address=os.environ["MASTER_ADDR"] + ":6379")
nodes = [n for n in ray.nodes() if n["Alive"]]
ips = {os.environ["MASTER_ADDR"], os.environ["WORKER_IP"]}
assert len(nodes) == 2 and {n["NodeManagerAddress"] for n in nodes} == ips, nodes
for n in nodes:
    r = n["Resources"]
    assert r.get("GPU") == 8 and r["CPU"] >= 20, r

@ray.remote(max_retries=0)
def check(root, shared, model_dir, nonce):
    from agentic_critic.harbor_docker import TerminalDockerEnvironment
    subprocess.run(["docker", "info"], stdout=subprocess.DEVNULL, check=True, timeout=20)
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
    (Path(shared) / ip).write_text(nonce)
    return ip

with tempfile.TemporaryDirectory(dir=os.environ["RUN_DIR"]) as shared:
    nonce = uuid.uuid4().hex
    (Path(shared) / "head").write_text(nonce)
    refs = [check.options(scheduling_strategy=NodeAffinitySchedulingStrategy(n["NodeID"], soft=False))
            .remote(os.environ["DATA_DIR"], shared, os.environ["MODEL_DIR"], nonce) for n in nodes]
    ready = ray.get(refs, timeout=360)
    assert set(ready) == ips, ready
    assert all((Path(shared) / ip).read_text() == nonce for ip in ips)
    print("Shared storage and Docker checks passed on", ready)
PY
```

Expect both IPs and 16 GPUs in total. Resolve any errors before
submission. A permanently broken node can discard every draw it receives.

#### 6. Submit and verify on the head

Use the same Bash session as step 3. Set the allocation and paths once.
If reconnecting, re-export the shared paths and the two variables from step 5.

```bash
export NUM_NODES="${NUM_NODES:-2}" GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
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
  --terminal-environment docker --run-id "$(basename "$SMOKE_DIR")" \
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
  --terminal-environment docker --run-id "$RUN_ID" \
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
cluster only, after all jobs finish, run `ray stop` on the worker and then
the head. Exit both shells and run `docker stop tb-ray` on each host.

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

**Sandbox concurrency and host sizing.** Trial worker placement determines where Docker runs.

- **Modal (default)** places lightweight trial workers on the GPU nodes. They orchestrate sandboxes running remotely in the Modal cloud.
- **Local Docker with `--terminal-worker-placement gpu` (default)** load-balances trials across all GPU nodes, including trainer nodes. Each worker starts containers on its own host.
- **Local Docker with `--terminal-worker-placement cpu`** runs containers exclusively on dedicated Ray nodes advertising zero GPUs. GPU nodes stay free of trial containers.

`--async-max-concurrent-samples` sets the cluster-wide training cap. Docker defaults
to 64 × the number of GPU nodes. Modal defaults to 600. `--eval-trials-per-gpu`
sets both the in-flight trial cap and the SGLang request limit per eval GPU.
The combined cap sizes hosts for overlapping training and evaluation. Training
admits whole groups of 12, so the table also shows how many draws fit.

| GPU nodes | Sandbox placement | Hardware per host | Training cap (active) | Eval cap (per GPU × GPUs) | Combined cap |
|---|---|---|---:|---:|---:|
| 2 × 8 | Modal, remote | 64 vCPU / 1 TiB per GPU node | 600 | 100 × 2 | 800 |
| 4 × 8 | Modal, remote | 64 vCPU / 1 TiB per GPU node | 600 | 100 × 4 | 1,000 |
| 2 × 8 | Docker on GPU nodes, defaults | 128 vCPU / 1 TiB / 1–2 TB NVMe | 128 (120) | 16 × 2 | 160 (80/node) |
| 4 × 8 | Docker on GPU nodes, defaults | 128 vCPU / 1 TiB / 1–2 TB NVMe | 256 (252) | 16 × 4 | 320 (80/node) |
| 2 × 8 | Docker on GPU nodes, explicit caps | 256 vCPU / 2 TiB / 1–2 TB NVMe | 256 (252) | 32 × 2 | 320 (160/node) |
| 4 × 8 | Docker on GPU nodes, explicit caps | 256 vCPU / 2 TiB / 1–2 TB NVMe | 512 (504) | 32 × 4 | 640 (160/node) |
| 2 × 8 | Docker on dedicated CPU nodes, explicit caps | 4–6 CPU nodes, each with 128–192 vCPU / 512 GiB–1 TiB / 2 TB NVMe | 600 | 100 × 2 | 800 |

On four nodes the Modal defaults fit a 1,000-sandbox quota. With quota for 1,600
concurrent sandboxes, the recipe can use `--async-max-concurrent-samples 1200`
and keep 400 eval slots.

Size each Docker host's image cache for roughly 631 task images and their
layers (542 AgentPick + 89 TB2.1). Actual concurrency depends on task CPU,
memory and disk usage. Each persistent trial worker reserves one Ray CPU and
can own multiple trials. Modal defaults to 32 training and 4 eval workers per
selected node. Docker defaults to 8 and 4. Set these with
`--terminal-train-workers-per-node` and `--terminal-eval-workers-per-node`.
`--terminal-worker-max-concurrency` caps concurrent calls per worker within
its role. Use `--terminal-worker-placement all` to include every node advertising CPU.

**Local Docker setup.** `--terminal-environment docker` runs Harbor on the
selected Ray workers. The launcher sets `override_gpus=0` and applies
`pids_limit=1024` to the main task container. Use `--docker-pids-limit 0`
to omit that limit, `--terminal-memory-mb` to override task memory, and
repeat `--terminal-docker-compose PATH` to add Compose overlays in order.

- On each selected worker, run `docker info` and `docker compose version` as the Ray user. If Ray runs in Docker with the host daemon, give the Ray container access to the daemon socket and bind-mount the task and trial paths (including the node-local `/tmp` staging paths) at identical absolute paths. Docker resolves bind mounts on the daemon host. [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/)
- Size `default-address-pools` in `/etc/docker/daemon.json` for peak simultaneous Compose networks per host plus headroom. The defaults allow roughly 30 networks. Select subnets that avoid host and cluster routes. Check inotify watches and instances, conntrack capacity, and file descriptor limits (`ulimit -n`) for the planned concurrency. [Docker subnet allocation](https://docs.docker.com/engine/network/#subnet-allocation)
- For stronger user-space kernel isolation, install and register the gVisor OCI runtime on each selected Docker host. Confirm `runsc` appears in `docker info`, then pass `--docker-runtime runsc`. Its default systrap platform runs without `/dev/kvm`. [gVisor platforms](https://gvisor.dev/docs/user_guide/platforms/)

| Setting | Default |
|---|---|
| Async rollout | 32 prompts × 12 trajectories per batch. The finished-group buffer holds six batches (192 groups). Each training rollout engine serves up to 512 requests. Ray actors handle HTTP POSTs by default (disable with `--no-use-distributed-post`). Weight publication uses `in_place`. Each training prompt group shares its own radix cache namespace. Maximum weight staleness is 5 updates. |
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
Each compaction makes one summary attempt. In training, a malformed summary
immediately ends the episode with `SummaryFormatError`. All segments receive
zero reward, including segments before an earlier successful compaction.
The failed summary tokens remain in the training loss. Regular terminal
actions keep their existing XML recovery rules. Evaluation falls back
to recent turns and retains verifier scoring. Exhausting the episode token
budget during generation takes precedence over a summary length error.
W&B reports `summary_format_error/{count,ratio}` under `rollout/` and
`eval/tb21/` for episodes with at least one bad summary. The denominator
includes all episodes reporting this flag, even if no compaction occurred.

Both critic modes drop draws whose complete chronological history exceeds the
critic token budget, including on resume. Modal and Docker retry transient sandbox
startup failures once. Training discards draws with trial infrastructure
failures. Among completed groups with at least 6 surviving draws each, the
collector selects the 32 submitted earliest (`--async-data-buffer-selection submit_fifo`).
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

### Other launch options and resume

Choose the command for the desired critic.
The full-detach critic reads chronological history with gradients detached at
segment boundaries. The actor-summary critic reads the actor's summarized context.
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

Define the path and allocation arrays in [step 6](#6-submit-and-verify-on-the-head) before running these alternatives.

```bash
python -m examples.easyppo.terminus_full_detach "${TB[@]}" --run-id tb21-9b-full-detach
```

```bash
python -m examples.easyppo.terminus_actor_summary "${TB[@]}" --run-id tb21-9b-actor-summary
```

For four 8-GPU nodes, pass `--num-nodes 4` to either recipe.

```bash
python -m examples.easyppo.terminus_full_detach "${TB_PATHS[@]}" --num-nodes 4 --run-id tb21-full-detach-4n
```

To provision the same layout with the standalone Modal launcher, use its `--nodes`
option (2, 4 or 8). Select `--mode actor-summary` for the other critic.

```bash
uv run --no-sync modal run --env YOUR_MODAL_ENV -d -m modal_launchers.terminal \
  --nodes 4 --run-id tb21-modal-full-detach-4n --action all
```

These commands use Modal sandboxes. For local Docker on the GPU nodes,
follow the [local Docker launch](#local-docker-e2e-launch).

For dedicated CPU workers, join the CPU nodes to the same Ray cluster with
zero advertised GPUs. Install the worker dependencies and mount the shared
paths on every node. Run from the existing Ray head and count only GPU nodes
in `--num-nodes`. This example selects gVisor and the 800-trial sizing target.

```bash
MILES_SCRIPT_EXTERNAL_RAY=1 python -m examples.easyppo.terminus_full_detach "${TB[@]}" \
  --terminal-environment docker --terminal-worker-placement cpu --docker-runtime runsc \
  --async-max-concurrent-samples 600 --eval-trials-per-gpu 100 --run-id tb21-docker-cpu
```

Set `--max-tokens-per-gpu` for actor packs and `--critic-max-tokens-per-gpu`
for critic packs and the chronological history limit.

To provision B200 nodes through either Python recipe, pass `--launch-modal`
with `--modal-volume NAME --modal-mount "$TB_ROOT"`. Use `--num-nodes` to select the cluster size.
Use the existing volume containing the prepared model and both datasets.
The driver commits background evaluation results between checkpoint writes and at evaluation drain.
Megatron checkpoint writers and trial archive writers hold shared volume locks through publication.
Modal takes exclusive access for commit/reload.
Pass `--modal-sandbox-secret NAME` with `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`
for Harbor, or export those two variables before launch. The launcher requests
64 CPUs and 1 TiB RAM per node and registers 64 CPUs with each Ray raylet.

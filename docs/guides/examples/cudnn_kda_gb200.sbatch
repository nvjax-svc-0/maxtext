#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --job-name=kda-gb200-smoke

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || -z ${SLURM_JOB_NUM_NODES:-} ]]; then
  echo "Submit from the MaxText root with: sbatch --account=ACCOUNT --partition=gb200 $0 SHARED_DIR [MODEL_CONFIG_JSON]" >&2
  exit 2
fi

maxtext_dir=$(realpath "$SLURM_SUBMIT_DIR")
shared_dir=$(realpath "$1")
config_path=${2:-"$maxtext_dir/docs/guides/examples/cudnn_kda_gb200.json"}
if [[ ! -f $maxtext_dir/src/maxtext/configs/base.yml ]]; then
  echo "Submit from the MaxText root; $maxtext_dir has no src/maxtext/configs/base.yml" >&2
  exit 2
fi
if [[ ! -f $config_path || ! -r $config_path ]]; then
  echo "Cannot read model config: $config_path" >&2
  exit 2
fi

job_name="job-$SLURM_JOB_ID"
run_dir="/workspace/kda/$job_name"
mkdir "$shared_dir/$job_name"
cp -- "$config_path" "$shared_dir/$job_name/model-config.json"

container_mounts="$maxtext_dir:/workspace/maxtext:ro,$shared_dir:/workspace/kda"
frontend_runtime="$run_dir/frontend"
if [[ -n ${KDA_FRONTEND_DIR:-} ]]; then
  frontend_dir=$(realpath "$KDA_FRONTEND_DIR")
  if [[ ! -r $frontend_dir/cudnn/linear_attention/jax_api.py ]]; then
    echo "KDA_FRONTEND_DIR must contain a readable Frontend installation: $frontend_dir" >&2
    exit 2
  fi
  container_mounts+=",$frontend_dir:/workspace/frontend:ro"
  frontend_runtime=/workspace/frontend
fi

JAX_COORDINATOR_IP=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
JAX_COORDINATOR_PORT=$((40000 + SLURM_JOB_ID % 10000))
NNODES=$SLURM_JOB_NUM_NODES
export JAX_COORDINATOR_IP JAX_COORDINATOR_PORT NNODES

container_options=(
  --mpi=none
  --kill-on-bad-exit=1
  --container-image='nvcr.io#nvidia/jax@sha256:e370a80f0b5cfa0e0b157ac8ac7554b7daff6473aabe946e0c386e09d5c75c8a'
  --container-mounts="$container_mounts"
  --container-workdir=/workspace/maxtext
  --no-container-entrypoint
)

if [[ -z ${KDA_FRONTEND_DIR:-} ]]; then
  # Build only the committed v1.34.0 release files, not edits or untracked files in the clone.
  frontend_commit=a2e1aec95b07c2c30c490975a361711d1ee1a4cf
  if [[ $(git -C "$shared_dir/cudnn-frontend" rev-parse HEAD) != "$frontend_commit" ]]; then
    echo "Expected the cuDNN Frontend v1.34.0 release ($frontend_commit) in $shared_dir/cudnn-frontend" >&2
    exit 2
  fi
  mkdir "$shared_dir/$job_name/frontend-source"
  git -C "$shared_dir/cudnn-frontend" archive "$frontend_commit" | tar -C "$shared_dir/$job_name/frontend-source" -xf -
  # The Frontend build would fetch dlpack by its v1.3 tag. Fetch the tag's commit instead.
  dlpack_commit=84d107bf416c6bab9ae68ad285876600d230490d
  git init -q "$shared_dir/$job_name/dlpack-source"
  git -C "$shared_dir/$job_name/dlpack-source" fetch -q --depth=1 https://github.com/dmlc/dlpack.git "$dlpack_commit"
  git -C "$shared_dir/$job_name/dlpack-source" checkout -q "$dlpack_commit"
  # sha256 digests of the wheels pip installs in this image (Python 3.12 on aarch64): the Frontend
  # runtime packages, then the build requirements from the release's pyproject.toml.
  cat > "$shared_dir/$job_name/frontend-requirements.txt" <<'EOF'
apache-tvm-ffi==0.1.16 --hash=sha256:911e1626fc37193f5cb0e1b56d17f69aca146a7b5ccf0e93793565cdb52a970e
nvidia-cutlass-dsl==4.8.1 --hash=sha256:43ed46b21d151aa643c6765457c7310827b938c1cf45d5109a0152de4ef06227
nvidia-cutlass-dsl-libs-base==4.8.1 --hash=sha256:c6312f8b2f1aadd959a0276daf3c4bacc05c783c6ea1119859ed4ebd3c07e3b1
nvidia-cutlass-dsl-libs-core==4.8.1 --hash=sha256:bacc6760e3286db447d45720d32ae58ac2e6cecade1152345ef784b2d5e44431
nvidia-cutlass-dsl-libs-cu12==4.8.1 --hash=sha256:c89d9ff9574e94561e17be23c0c06d67fc1edb6a4bc3eb067f38a1dc1f682b6e
nvidia-cutlass-dsl-libs-cu13==4.8.1 --hash=sha256:862378c0c51a3af2e053b363656501b06f9a54f777eee5be8c0046d780b66956
EOF
  cat > "$shared_dir/$job_name/frontend-build-requirements.txt" <<'EOF'
cmake==4.5.1 --hash=sha256:6254189b778313382cc47450733602c4d9865e618a643a675277ac94f62fc300
nanobind==3.1.0 --hash=sha256:96984dbe8154ffb86e653b1b60aaeed6985c710c5e75ad0279eb87943c66292d
ninja==1.11.1.1 --hash=sha256:73b93c14046447c7c5cc892433d4fae65d6364bec6685411cb97a8bcf815f93a
setuptools==84.2.1 --hash=sha256:ca140b45d5325a9478f880e351484f62fef15f336462e449ca0c03c873d589c2
EOF

  # Build the exact unmodified v1.34.0 release into the shared job directory.
  # --no-deps keeps pip from adding copies of image packages (protobuf, cuda-bindings,
  # typing-extensions) that would shadow the image's versions on PYTHONPATH.
  # Building without isolation makes pip use the hash-checked build requirements instead of
  # resolving new ones, and --check-build-dependencies verifies them against the release.
  srun "${container_options[@]}" --nodes=1 --ntasks=1 --nodelist="$JAX_COORDINATOR_IP" \
    --output="$shared_dir/$job_name/frontend-install.log" bash -c '
set -euo pipefail
run_dir=$1
frontend_source="$run_dir/frontend-source"
build_deps="$run_dir/frontend-build-deps"
python3 -m pip install --no-deps --require-hashes --target "$build_deps" \
  -r "$run_dir/frontend-build-requirements.txt"
python3 -m pip install --no-deps --require-hashes --target "$run_dir/frontend" \
  -r "$run_dir/frontend-requirements.txt"
PATH="$build_deps/bin:$PATH" PYTHONPATH="$build_deps" CMAKE_BUILD_PARALLEL_LEVEL=8 \
  FETCHCONTENT_SOURCE_DIR_DLPACK="$run_dir/dlpack-source" \
  python3 -m pip install --no-deps --no-build-isolation --check-build-dependencies \
  --target "$run_dir/frontend" "$frontend_source"
cmp "$frontend_source/python/cudnn/linear_attention/jax_api.py" \
  "$run_dir/frontend/cudnn/linear_attention/jax_api.py"
# Check that the job directory and the image satisfy every installed requirement.
PYTHONPATH="$run_dir/frontend" python3 - "$run_dir/frontend" <<"PY"
from importlib import metadata
import sys

from packaging.requirements import Requirement

problems = []
for dist in metadata.distributions(path=[sys.argv[1]]):
    for requirement in map(Requirement, dist.requires or ()):
        if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
            continue
        try:
            version = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            version = None
        if version is None or not requirement.specifier.contains(version, prereleases=True):
            problems.append(f"{dist.name} {dist.version} requires {requirement}, found {version}")
if problems:
    sys.exit("Unsatisfied Frontend requirements:\n" + "\n".join(problems))
print("Frontend requirements satisfied by the job directory and the image.")
PY
' bash "$run_dir"
fi

srun "${container_options[@]}" --nodes="$NNODES" --ntasks="$NNODES" --ntasks-per-node=1 \
  --container-env=JAX_COORDINATOR_IP,JAX_COORDINATOR_PORT,NNODES,CUDA_VISIBLE_DEVICES \
  --output="$shared_dir/$job_name/train-%t.log" bash -c '
set -euo pipefail
run_dir=$1
config=$2
frontend_dir=$3
export NODE_RANK=$SLURM_PROCID
export PYTHONPATH="$frontend_dir:/workspace/maxtext/src:/workspace/maxtext"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false DECOUPLE_GCLOUD=TRUE
export JAX_DEFAULT_MATMUL_PRECISION=highest NVTE_FUSED_ATTN=0 NCCL_DEBUG=INFO
export XDG_CACHE_HOME="$run_dir/cache" PYTHONDONTWRITEBYTECODE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
python3 -B - "$run_dir" "$config" "$frontend_dir" <<"PY"
from collections import Counter
import hashlib
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

import jax

run_dir, config_path, frontend_dir = map(Path, sys.argv[1:])
rank = int(os.environ["NODE_RANK"])
nnodes = int(os.environ["NNODES"])
coordinator = ":".join((os.environ["JAX_COORDINATOR_IP"], os.environ["JAX_COORDINATOR_PORT"]))
# Slurm assigns one task per node. Disable JAX Slurm auto-detection so it does
# not select just one GPU from the local task index.
jax.distributed.initialize(
    coordinator_address=coordinator,
    num_processes=nnodes,
    process_id=rank,
    cluster_detection_method="deactivate",
)
topology = (jax.process_count(), jax.local_device_count(), jax.device_count())
gpu_counts = Counter(device.process_index for device in jax.devices() if device.platform == "gpu")
expected_counts = dict.fromkeys(range(nnodes), jax.local_device_count())
if jax.process_count() != nnodes or dict(gpu_counts) != expected_counts:
    raise RuntimeError(f"Expected one process per node and equal GPU counts, got {dict(gpu_counts)}")

from cudnn.linear_attention import jax_api

expected_bridge = frontend_dir / "cudnn/linear_attention/jax_api.py"
if Path(jax_api.__file__).resolve() != expected_bridge.resolve():
    raise RuntimeError(f"Unexpected cuDNN Frontend bridge: {jax_api.__file__}")
bridge_sha = hashlib.sha256(expected_bridge.read_bytes()).hexdigest()
version = metadata.version("nvidia-cudnn-frontend")
if bridge_sha != "8f4c2fa88f2776cbf2224def199dc76ccb87c7254b324136523e757c7f473c2e" or version != "1.34.0":
    raise RuntimeError(f"Expected pristine nvidia-cudnn-frontend 1.34.0, got {version} / {bridge_sha}")
inspect.signature(jax_api.kimi_delta_attention).bind(
    *([None] * 6), initial_state=None, output_final_state=True, scale=1.0,
    use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, safe_gate=False, gate_domain="log",
)
print(f"Rank {rank}: JAX topology {topology}, Frontend {jax_api.__file__}", flush=True)
print(f"Rank {rank}: unpatched Frontend {version}, bridge sha256={bridge_sha}", flush=True)

config = json.loads(config_path.read_text())
config.update(
    run_name="cudnn-kda-v134-release-smoke",
    base_output_directory=str(run_dir / "output"),
    jax_cache_dir=str(run_dir / "jax-cache"),
    metrics_file=str(run_dir / f"metrics-{rank}.jsonl"),
)
sys.argv = [
    "maxtext.trainers.pre_train.train",
    "/workspace/maxtext/src/maxtext/configs/base.yml",
    *[f"{key}={json.dumps(value)}" for key, value in config.items()],
]
runpy.run_module("maxtext.trainers.pre_train.train", run_name="__main__")
PY
' bash "$run_dir" "$run_dir/model-config.json" "$frontend_runtime"

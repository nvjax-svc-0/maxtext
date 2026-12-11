# cuDNN Kimi Delta Attention

Kimi-K3 uses native JAX Kimi Delta Attention (KDA) by default. On supported
Blackwell GPUs, set `kda_backend=cudnn kda_compute_dtype=bfloat16` to use cuDNN
Frontend for training and prefill. The KDA layer keeps its native JAX
single-token autoregressive path. Full-model autoregressive decoding and chunked
prefill still require recurrent and convolution state caching. Use one whole
prompt per prefill call with either backend because KDA state carries across
packed prompts. For offline inference, set `enable_batch_prefill=False`.

Use a CUDA environment with cuDNN Frontend exposing
`cudnn.linear_attention.jax_api.kimi_delta_attention`. The two-node GB200 smoke
test used the published cuDNN Frontend v1.34.0 release at commit `a2e1aec`,
CuTe DSL 4.8.1, and the CUDA JAX image pinned in the example below.
[cuDNN Frontend v1.34.0 release](https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.34.0).
Install the optional dependencies in the GPU runtime. The native backend loads
without cuDNN Frontend.

The adapter accepts BF16 KDA compute, with key and value head dimensions of
64 or 128. MaxText computes Q/K normalization, decay, and beta before calling
cuDNN. Optimized kernels consume one sequence per batch row. Trailing padding is
supported. Use `packing=false`. `kda_chunk_size` controls the native JAX core.

For multiple GPUs, use a named mesh. KDA reads the active mesh from the JAX
sharding context. Training establishes it with `jax.set_mesh`. MaxEngine
prefill uses the legacy mesh context, so KDA uses the mesh supplied by the
layer in that case. KDA partitions heads using `activation_heads` and batch
rows using `activation_batch_attn`. An explicit empty rule leaves that
dimension replicated. When a rule is absent, the fallback axes are `tensor`,
`tensor_sequence`, and `autoregressive` for heads, and `data`, `fsdp`,
`fsdp_transpose`, and `expert` for batch rows.
The head count must divide evenly across the head axes, as MaxText already
requires for the per-head KDA parameters with either backend. Kimi-K3's 96 heads
give 12 heads per GPU with `tensor=8`. On eight GPUs, the example's 12-head proxy
supports `ici_tensor_parallelism` of 1, 2, or 4. KDA skips a batch axis that
would split the batch unevenly and replicates batch rows across it. With
one-prompt prefill, every data- or expert-parallel replica runs the whole prompt
for its heads. Each local forward and backward call receives complete sequences
and head channels. Other mesh axes, such as `context` and `stage`, must have size 1.

Each GPU computes its own heads and batch rows, so head and batch axes may span
nodes, for example `tensor=8` across two GB200 nodes. The Frontend compiles its
kernels for the first GPU of each process, so use GPUs of one architecture. The
example below uses the unmodified v1.34.0 release for this multi-process
configuration.

## Two-node GB200 smoke test

The default Slurm example uses Pyxis, two GB200 nodes with four GPUs each, and
a shared filesystem. It runs five optimizer steps on the 53M-parameter
synthetic Kimi-K3 proxy with a sequence length of 1,024 and a global batch
of eight.
[Slurm script](examples/cudnn_kda_gb200.sbatch) · [Model config](examples/cudnn_kda_gb200.json)

### Prepare cuDNN Frontend

From the MaxText root, choose a work directory that all nodes can mount and
clone the `v1.34.0` release into it.

```sh
KDA_WORK_DIR=/absolute/path/on/shared/storage/kda-gb200
mkdir -p "$KDA_WORK_DIR"
git clone --depth=1 --branch v1.34.0 https://github.com/NVIDIA/cudnn-frontend.git \
  "$KDA_WORK_DIR/cudnn-frontend"
```

The batch job checks that the clone is at the release commit and builds that
commit's files, taken with `git archive`, so edits or untracked files in the
clone do not enter the build. It builds Frontend on the first node inside the
pinned NVIDIA JAX image. It uses `CMAKE_BUILD_PARALLEL_LEVEL=8` and
`python3 -m pip install --no-deps --target` to install the release source,
CuTe DSL 4.8.1, and `apache-tvm-ffi` 0.1.16 into `job-<id>/frontend` on shared
storage. Every download is pinned. pip checks each wheel, including Frontend's
build requirements, against a sha256 digest in the script. It builds without
isolation, so the build uses those requirements, and
`--check-build-dependencies` verifies them against the release. The digests are
for the image's Python 3.12 on aarch64, so update them if you change the image.
The Frontend build would fetch dlpack by its `v1.3` tag. The script fetches the
tag's commit instead. All ranks put `job-<id>/frontend` first on `PYTHONPATH`
and take JAX, CUDA, and the remaining Python dependencies from the image.
`--no-deps` keeps pip from adding copies of image packages, such as `protobuf`,
`cuda-bindings`, and `typing-extensions`, that would shadow the image's
versions. The job then checks that the image satisfies the installed packages'
requirements. The first node needs access to the pip package index and GitHub.

### Launch and verify

Submit from the MaxText root with your Slurm account and GB200 partition.

```sh
sbatch --account=YOUR_ACCOUNT --partition=gb200 \
  docs/guides/examples/cudnn_kda_gb200.sbatch "$KDA_WORK_DIR"
```

The script starts one JAX process per allocated node. The first allocated host
serves as coordinator. All ranks use their visible GPUs, and each node must
expose the same number of GPUs. The default config uses `num_slices=1`,
`ici_tensor_parallelism=4`, `ici_data_parallelism=-1`, `ici_fsdp_parallelism=1`,
and `dcn_data_parallelism=1`. On the default allocation, the data axis resolves
to two and each tensor group stays within one node.

In `$KDA_WORK_DIR/job-<id>/`, `frontend-install.log` records the build and the
requirement check. With the default allocation, each `train-<rank>.log` should
report JAX topology `(2, 4, 8)` and Frontend `1.34.0`. The script verifies that
each rank imports `jax_api.py` from the shared installation and that its checksum
matches the release. Check that both `metrics-<rank>.jsonl` files contain finite
loss and gradient norms for steps 0 through 4.

### Change the model size or node count

Pass `--nodes` to Slurm for a different allocation. Copy the example model JSON,
adjust the MaxText overrides for model depth, width, attention layout, and mesh
settings, and supply the file as the second argument. Keep `shard_mode=auto`
and `kda_backend=cudnn`. With `num_slices=1` and `ici_data_parallelism=-1`,
MaxText fills the data-parallel axis from the allocated devices. The product
of the other mesh axes must divide the total GPU count.

```sh
sbatch --nodes=3 --account=YOUR_ACCOUNT --partition=gb200 \
  docs/guides/examples/cudnn_kda_gb200.sbatch "$KDA_WORK_DIR" /path/to/larger-proxy.json
```

For repeated runs, set `KDA_FRONTEND_DIR` to a verified Frontend 1.34.0
installation on shared storage. All ranks still check the installed version,
bridge checksum, and API before training.

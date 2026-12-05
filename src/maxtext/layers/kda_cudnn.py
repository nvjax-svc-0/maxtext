# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Head- and batch-sharded cuDNN FE KDA adapter for MaxText's already normalized inputs.

The optional FE dependency is imported only when this backend is selected.
cuDNN owns the JAX custom call and reverse-mode derivative. No host callbacks
or tensor framework conversions are used. Autoregressive decoding stays in JAX.
"""

import math

import jax
import jax.numpy as jnp

from maxtext.utils.sharding import get_logical_axis_rules

# Logical axes of the KDA batch and head dimensions, with MaxText's default mesh
# axes for each (base.yml logical_axis_rules).
_BATCH_LOGICAL_AXIS = "activation_batch_attn"
_HEADS_LOGICAL_AXIS = "activation_heads"
_DEFAULT_MESH_AXES = {
    _BATCH_LOGICAL_AXIS: ("data", "fsdp", "fsdp_transpose", "expert"),
    _HEADS_LOGICAL_AXIS: ("tensor", "tensor_sequence", "autoregressive"),
}


def _rule_mesh_axes():
  """Mesh axes that may split batch rows and heads, from the active logical axis rules.

  Axes named by the first activation_batch_attn and activation_heads rules come
  first, in rule order, so activations sharded by those rules enter the shard_map
  without a cross-device permute. Default axes that no rule names follow. An axis
  named for both dimensions splits batch rows.
  """
  rules = {}
  for name, axes in get_logical_axis_rules() or ():
    if name in _DEFAULT_MESH_AXES and name not in rules:
      rules[name] = (axes,) if isinstance(axes, str) else tuple(axes or ())
  batch = dict.fromkeys(rules.get(_BATCH_LOGICAL_AXIS, ()))
  heads = dict.fromkeys(axis for axis in rules.get(_HEADS_LOGICAL_AXIS, ()) if axis not in batch)
  batch.update(dict.fromkeys(axis for axis in _DEFAULT_MESH_AXES[_BATCH_LOGICAL_AXIS] if axis not in heads))
  heads.update(dict.fromkeys(axis for axis in _DEFAULT_MESH_AXES[_HEADS_LOGICAL_AXIS] if axis not in batch))
  return tuple(batch), tuple(heads)


def _batch_mesh_axes(mesh, candidates, batch):
  """Candidate mesh axes that split batch rows evenly, in order.

  An axis that would split the batch unevenly is skipped and batch rows are
  replicated across it. MaxEngine prefills one prompt at a time, so on a data- or
  expert-parallel mesh every replica runs the whole prompt for its heads.
  """
  batch_axes, shards = [], 1
  for axis in candidates:
    if axis in mesh.shape and batch % (shards * mesh.shape[axis]) == 0:
      batch_axes.append(axis)
      shards *= mesh.shape[axis]
  return tuple(batch_axes)


def _local_cudnn_chunk(query, key, value, g, beta, initial_state, compute_dtype, output_final_state):
  """Return BTHV outputs and FP32 BHKV state from the FE packed-THD API.

  q is already scaled by 1/sqrt(K); gates are natural-log decays and beta is
  already sigmoid-transformed. Each batch row is a separate sequence, including
  trailing padding with zero decay and beta. Sequence packing is unsupported,
  matching the native MaxText KDA layer.
  """
  if jnp.dtype(compute_dtype) != jnp.bfloat16:
    raise ValueError("cuDNN KDA requires kda_compute_dtype=bfloat16; no implicit precision change")
  b, t, h, d = query.shape
  dv = value.shape[-1]
  if d not in (64, 128) or dv not in (64, 128):
    raise ValueError("cuDNN KDA requires key/value head dimensions 64 or 128")
  if key.shape != query.shape or value.shape != (b, t, h, dv) or g.shape != query.shape or beta.shape != (b, t, h):
    raise ValueError("cuDNN KDA requires matching BTHD q/k/g, BTHV value and BTH beta")
  if initial_state is not None and initial_state.shape != (b, h, d, dv):
    raise ValueError("initial_state must have shape BHKV")
  try:
    from cudnn.linear_attention.jax_api import kimi_delta_attention  # pylint: disable=import-outside-toplevel
  except ImportError as exc:
    raise ImportError(
        "kda_backend=cudnn requires cuDNN Frontend with the JAX KDA API and its CUDA/CuTe DSL dependencies. "
        "See docs/guides/cudnn_kda.md."
    ) from exc

  q, k, v = (x.astype(compute_dtype).reshape(b * t, h, x.shape[-1]) for x in (query, key, value))
  cu = jnp.arange(b + 1, dtype=jnp.int32) * t
  state = None if initial_state is None else jnp.swapaxes(initial_state.astype(jnp.float32), -1, -2)
  o, final = kimi_delta_attention(
      q,
      k,
      v,
      g.astype(jnp.float32).reshape(b * t, h, d),
      beta.astype(jnp.float32).reshape(b * t, h),
      cu,
      initial_state=state,
      output_final_state=output_final_state,
      scale=1.0,
      use_qk_l2norm_in_kernel=False,
      use_beta_sigmoid_in_kernel=False,
      safe_gate=False,
      gate_domain="log",
  )
  final = None if final is None else jnp.swapaxes(final, -1, -2).astype(jnp.float32)
  return o.reshape(b, t, h, dv).astype(query.dtype), final


def cudnn_chunk_kimi_delta_rule(
    query, key, value, g, beta, *, initial_state=None, compute_dtype=jnp.bfloat16, output_final_state=False, mesh=None
):
  """Run cuDNN locally, or partition independent heads and batch rows across GPUs.

  output_final_state is static under jit; False (the default) returns
  (output, None) without materializing a final-state output or its cotangent.
  Internal recurrence is always computed.

  The sequence and head-channel dimensions remain local and complete. An explicit
  shard_map keeps the opaque FE custom call from gathering the global tensors on
  every GPU. Its reverse-mode transform also runs the FE backward per local head.
  Mesh axes of the activation_heads rule (by default tensor, tensor_sequence and
  autoregressive) partition heads, which must divide evenly across them, as
  MaxText already requires for the per-head KDA parameters. Mesh axes of the
  activation_batch_attn rule (by default data, FSDP, and expert axes) partition
  batch rows; rows are replicated across those that would split the batch
  unevenly, such as every batch axis in one-prompt prefill. Sequence/channel
  parallelism remains unsupported.

  The mesh comes from the active jax.set_mesh context, as in training. `mesh` is
  used only when no such context is active: MaxEngine prefill enters its mesh with
  `with mesh:`, which does not set the abstract mesh.
  """
  if jax.device_count() == 1:
    return _local_cudnn_chunk(query, key, value, g, beta, initial_state, compute_dtype, output_final_state)
  context_mesh = jax.sharding.get_abstract_mesh()
  if not context_mesh.empty:
    mesh = context_mesh
  if mesh is None or mesh.empty:
    raise NotImplementedError("Multi-GPU cuDNN KDA requires an active named mesh (jax.set_mesh) or the layer's mesh")
  batch_candidates, head_candidates = _rule_mesh_axes()
  head_axes = tuple(axis for axis in head_candidates if axis in mesh.shape)
  unsupported_axes = tuple(
      axis for axis, size in mesh.shape.items() if size != 1 and axis not in batch_candidates and axis not in head_axes
  )
  if unsupported_axes:
    raise NotImplementedError(f"cuDNN KDA does not support sharding over mesh axes {unsupported_axes}")
  if mesh.size != jax.device_count():
    raise NotImplementedError("cuDNN KDA requires a mesh covering all GPUs")
  head_shards = math.prod(mesh.shape[axis] for axis in head_axes)
  if query.shape[2] % head_shards:
    raise ValueError(
        f"KDA head count ({query.shape[2]}) must divide evenly across mesh axes {head_axes} ({head_shards} shards)"
    )
  batch_partition = _batch_mesh_axes(mesh, batch_candidates, query.shape[0]) or None
  head_partition = head_axes or None
  P = jax.sharding.PartitionSpec
  q_spec = P(batch_partition, None, head_partition, None)
  beta_spec = P(batch_partition, None, head_partition)
  state_spec = P(batch_partition, head_partition, None, None)
  # The FE custom call does not propagate JAX manual-axis metadata, so check_vma
  # is off. Outputs are partitioned like the inputs. They are asserted replicated
  # only across axes that replicate batch rows, where every replica computes the
  # same rows. Over those axes the transpose scales output cotangents by
  # 1/replicas and psums input cotangents, which recovers the full gradients.
  local = jax.shard_map(
      lambda q, k, v, decay, step, state: _local_cudnn_chunk(
          q, k, v, decay, step, state, compute_dtype, output_final_state
      ),
      mesh=mesh,
      in_specs=(q_spec, q_spec, q_spec, q_spec, beta_spec, None if initial_state is None else state_spec),
      out_specs=(q_spec, state_spec if output_final_state else None),
      check_vma=False,
  )
  return local(query, key, value, g, beta, initial_state)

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

"""Tests for cuDNN KDA's shard_map on eight CPU devices."""

import contextlib
import math
import os
import subprocess
import sys
import types
import unittest
from unittest import mock
import warnings

from flax.core.spmd import logical_axis_rules
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.layers.kda_cudnn import cudnn_chunk_kimi_delta_rule


@pytest.mark.cpu_only
def test_cudnn_kda_sharding_on_cpu_mesh():
  """Start a fresh JAX process with eight logical CPU devices."""
  env = os.environ.copy()
  env["JAX_PLATFORMS"] = "cpu"
  env["XLA_FLAGS"] = env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
  result = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, check=False)
  assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


class CuDNNKDAShardingTest(unittest.TestCase):
  __test__ = False

  def test_forward_state_and_backward_follow_the_mesh(self):
    fsdp_first = (("activation_batch_attn", ("fsdp", "data")),)
    custom_rules = (("activation_batch_attn", ("x",)), ("activation_heads", ("y",)))
    head_rule_first = (
        ("activation_heads", "tensor"),
        ("activation_batch_attn", ("tensor", "data")),
        ("activation_batch_attn", "data"),
    )
    cases = (
        (("data", "tensor"), (2, 4), "data", "tensor", {}),
        (("expert", "tensor", "fsdp"), (2, 2, 2), ("fsdp", "expert"), "tensor", {}),
        (("data", "fsdp_transpose", "tensor"), (2, 2, 2), ("data", "fsdp_transpose"), "tensor", {}),
        (("tensor",), (8,), None, "tensor", {}),
        (("data", "tensor", "tensor_sequence"), (2, 2, 2), "data", ("tensor", "tensor_sequence"), {}),
        (("data",), (8,), "data", None, {}),
        # Batch axes follow the order of the active activation_batch_attn rule.
        (("data", "fsdp", "tensor"), (2, 2, 2), ("fsdp", "data"), "tensor", {"rules": fsdp_first}),
        # Custom mesh axis names come from the logical axis rules.
        (("x", "y"), (2, 4), "x", "y", {"rules": custom_rules}),
        # MaxText tries a later batch rule after an earlier head rule claims tensor.
        (("data", "tensor"), (2, 4), "data", "tensor", {"rules": head_rule_first}),
        # An empty head rule explicitly replicates heads across tensor.
        (("data", "tensor"), (2, 4), "data", None, {"rules": (("activation_heads", ()),), "heads": 1}),
        # A rule mapping batch to data alone leaves FSDP replicated.
        (
            ("data", "fsdp", "tensor"),
            (2, 2, 2),
            "data",
            "tensor",
            {"rules": (("activation_batch_attn", "data"),)},
        ),
        # Batch rows are replicated across an axis that would split the batch unevenly.
        (("expert", "tensor", "fsdp"), (2, 2, 2), "fsdp", "tensor", {"batch": 6}),
        # MaxEngine prefills one prompt at a time using the layer's mesh fallback.
        (("data", "tensor"), (2, 4), None, "tensor", {"batch": 1, "legacy_mesh_context": True}),
        # Restrict execution to the active mesh even when other devices are visible.
        (("data", "tensor"), (2, 2), "data", "tensor", {}),
        (("tensor",), (1,), None, "tensor", {"legacy_mesh_context": True}),
    )
    for names, sizes, batch_axes, head_axes, options in cases:
      with self.subTest(mesh=dict(zip(names, sizes)), **options):
        mesh = Mesh(np.array(jax.devices()[-math.prod(sizes) :]).reshape(sizes), names)
        self._check_sharded_call(mesh, batch_axes, head_axes, **options)

  def _check_sharded_call(self, mesh, batch_axes, head_axes, rules=None, batch=8, heads=8, legacy_mesh_context=False):
    """Checks values, gradients, local Frontend shapes, and output shardings with a fake Frontend."""
    length, dim = 3, 64

    def shards(axes):
      return math.prod(mesh.shape[axis] for axis in ((axes,) if isinstance(axes, str) else axes or ()))

    local_batch = batch // shards(batch_axes)
    local_heads = heads // shards(head_axes)
    q_spec = P(batch_axes, None, head_axes, None)
    beta_spec = P(batch_axes, None, head_axes)
    state_spec = P(batch_axes, head_axes, None, None)
    codes = np.arange(batch * length * heads, dtype=np.float32).reshape(batch, length, heads)
    query = np.broadcast_to((codes % 7)[..., None], (batch, length, heads, dim))
    beta = (codes % 5) / 4
    # BHKV state that differs along K and V, so a missing K/V transpose changes the output.
    key_part, value_part = 2 * (np.arange(dim) % 4)[:, None], (np.arange(dim) % 8) / 4
    state = (codes[:, 0, :, None, None] % 17 + key_part + value_part).astype(np.float32)
    query_sharded = jax.device_put(query, NamedSharding(mesh, q_spec))
    beta_sharded = jax.device_put(beta, NamedSharding(mesh, beta_spec))
    state_sharded = jax.device_put(state, NamedSharding(mesh, state_spec))

    # Substitute only the FE call so JAX still traces the adapter, packing and shard_map.
    def fake_frontend(q, k, v, g, step, cu_seqlens, *, initial_state, output_final_state, **_):
      packed_shape = (local_batch * length, local_heads, dim)
      self.assertEqual((q.shape, k.shape, v.shape, g.shape), (packed_shape,) * 4)
      self.assertEqual(step.shape, packed_shape[:2])
      self.assertEqual(cu_seqlens.shape, (local_batch + 1,))
      y = q * step[..., None]
      if initial_state is not None:
        self.assertEqual(initial_state.shape, (local_batch, local_heads, dim, dim))
        y += jnp.repeat(initial_state[..., 0], length, axis=0)
      return y.astype(q.dtype), initial_state if output_final_state else None

    frontend = types.ModuleType("cudnn.linear_attention.jax_api")
    frontend.kimi_delta_attention = fake_frontend

    layer_mesh = mesh if legacy_mesh_context else None

    def prefill(q, step, initial_state):
      return cudnn_chunk_kimi_delta_rule(
          q, q, q, q, step, initial_state=initial_state, output_final_state=True, mesh=layer_mesh
      )

    def loss(q, step):
      y, final_state = cudnn_chunk_kimi_delta_rule(q, q, q, q, step, mesh=layer_mesh)
      self.assertIsNone(final_state)
      return y.sum()

    with contextlib.ExitStack() as stack:
      stack.enter_context(mock.patch.dict(sys.modules, {frontend.__name__: frontend}))
      if legacy_mesh_context:
        stack.enter_context(warnings.catch_warnings())
        warnings.simplefilter("ignore", DeprecationWarning)
      stack.enter_context(mesh if legacy_mesh_context else jax.set_mesh(mesh))
      if rules:
        stack.enter_context(logical_axis_rules(rules))
      output, final_state = jax.jit(prefill)(query_sharded, beta_sharded, state_sharded)
      loss_value, grad = jax.jit(jax.value_and_grad(loss))(query_sharded, beta_sharded)

    # The fake FE adds the FE-layout (BHVK) state's first column, which is the BHKV state's first row.
    np.testing.assert_array_equal(output, query * beta[..., None] + state[:, None, :, 0, :])
    np.testing.assert_array_equal(final_state, state)
    self.assertEqual(final_state.dtype, jnp.float32)
    np.testing.assert_array_equal(loss_value, (query * beta[..., None]).sum())
    np.testing.assert_array_equal(grad, np.broadcast_to(beta[..., None], query.shape))
    self.assertTrue(output.sharding.is_equivalent_to(NamedSharding(mesh, q_spec), output.ndim))
    self.assertTrue(final_state.sharding.is_equivalent_to(NamedSharding(mesh, state_spec), final_state.ndim))

  def test_mesh_divisibility_and_unsupported_axes(self):
    cases = (
        (("tensor",), (8,), 4, ValueError, r"head count \(4\) .* \('tensor',\) \(8 shards\)"),
        # Heads are split across the product of all head axes.
        (("tensor", "tensor_sequence"), (4, 2), 12, ValueError, r"head count \(12\) .* \(8 shards\)"),
        (("context", "tensor"), (2, 4), 8, NotImplementedError, "context"),
        (("stage", "tensor"), (2, 4), 8, NotImplementedError, "stage"),
    )
    for names, sizes, heads, error, message in cases:
      with self.subTest(mesh=dict(zip(names, sizes)), heads=heads):
        mesh = Mesh(np.array(jax.devices()).reshape(sizes), names)
        q = jnp.zeros((8, 3, heads, 64))
        with jax.set_mesh(mesh), self.assertRaisesRegex(error, message):
          cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])

  def test_multi_device_execution_requires_named_mesh(self):
    q = jnp.zeros((2, 3, 8, 64))
    with self.assertRaisesRegex(NotImplementedError, "active named mesh"):
      cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])


if __name__ == "__main__":
  unittest.main()

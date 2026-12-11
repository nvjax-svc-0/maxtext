# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU tests for the local cuDNN KDA adapter with a mocked Frontend."""

import sys
import types
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from maxtext.layers.kda_cudnn import cudnn_chunk_kimi_delta_rule

pytestmark = pytest.mark.cpu_only
_FRONTEND_MODULE = "cudnn.linear_attention.jax_api"


@pytest.fixture(name="local_inputs")
def _local_inputs(monkeypatch):
  monkeypatch.setattr(jax, "device_count", lambda: 1)
  monkeypatch.setitem(sys.modules, _FRONTEND_MODULE, None)
  query = jnp.arange(2 * 3 * 2 * 64, dtype=jnp.float32).reshape(2, 3, 2, 64) / 16
  value = jnp.arange(2 * 3 * 2 * 128, dtype=jnp.float32).reshape(2, 3, 2, 128) / 8
  beta = jnp.arange(2 * 3 * 2, dtype=jnp.float32).reshape(2, 3, 2) / 16
  return {"query": query, "key": -query, "value": value, "g": -query / 2, "beta": beta}


@pytest.mark.parametrize(
    ("name", "shape", "message"),
    (
        ("query", (2, 3, 2, 32), "key/value head dimensions 64 or 128"),
        ("value", (2, 3, 2, 96), "key/value head dimensions 64 or 128"),
        ("key", (1, 3, 2, 64), "matching BTHD"),
        ("value", (2, 2, 2, 128), "BTHV value"),
        ("g", (2, 3, 1, 64), "matching BTHD"),
        ("beta", (2, 3, 2, 1), "BTH beta"),
        ("initial_state", (2, 2, 128, 64), "initial_state must have shape BHKV"),
    ),
)
def test_rejects_bad_shapes_before_loading_frontend(local_inputs, name, shape, message):
  local_inputs[name] = jnp.zeros(shape)
  with pytest.raises(ValueError, match=message):
    cudnn_chunk_kimi_delta_rule(**local_inputs)


def test_rejects_non_bf16_compute_before_loading_frontend(local_inputs):
  with pytest.raises(ValueError, match="requires kda_compute_dtype=bfloat16"):
    cudnn_chunk_kimi_delta_rule(**local_inputs, compute_dtype=jnp.float32)


def test_missing_frontend_has_actionable_error(local_inputs):
  with pytest.raises(ImportError, match="kda_backend=cudnn requires cuDNN Frontend"):
    cudnn_chunk_kimi_delta_rule(**local_inputs)


def test_final_state_is_opt_in(local_inputs, monkeypatch):
  packed_output = local_inputs["value"].reshape(6, 2, 128).astype(jnp.bfloat16)
  frontend = types.ModuleType(_FRONTEND_MODULE)
  frontend.kimi_delta_attention = mock.Mock(return_value=(packed_output, None))
  monkeypatch.setitem(sys.modules, _FRONTEND_MODULE, frontend)

  _, final_state = cudnn_chunk_kimi_delta_rule(**local_inputs)

  assert frontend.kimi_delta_attention.call_args.kwargs["output_final_state"] is False
  assert final_state is None


@pytest.mark.parametrize("output_final_state", (False, True))
def test_packs_frontend_inputs_and_restores_outputs(local_inputs, monkeypatch, output_final_state):
  state_shape = (2, 2, 64, 128)
  state = jnp.arange(np.prod(state_shape), dtype=jnp.float32).reshape(state_shape) / 64
  initial_state = state.astype(jnp.bfloat16) if output_final_state else None
  packed_output = local_inputs["value"].reshape(6, 2, 128).astype(jnp.bfloat16)
  packed_final_state = jnp.swapaxes(state + 1, -1, -2) if output_final_state else None
  frontend = types.ModuleType(_FRONTEND_MODULE)
  frontend.kimi_delta_attention = mock.Mock(return_value=(packed_output, packed_final_state))
  monkeypatch.setitem(sys.modules, _FRONTEND_MODULE, frontend)

  output, final_state = cudnn_chunk_kimi_delta_rule(
      **local_inputs, initial_state=initial_state, output_final_state=output_final_state
  )

  frontend.kimi_delta_attention.assert_called_once()
  args, kwargs = frontend.kimi_delta_attention.call_args
  for actual, name, dtype in zip(
      args[:5],
      ("query", "key", "value", "g", "beta"),
      (jnp.bfloat16, jnp.bfloat16, jnp.bfloat16, jnp.float32, jnp.float32),
  ):
    source = local_inputs[name]
    assert actual.dtype == dtype
    np.testing.assert_array_equal(actual, source.astype(dtype).reshape(6, *source.shape[2:]))
  assert args[5].dtype == jnp.int32
  np.testing.assert_array_equal(args[5], [0, 3, 6])
  packed_initial_state = kwargs.pop("initial_state")
  assert kwargs == {
      "output_final_state": output_final_state,
      "scale": 1.0,
      "use_qk_l2norm_in_kernel": False,
      "use_beta_sigmoid_in_kernel": False,
      "safe_gate": False,
      "gate_domain": "log",
  }
  assert output.dtype == local_inputs["query"].dtype
  np.testing.assert_array_equal(output, packed_output.reshape(2, 3, 2, 128))
  if output_final_state:
    assert packed_initial_state.dtype == jnp.float32
    np.testing.assert_array_equal(packed_initial_state, jnp.swapaxes(initial_state, -1, -2).astype(jnp.float32))
    assert final_state.dtype == jnp.float32
    np.testing.assert_array_equal(final_state, state + 1)
  else:
    assert packed_initial_state is None
    assert final_state is None

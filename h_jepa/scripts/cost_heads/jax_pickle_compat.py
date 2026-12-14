"""Run a script with a jax that can unpickle arrays saved by an older jax.

    python scripts/cost_heads/jax_pickle_compat.py <script.py> <args...>

The OGBench expert checkpoints (params_*.pkl) carry a `named_shape` field that recent jax
(0.10 in the venv) no longer accepts: ShapedArray.__new__() got an unexpected keyword argument.
"""
import runpy
import sys

import jax._src.array as jax_array

_reconstruct = jax_array._reconstruct_array


def _reconstruct_array(fun, args, arr_state, aval_state):
    aval_state = {k: v for k, v in aval_state.items() if k != 'named_shape'}
    return _reconstruct(fun, args, arr_state, aval_state)


jax_array._reconstruct_array = _reconstruct_array  # pickle looks the function up by name

sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')

import importlib.util
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from miles_plugins.models import detached_fa4 as fa4

_SOURCE = """
class BlackwellFusedMultiHeadAttentionBackward:
    def __call__(self, calls):
        calls.append("setup")
        self.dkdv_kernel(calls)
        self.dq_kernel(
            calls,
        )
        return calls

    def dq_kernel(self, calls):
        calls.append("dq")

    def dkdv_kernel(self, calls):
        calls.append("dkdv")
"""


def _native(monkeypatch, tmp_path, source):
    path = tmp_path / "hd256.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("hd256", path)
    hd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hd)
    monkeypatch.setitem(sys.modules, "flash_attn.cute.sm100_hd256_2cta_fmha_backward", hd)
    interface = ModuleType("interface")
    interface.BlackwellFusedMultiHeadAttentionBackward = hd.BlackwellFusedMultiHeadAttentionBackward
    exec(
        "def _flash_attn_bwd(calls, *, key=1):\n"
        "    _flash_attn_bwd.compile_cache[key] = True\n"
        "    return BlackwellFusedMultiHeadAttentionBackward()(calls)\n",
        vars(interface),
    )
    interface._flash_attn_bwd.compile_cache = {}
    return interface._flash_attn_bwd


def test_split_dispatcher_omits_only_requested_launch_and_isolates_compile_caches(tmp_path, monkeypatch):
    native = _native(monkeypatch, tmp_path, _SOURCE)
    dq, dkdv = [fa4._split_backward(os.getpid(), mode, native) for mode in ("dq", "dkdv")]
    for runner in (dq, dkdv):
        assert sys.modules[runner.module.__name__] is runner.module
    assert fa4._split_backward(os.getpid(), "dq", native) is dq
    assert fa4.split_backward("dq", native, []) == ["setup", "dq"]
    assert fa4.split_backward("dkdv", native, [], key=2) == ["setup", "dkdv"]
    assert dq.run.compile_cache == {1: True} and dkdv.run.compile_cache == {2: True} and native.compile_cache == {}
    assert native([]) == ["setup", "dkdv", "dq"]
    names = [dq.module.__name__, dkdv.module.__name__]
    directories = [dq.source_dir, dkdv.source_dir]
    assert names[0] != names[1]
    fa4._split_backward.cache_clear()
    assert sys.modules[names[0]] is dq.module and sys.modules[names[1]] is dkdv.module
    assert (dq.source_dir / "dq.py").is_file() and (dkdv.source_dir / "dkdv.py").is_file()
    del runner, dq, dkdv
    assert all(name not in sys.modules for name in names)
    assert all(not directory.exists() for directory in directories)


def test_forked_cleanup_preserves_owner_source(tmp_path, monkeypatch):
    name = "forked_split_backward"
    directory = tmp_path / name
    directory.mkdir()
    monkeypatch.setitem(sys.modules, name, ModuleType(name))
    fa4._cleanup_split_backward(directory, name, owner_pid=os.getpid() + 1)
    assert directory.is_dir() and name not in sys.modules


@pytest.mark.parametrize(
    "failure", ["missing_module", "missing_launch", "duplicate_launch", "nested_launch", "alias", "setup", "compile"]
)
def test_split_failure_warns_once_and_uses_full_backward(tmp_path, monkeypatch, caplog, failure):
    source = _SOURCE
    if failure == "missing_launch":
        source = source.replace("self.dkdv_kernel(calls)", "calls.append('unexpected launch')")
    elif failure == "duplicate_launch":
        source = source.replace("self.dkdv_kernel(calls)", "self.dkdv_kernel(calls)\n        self.dkdv_kernel(calls)")
    elif failure == "nested_launch":
        source = source.replace("self.dkdv_kernel(calls)", "if calls:\n            self.dkdv_kernel(calls)")
    elif failure == "alias":
        source = source.replace(
            "self.dkdv_kernel(calls)",
            "alias = self.dkdv_kernel\n        self.dkdv_kernel(calls)\n        alias(calls)",
        )
    elif failure == "setup":
        source += "\nif __name__ != 'hd256': raise RuntimeError('setup failed')\n"
    native = _native(monkeypatch, tmp_path, source)
    monkeypatch.setattr(fa4.tempfile, "tempdir", str(tmp_path))
    if failure == "missing_module":
        monkeypatch.setitem(sys.modules, "flash_attn.cute.sm100_hd256_2cta_fmha_backward", None)
    elif failure == "compile":

        runner = fa4._split_backward(os.getpid(), "dq", native)
        error = RuntimeError("CUDA error: CuTe compile failed")
        monkeypatch.setattr(runner, "run", Mock(compile_cache={}, side_effect=error))

    modules = set(sys.modules)
    assert fa4.split_backward("dq", native, []) == native([])
    assert fa4.split_backward("dkdv", native, []) == native([])
    assert caplog.text.count("Using standard FA4 backward") == 1
    assert set(sys.modules) == modules
    if failure == "setup":
        assert not list(tmp_path.glob("miles-fa4-*"))


@pytest.mark.parametrize("error", [
    torch.OutOfMemoryError("allocation failed"),
    RuntimeError("CUDA out of memory"),
    RuntimeError("CUDA error: illegal memory access\nCompile with TORCH_USE_CUDA_DSA"),
    getattr(torch, "AcceleratorError", type("AcceleratorError", (RuntimeError,), {}))("device failed"),
])
def test_first_launch_device_failure_propagates(tmp_path, monkeypatch, error):
    native = _native(monkeypatch, tmp_path, _SOURCE)
    runner = fa4._split_backward(os.getpid(), "dq", native)
    monkeypatch.setattr(runner, "run", Mock(compile_cache={}, side_effect=error))
    with pytest.raises(type(error)) as raised:
        fa4.split_backward("dq", native, [])
    assert raised.value is error
    assert (os.getpid(), native) not in fa4._disabled and native.compile_cache == {}


@pytest.mark.parametrize("warmup", [False, True])
def test_compiled_kernel_runtime_error_propagates(tmp_path, monkeypatch, warmup):
    native = _native(monkeypatch, tmp_path, _SOURCE)
    runner = fa4._split_backward(os.getpid(), "dq", native)
    if warmup:
        assert fa4.split_backward("dq", native, []) == ["setup", "dq"]
    kernel = runner.module.BlackwellFusedMultiHeadAttentionBackward
    monkeypatch.setattr(kernel, "dq_kernel", Mock(side_effect=RuntimeError("launch failed")))
    with pytest.raises(RuntimeError, match="launch failed"):
        fa4.split_backward("dq", native, [])
    assert runner.run.compile_cache
    assert (os.getpid(), native) not in fa4._disabled and native.compile_cache == {}


def test_concurrent_split_failures_warn_once(tmp_path, monkeypatch, caplog):
    native = _native(monkeypatch, tmp_path, _SOURCE)
    compiling = Barrier(2)

    def fail(*args):
        compiling.wait(timeout=5)
        raise RuntimeError("unavailable")

    monkeypatch.setattr(fa4, "_split_backward", fail)
    with ThreadPoolExecutor(2) as workers:
        calls = [workers.submit(fa4.split_backward, mode, native, []) for mode in ("dq", "dkdv")]
        assert all(f.result() == ["setup", "dkdv", "dq"] for f in calls)
    assert caplog.text.count("Using standard FA4 backward") == 1

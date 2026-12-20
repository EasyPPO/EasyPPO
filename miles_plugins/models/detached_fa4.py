"""Scoped recompute slots and split SM100 backward for detached FA4 attention."""

import ast
import importlib
import importlib.util
import logging
import os
import shutil
import sys
import tempfile
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock
from types import FunctionType, ModuleType

import torch

logger = logging.getLogger(__name__)
_CLASS = "BlackwellFusedMultiHeadAttentionBackward"


def _split_source(source: str, mode: str) -> str:
    drop = {"dq": "dkdv_kernel", "dkdv": "dq_kernel"}[mode]
    (cls,) = (n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == _CLASS)
    (call,) = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    direct_calls = {
        stmt.value.func: stmt.value
        for stmt in call.body
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
    }
    launches = {}
    for node in ast.walk(call):
        if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name) or node.value.id != "self":
            continue
        if node.attr in ("dq_kernel", "dkdv_kernel"):
            if node.attr in launches or node not in direct_calls:
                raise ValueError(f"Unexpected FA4 launch structure for {node.attr}")
            launches[node.attr] = direct_calls[node]
    if launches.keys() != {"dq_kernel", "dkdv_kernel"}:
        raise ValueError("Expected one direct self.dq_kernel and self.dkdv_kernel launch")
    launch = launches[drop]
    lines = source.splitlines(keepends=True)
    # AST columns are UTF-8 byte offsets.
    prefix = lines[launch.lineno - 1].encode()[: launch.col_offset]
    suffix = lines[launch.end_lineno - 1].encode()[launch.end_col_offset :].partition(b"#")[0]
    if prefix.strip() or suffix.strip():
        raise ValueError("FA4 launch shares a source line with another statement")
    del lines[launch.lineno - 1 : launch.end_lineno]
    return "".join(lines)


def _cleanup_split_backward(dir_path: Path, module_name: str, owner_pid: int) -> None:
    sys.modules.pop(module_name, None)
    # A forked worker inherits the module and finalizer, but shares the parent's source directory.
    if os.getpid() == owner_pid:
        shutil.rmtree(dir_path)


@dataclass
class _SplitBackward:
    module: ModuleType
    run: FunctionType
    source_dir: Path
    _lock: Lock = field(default_factory=Lock, init=False)
    _succeeded: bool = field(default=False, init=False)

    def __call__(self, *args, **kwargs):
        with self._lock:
            result = self.run(*args, **kwargs)
            self._succeeded = True
            return result


@lru_cache(maxsize=2)
def _split_backward(pid: int, mode: str, native: FunctionType) -> _SplitBackward:
    hd = importlib.import_module("flash_attn.cute.sm100_hd256_2cta_fmha_backward")
    if native.__globals__.get(_CLASS) is not getattr(hd, _CLASS):
        raise ValueError("Unexpected FA4 head-dim-256 dispatcher")
    source = _split_source(Path(hd.__file__).read_text(), mode)
    directory = Path(tempfile.mkdtemp(prefix=f"miles-fa4-{pid}-"))
    name = f"{hd.__package__}.{directory.name.replace('-', '_')}_{mode}"
    try:
        path = directory / f"{mode}.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        # CuTe inspects the defining module both in @jit and on compile-cache misses.
        sys.modules[name] = module
        spec.loader.exec_module(module)
        namespace = {**native.__globals__, _CLASS: getattr(module, _CLASS)}
        run = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
        run.__kwdefaults__ = native.__kwdefaults__
        namespace["_flash_attn_bwd"] = run
        run.compile_cache = {}
        runner = _SplitBackward(module, run, directory)
        weakref.finalize(runner, _cleanup_split_backward, directory, name, pid)
        return runner
    except BaseException:
        _cleanup_split_backward(directory, name, pid)
        raise


# A failed specialization should not repeatedly pay the setup/JIT cost.
_disabled = {}


def _is_non_fallback_error(exc: Exception) -> bool:
    if isinstance(exc, (getattr(torch, "OutOfMemoryError", ()), getattr(torch, "AcceleratorError", ()))):
        return True
    if type(exc).__name__ in {"OutOfMemoryError", "AcceleratorError"}:
        return True
    message = str(exc).lower()
    # Runtime CUDA diagnostics can include the advice "Compile with TORCH_USE_CUDA_DSA".
    compile_failure = ("compile failed", "failed to compile", "compile error", "compilation")
    return "out of memory" in message or ("cuda error" in message and not any(s in message for s in compile_failure))


def split_backward(mode, native, *args, **kwargs):
    key = (os.getpid(), native)
    if key not in _disabled:
        runner = None
        try:
            runner = _split_backward(key[0], mode, native)
            return runner(*args, **kwargs)
        except Exception as exc:
            # A cached kernel may fail on its very first launch, after compilation finished.
            if _is_non_fallback_error(exc) or (runner is not None and (runner._succeeded or runner.run.compile_cache)):
                raise
            # Publish the failure once even if concurrent JIT attempts failed.
            # Storing the exception itself would retain its tensor arguments via the traceback.
            marker = object()
            if _disabled.setdefault(key, marker) is marker:
                logger.warning("Using standard FA4 backward after %s split failed: %s", mode, str(exc))
    return native(*args, **kwargs)


# Only capture on the schedule thread. CUDA autograd can replay on a different
# thread, so the replay entry itself lives on the layer, not in the ContextVar.
_capture_layers = ContextVar("detached_fa4_capture_layers", default=None)


@contextmanager
def detached_fa4_recompute_cache():
    """Own one replay slot per captured layer. Clear before each PP=1 microbatch and on exit."""
    layers = set()
    token = _capture_layers.set(layers)

    def clear():
        for layer in layers:
            layer._fa4_replay = None
        layers.clear()

    try:
        yield clear
    finally:
        clear()
        _capture_layers.reset(token)


def capture_layers():
    return _capture_layers.get()

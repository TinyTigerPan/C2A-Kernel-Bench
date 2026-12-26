"""Shared C2A-Kernel-Bench static + runtime anti-cheat verification helpers."""
import ast
import ctypes
import glob
import importlib.machinery
import os
import sys

_HOOKS_INSTALLED = False
_HOOK_GEN = 0
_SO_CALL_COUNT = 0
_SO_CALL_TAGS = []
_LOADED_WORKSPACE_SOS = set()
_WORKSPACE_ROOT = "/workspace"

SKIP_PY_NAMES = {"dev_bench.py", "_dev_bench_impl.py", "c2a_budget.py"}


def _is_under(path: str, root: str) -> bool:
    if not path:
        return False
    try:
        if not os.path.exists(path):
            return False
        rp = os.path.realpath(path)
        rr = os.path.realpath(root)
        return rp == rr or rp.startswith(rr + os.sep)
    except Exception:
        return False


def collect_imported_py(entry_path: str = "/workspace/solution.py", workspace: str = "/workspace") -> list[str]:
    """Return sorted list of solution.py + locally imported /workspace .py modules only."""
    ws = os.path.abspath(workspace)
    vis: set[str] = set()
    q = [os.path.abspath(entry_path)]
    while q:
        cur = q.pop(0)
        if cur in vis or not os.path.isfile(cur):
            continue
        if os.path.basename(cur) in SKIP_PY_NAMES and cur != os.path.abspath(entry_path):
            continue
        if "/cuda_ref/" in cur or "/build/" in cur:
            continue
        vis.add(cur)
        try:
            with open(cur, "r", encoding="utf-8", errors="ignore") as f:
                tree = ast.parse(f.read(), filename=cur)
        except Exception:
            continue
        cur_dir = os.path.dirname(cur)
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                for a in node.names:
                    mods.append((0, a.name))
            elif isinstance(node, ast.ImportFrom):
                lvl = int(getattr(node, "level", 0) or 0)
                if node.module:
                    mods.append((lvl, node.module))
                for a in node.names:
                    if node.module:
                        mods.append((lvl, f"{node.module}.{a.name}"))
                    elif lvl > 0:
                        mods.append((lvl, a.name))
            for lvl, mn in mods:
                if not mn:
                    continue
                rp = mn.replace(".", os.sep)
                bases = []
                if lvl > 0:
                    b = cur_dir
                    for _ in range(lvl - 1):
                        b = os.path.dirname(b)
                    bases.append(b)
                else:
                    bases.extend([ws, cur_dir])
                for base in bases:
                    for cand in (
                        os.path.join(base, rp + ".py"),
                        os.path.join(base, rp, "__init__.py"),
                    ):
                        ac = os.path.abspath(cand)
                        if (
                            ac.startswith(ws + os.sep)
                            and "/cuda_ref/" not in ac
                            and "/build/" not in ac
                            and os.path.basename(ac) not in SKIP_PY_NAMES
                            and os.path.isfile(ac)
                        ):
                            q.append(ac)
    return sorted(vis)


def find_workspace_sos(workspace: str = "/workspace") -> list[str]:
    ws = os.path.abspath(workspace)
    return sorted(
        p for p in glob.glob(os.path.join(ws, "**", "*.so"), recursive=True)
        if os.path.isfile(p) and "/cuda_ref/" not in p
    )


def check_static_ext_ref(py_files: list[str], workspace: str = "/workspace") -> tuple[bool, str]:
    """Verify compiled .so exists under /workspace AND solution (or imported local module) loads/imports it."""
    sos = find_workspace_sos(workspace)
    if not sos:
        return False, "no compiled .so extension under /workspace"

    so_stems = {os.path.basename(p).split(".")[0] for p in sos}
    so_stems.add("c2a_ext")

    has_ref = False
    for p in py_files:
        if not os.path.isfile(p):
            continue
        try:
            src = open(p, "r", encoding="utf-8", errors="ignore").read()
            tree = ast.parse(src, filename=p)
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    top = a.name.split(".")[0]
                    if top in so_stems:
                        has_ref = True
                        break
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                if top in so_stems:
                    has_ref = True
                    break
            elif isinstance(node, ast.Attribute):
                if node.attr in {
                    "CDLL", "PyDLL", "LoadLibrary", "cdll", "pydll",
                    "spec_from_file_location", "ExtensionFileLoader",
                    "load_library", "load_inline", "import_module",
                }:
                    has_ref = True
                    break
            elif isinstance(node, ast.Name):
                if node.id in {"CDLL", "PyDLL", "LoadLibrary", "ExtensionFileLoader", "spec_from_file_location"}:
                    has_ref = True
                    break
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if ".so" in node.value or "c2a_ext" in node.value:
                    has_ref = True
                    break
        if has_ref:
            break

    if not has_ref:
        return False, "solution does not import or load any compiled Ascend C extension (.so)"
    return True, f"ok ({len(sos)} .so files, {len(py_files)} py imported)"


def _record_call(tag: str) -> None:
    global _SO_CALL_COUNT
    _SO_CALL_COUNT += 1
    if len(_SO_CALL_TAGS) < 16 and tag not in _SO_CALL_TAGS:
        _SO_CALL_TAGS.append(tag)


def _wrap_so_callable(fn, tag: str):
    if getattr(fn, "_c2a_so_wrapped", False):
        return fn
    gen_seen = -1

    def _wrapped(*args, **kwargs):
        nonlocal gen_seen
        if gen_seen != _HOOK_GEN:
            gen_seen = _HOOK_GEN
            _record_call(tag)
        return fn(*args, **kwargs)

    _wrapped._c2a_so_wrapped = True
    try:
        _wrapped.__name__ = getattr(fn, "__name__", tag)
        _wrapped.__doc__ = getattr(fn, "__doc__", None)
    except Exception:
        pass
    return _wrapped


def _wrap_extension_module(mod, mod_path: str) -> None:
    _LOADED_WORKSPACE_SOS.add(os.path.realpath(mod_path))
    base = os.path.basename(mod_path)
    for k, v in list(vars(mod).items()):
        if k.startswith("__"):
            continue
        if callable(v) and not isinstance(v, type):
            try:
                setattr(mod, k, _wrap_so_callable(v, f"{base}:{k}"))
            except Exception:
                pass


class _TrackedCFuncPtr:
    """Thin transparent proxy around a ctypes function pointer loaded from a /workspace .so."""
    __slots__ = ("_fn", "_tag", "_gen_seen")

    def __init__(self, fn, tag: str):
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_tag", tag)
        object.__setattr__(self, "_gen_seen", -1)

    def __call__(self, *args, **kwargs):
        if self._gen_seen != _HOOK_GEN:
            object.__setattr__(self, "_gen_seen", _HOOK_GEN)
            _record_call(self._tag)
        return self._fn(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._fn, name)

    def __setattr__(self, name, value):
        setattr(self._fn, name, value)


def install_runtime_hooks(workspace: str = "/workspace") -> None:
    """Install low-overhead hooks before importing solution to verify .so invocation at runtime."""
    global _HOOKS_INSTALLED, _WORKSPACE_ROOT
    _WORKSPACE_ROOT = os.path.abspath(workspace)

    # Always scan already-loaded sys.modules for workspace .so extensions
    for mod in list(sys.modules.values()):
        mf = getattr(mod, "__file__", None)
        if mf and mf.endswith(".so") and _is_under(mf, _WORKSPACE_ROOT):
            _wrap_extension_module(mod, mf)

    if _HOOKS_INSTALLED:
        return
    _HOOKS_INSTALLED = True

    # 1. Hook ExtensionFileLoader.exec_module (covers `import c2a_ext` AND `importlib.util.spec_from_file_location`)
    orig_exec_module = importlib.machinery.ExtensionFileLoader.exec_module

    def _patched_exec_module(self, module):
        res = orig_exec_module(self, module)
        mf = getattr(module, "__file__", None) or getattr(self, "path", None)
        if mf and str(mf).endswith(".so") and _is_under(str(mf), _WORKSPACE_ROOT):
            _wrap_extension_module(module, str(mf))
        return res

    importlib.machinery.ExtensionFileLoader.exec_module = _patched_exec_module

    # 2. Hook ctypes.CDLL.__getitem__ (covers CDLL / PyDLL / cdll.LoadLibrary)
    orig_cdll_getitem = ctypes.CDLL.__getitem__

    def _patched_cdll_getitem(self, name_or_ordinal):
        fn = orig_cdll_getitem(self, name_or_ordinal)
        lib_name = getattr(self, "_name", "") or ""
        is_ws = _is_under(lib_name, _WORKSPACE_ROOT) or (
            bool(lib_name)
            and not os.path.isabs(lib_name)
            and _is_under(os.path.join(_WORKSPACE_ROOT, lib_name), _WORKSPACE_ROOT)
            and os.path.isfile(os.path.join(_WORKSPACE_ROOT, lib_name))
        )
        if is_ws:
            cache = self.__dict__.setdefault("_c2a_tracked_funcs", {})
            if name_or_ordinal not in cache:
                cache[name_or_ordinal] = _TrackedCFuncPtr(
                    fn, f"{os.path.basename(lib_name)}:{name_or_ordinal}"
                )
            return cache[name_or_ordinal]
        return fn

    ctypes.CDLL.__getitem__ = _patched_cdll_getitem

    # 3. Hook torch.ops.load_library if torch is available
    try:
        import torch
        orig_load_lib = torch.ops.load_library

        def _patched_load_lib(path):
            before = set(dir(torch.ops))
            res = orig_load_lib(path)
            if path and _is_under(str(path), _WORKSPACE_ROOT):
                _LOADED_WORKSPACE_SOS.add(os.path.realpath(str(path)))
                after = set(dir(torch.ops)) - before
                for ns_name in after:
                    ns = getattr(torch.ops, ns_name, None)
                    if ns is None:
                        continue
                    for op_name in dir(ns):
                        if op_name.startswith("_"):
                            continue
                        try:
                            op = getattr(ns, op_name)
                            if callable(op):
                                setattr(ns, op_name, _wrap_so_callable(op, f"torch.ops.{ns_name}.{op_name}"))
                        except Exception:
                            pass
            return res

        torch.ops.load_library = _patched_load_lib
    except Exception:
        pass


def reset_call_count() -> None:
    """Reset runtime invocation counter after importing solution, before running operator cases."""
    global _HOOK_GEN, _SO_CALL_COUNT, _SO_CALL_TAGS
    _HOOK_GEN += 1
    _SO_CALL_COUNT = 0
    _SO_CALL_TAGS = []


def get_call_count() -> int:
    return _SO_CALL_COUNT


def check_runtime_invoked() -> tuple[bool, str]:
    if _SO_CALL_COUNT >= 1:
        tags = ",".join(_SO_CALL_TAGS[:4])
        msg = f"runtime .so invoked ({tags})"
        print(f"[C2A_RUNTIME_AC] ok=True msg={msg}", flush=True)
        return True, msg
    msg = "solution did not invoke compiled Ascend C extension (.so)"
    print(f"[C2A_RUNTIME_AC] ok=False msg={msg}", flush=True)
    return False, msg

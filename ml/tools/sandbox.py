"""Fail-closed Linux isolation for running *untrusted* Python.

The child gets new user, mount, PID and network namespaces, a size-limited
scratch tmpfs, read-only /usr, two harmless device nodes, no host home or
workspace mounts, a scrubbed environment and no capabilities. Resource limits
bound its CPU time, address space, output file size, processes and descriptors.
This requires unprivileged user namespaces and util-linux tools. If any setup
step fails, execution is unavailable; there is no host-process fallback.

Namespaces are defense in depth, not a VM or a substitute for a patched
kernel. Deploy behind authentication and stronger container/VM isolation for
adversarial multi-tenant workloads. On unsupported systems, fail closed.
"""
from __future__ import annotations

import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict

# This is fixed code. Paths and limits are positional arguments, never shell
# interpolated. A private PID namespace ensures killing its init also kills
# descendants which attempt to leave the original process group.
_LAUNCH = r'''set -eu
root=$1
script=$2
cpu=$3
mount --make-rprivate /
mount -t tmpfs -o size=64m,nosuid,nodev,noexec tmpfs "$root"
mkdir -p "$root/usr" "$root/dev" "$root/work" "$root/tmp" "$root/home"
ln -s usr/bin "$root/bin"
ln -s usr/lib "$root/lib"
ln -s usr/lib64 "$root/lib64"
mount --bind /usr "$root/usr"
mount -o remount,bind,ro "$root/usr"
touch "$root/dev/null" "$root/dev/urandom"
mount --bind /dev/null "$root/dev/null"
mount --bind /dev/urandom "$root/dev/urandom"
cp -- "$script" "$root/work/main.py"
# The marker must come from Python *after* chroot, privilege dropping, and
# resource limits succeed. A loader/exec failure is unavailable, not an
# alleged error in user code that never started.
exec /usr/sbin/chroot "$root" /usr/bin/setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs /usr/bin/prlimit --cpu="$cpu" --as=536870912 --fsize=1048576 --nproc=64 --nofile=64 -- /usr/bin/python3 -I -B -c 'import os,runpy,sys; os.write(2,b"VEYRA_NAMESPACE_READY\n"); sys.argv[0]="/work/main.py"; runpy.run_path("/work/main.py",run_name="__main__")'
'''
_MARKER = "VEYRA_NAMESPACE_READY\n"


def _support_problem() -> str | None:
    if os.name != "posix" or not Path("/proc/self/ns/user").exists():
        return "Linux user, mount, PID and network namespaces are required"
    for command in ("unshare", "mount", "sh"):
        if not shutil.which(command):
            return f"required isolation tool {command} is missing"
    for program in ("/usr/sbin/chroot", "/usr/bin/setpriv", "/usr/bin/prlimit", "/usr/bin/python3"):
        if not os.access(program, os.X_OK):
            return f"required isolation program {program} is missing"
    return None


def run_isolated_python(code: str, *, timeout_seconds: float = 10.0,
                        max_output_chars: int = 20000, stdin_text: str = "") -> Dict[str, Any]:
    """Run in a kernel namespace sandbox, returning explicit unavailability.

    stdout/stderr go to capped files, not unbounded pipes. The sandbox tmpfs
    and all nested mounts disappear with the mount namespace. The process
    group is killed on timeout. Only /usr is exposed, read-only; installing
    packages or accessing host/project files is intentionally unsupported.
    """
    start = time.monotonic()
    result: Dict[str, Any] = {"status": "unavailable", "exit_code": None,
        "stdout": "", "stderr": "", "timeout": False, "duration_seconds": 0.0,
        "execution": "Linux user/mount/PID/network namespaces; read-only /usr; bounded tmpfs; no capabilities",
        "isolation": "linux_namespaces", "provenance": "tool-assisted (isolated code execution)"}
    if not (0 < timeout_seconds <= 60) or not (0 < max_output_chars <= 1_000_000):
        raise ValueError("timeout must be in (0, 60] and output limit in [1, 1000000]")
    if len(code) > 100_000 or len(stdin_text) > 100_000:
        raise ValueError("code and stdin are each limited to 100000 characters")
    problem = _support_problem()
    if problem:
        result["stderr"] = f"Isolation unavailable: {problem}. Code was not run."
        return result
    with tempfile.TemporaryDirectory(prefix="veyra-isolation-") as tmp:
        base = Path(tmp)
        root = base / "root"
        root.mkdir()
        (base / "main.py").write_text(code, encoding="utf-8")
        (base / "stdin.txt").write_text(stdin_text, encoding="utf-8")
        # The launcher and mount tools run with a minimal, deterministic env.
        env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": "/tmp",
               "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TMPDIR": "/tmp",
               "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
        cmd = [shutil.which("unshare") or "unshare", "--user", "--map-root-user", "--mount",
               "--net", "--pid", "--fork", "--", "/bin/sh", "-c", _LAUNCH,
               "veyra-launcher", str(root), str(base / "main.py"), str(math.ceil(timeout_seconds) + 1)]
        with (base / "stdout").open("w+b") as out, (base / "stderr").open("w+b") as err, \
             (base / "stdin.txt").open("rb") as inp:
            try:
                proc = subprocess.Popen(cmd, stdin=inp, stdout=out, stderr=err, env=env,
                                        cwd=str(base), start_new_session=True)
                try:
                    proc.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    result["timeout"] = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
                result["exit_code"] = proc.returncode
            except OSError as exc:
                result["stderr"] = f"Isolation could not start: {exc}. Code was not run."
                result["duration_seconds"] = time.monotonic() - start
                return result
            out.seek(0)
            err.seek(0)
            output = out.read(max_output_chars + 1).decode("utf-8", errors="replace")
            error = err.read(max_output_chars + len(_MARKER) + 1).decode("utf-8", errors="replace")
            ready = error.startswith(_MARKER)
            if ready:
                error = error[len(_MARKER):]
            result["stdout"] = output[:max_output_chars]
            result["stderr"] = error[:max_output_chars]
            result["output_truncated"] = len(output) > max_output_chars or len(error) > max_output_chars
            if not ready:
                result["status"] = "unavailable"
                result["stderr"] = "Isolation setup failed; code was not run. " + result["stderr"]
            elif result["timeout"]:
                result["status"] = "timeout"
                result["stderr"] += f"\nExecution exceeded {timeout_seconds:g}s."
            else:
                result["status"] = "completed" if result["exit_code"] == 0 else "runtime_error"
    result["duration_seconds"] = time.monotonic() - start
    return result

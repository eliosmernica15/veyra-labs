#!/usr/bin/env python3
"""Print allowlisted CI diagnostics for a fixed, non-sensitive namespace probe.

No sandbox stdout, stderr, paths, environment, or test data are printed. The
instrumented follow-up only runs a fixed ``print(123)`` probe, never user code.
Its additional progress markers intentionally are not the sandbox readiness
marker, so the follow-up is used solely for stage/exit diagnostics.
"""
from __future__ import annotations

from ml.tools import sandbox

_CHECKS = {
    "unshare": "unshare:",
    "shell": "veyra-launcher:",
    "mount": "mount:",
    "copy": "cp:",
    "chroot": "chroot:",
    "setpriv": "setpriv:",
    "activate-capabilities": "activate capabilities",
    "apply-capabilities": "apply capabilities",
    "apply-bounding-set": "apply bounding set",
    "prlimit": "prlimit:",
    "python": "python3:",
    "failed-exec": "failed to execute",
    "proc-path": "/proc/",
    "prlimit-path": "/usr/bin/prlimit",
    "python-path": "/usr/bin/python3",
    "missing-file-or-loader": "No such file or directory",
    "missing-library": "error while loading shared libraries",
    "permission": "Permission denied",
    "not-permitted": "Operation not permitted",
}
_STAGES = (
    ("namespace-entered", "cpu=$3"),
    ("private-mount", "mount --make-rprivate /"),
    ("tmpfs-mounted", 'mount -t tmpfs -o size=64m,nosuid,nodev,noexec tmpfs "$root"'),
    ("root-layout", 'ln -s usr/lib64 "$root/lib64"'),
    ("usr-bound", 'mount --bind /usr "$root/usr"'),
    ("usr-readonly", 'mount -o remount,bind,ro "$root/usr"'),
    ("devices-bound", 'mount --bind /dev/urandom "$root/dev/urandom"'),
    ("script-copied", 'cp -- "$script" "$root/work/main.py"'),
    ("cap-metadata-prepared", 'cp -- /proc/sys/kernel/cap_last_cap "$root/proc/sys/kernel/cap_last_cap"'),
)
_ALL_PRIVILEGES = "--bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs"
# All variants run only the system's fixed /usr/bin/true, never submitted code.
_EXEC_PROBES = (
    ("chroot", "/usr/bin/true"),
    ("setpriv-default", "/usr/bin/setpriv /usr/bin/true"),
    ("setpriv-no-new-privs", "/usr/bin/setpriv --no-new-privs /usr/bin/true"),
    ("setpriv-bounding", "/usr/bin/setpriv --bounding-set=-all /usr/bin/true"),
    ("setpriv-inheritable", "/usr/bin/setpriv --inh-caps=-all /usr/bin/true"),
    ("setpriv-ambient", "/usr/bin/setpriv --ambient-caps=-all /usr/bin/true"),
    ("setpriv-all", f"/usr/bin/setpriv {_ALL_PRIVILEGES} /usr/bin/true"),
    ("prlimit", f'/usr/bin/setpriv {_ALL_PRIVILEGES} /usr/bin/prlimit --cpu="$cpu" '
                '--as=536870912 --fsize=1048576 --nproc=64 --nofile=64 -- /usr/bin/true'),
)


def _reasons(stderr: str) -> str:
    return ",".join(name for name, text in _CHECKS.items() if text in stderr) or "none-detected"


def main() -> int:
    probe = sandbox.run_isolated_python("print(123)", timeout_seconds=5)
    status = probe["status"] if probe["status"] in {"completed", "unavailable", "timeout", "runtime_error"} else "unexpected"
    print("::notice title=Isolation probe::status={} output_ok={} timeout={} exit={} reasons={}".format(
        status, probe["stdout"].strip() == "123", bool(probe["timeout"]), probe["exit_code"], _reasons(probe["stderr"])))
    if status != "unavailable":
        return 0

    original = sandbox._LAUNCH
    instrumented = original
    for name, line in _STAGES:
        if instrumented.count(line + "\n") != 1:
            print("::notice title=Isolation stage::instrumentation-mismatch")
            return 0
        instrumented = instrumented.replace(line + "\n", line + "\nprintf 'VEYRA_PROBE_{}\\n' >&2\n".format(name), 1)
    try:
        sandbox._LAUNCH = instrumented
        detail = sandbox.run_isolated_python("print(123)", timeout_seconds=5)
    finally:
        sandbox._LAUNCH = original
    last = next((name for name, _ in reversed(_STAGES) if "VEYRA_PROBE_" + name + "\n" in detail["stderr"]), "not-entered")
    print("::notice title=Isolation stage::last={} exit={} reasons={}".format(last, detail["exit_code"], _reasons(detail["stderr"])))
    if last != "cap-metadata-prepared" or detail["exit_code"] != 127:
        return 0
    lines = [line for line in original.splitlines() if line.startswith('exec /usr/sbin/chroot "$root" ')]
    if len(lines) != 1 or instrumented.count(lines[0]) != 1:
        print("::notice title=Isolation exec probe::instrumentation-mismatch")
        return 0
    try:
        for name, command in _EXEC_PROBES:
            sandbox._LAUNCH = instrumented.replace(lines[0], 'exec /usr/sbin/chroot "$root" ' + command, 1)
            stage = sandbox.run_isolated_python("print(123)", timeout_seconds=5)
            print("::notice title=Isolation exec probe::stage={} exit={} reasons={}".format(
                name, stage["exit_code"], _reasons(stage["stderr"])))
    finally:
        sandbox._LAUNCH = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

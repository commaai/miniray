import ctypes
import grp
import json
import os
import signal
import sys
import time
from itertools import count
from pathlib import Path

CGROUP_DELETE_RETRIES = 5
CLONE_INTO_CGROUP = 0x200000000
SYS_CLONE3 = 435


class _CloneArgs(ctypes.Structure):
  _fields_ = [(f, ctypes.c_uint64) for f in (
    "flags", "pidfd", "child_tid", "parent_tid", "exit_signal",
    "stack", "stack_size", "tls", "set_tid", "set_tid_size", "cgroup",
  )]

def _get_cgroup_path(name: str) -> Path:
  return Path("/sys/fs/cgroup") / name


def _get_numa_cpu_list(numa_node):
  with Path(f"/sys/devices/system/node/node{numa_node}/cpulist").open("r") as f:
    return f.read().strip()


def _validate_permissions(cgroup_path: Path):
  user_id = os.getuid()
  if user_id != 0 and cgroup_path.stat().st_uid != user_id:
    raise Exception(f"VALIDATION FAILED: cgroup {cgroup_path} not owned by {user_id}")


def cgroup_delete(name: str, recursive: bool=False) -> None:
  cgroup_path = _get_cgroup_path(name)
  if cgroup_path.is_dir():
    if recursive:
      for de in cgroup_path.iterdir():
        if de.is_dir():
          cgroup_delete(f"{name}/{de.name}", recursive)
    cgroup_path.rmdir()


def cgroup_create(name: str) -> None:
  cgroup_path = _get_cgroup_path(name)
  if cgroup_path.is_dir():
    _validate_permissions(cgroup_path)
    return
  try:
    cgroup_path.mkdir(mode=0o755)
  except PermissionError as e:
    raise PermissionError(
      f"could not create cgroup, manually create with:\nsudo mkdir -p {cgroup_path} "
      f"&& sudo chown $USER:$USER {cgroup_path}") from e


def cgroup_set_numa_nodes(name: str, numa_nodes: list[int]) -> None:
  cgroup_path = _get_cgroup_path(name)
  cpu_lists = [_get_numa_cpu_list(node) for node in numa_nodes]
  with (cgroup_path / "cpuset.cpus").open("w") as f:
    f.write(",".join(cpu_lists))
  with (cgroup_path / "cpuset.mems").open("w") as f:
    f.write(",".join(map(str, numa_nodes)))


def cgroup_set_subcontrollers(name: str, controllers: list[str]) -> None:
  cgroup_path = _get_cgroup_path(name)
  with (cgroup_path / "cgroup.subtree_control").open("w") as f:
    f.write(" ".join(f"+{c}" for c in controllers))


def cgroup_set_memory_limit(name: str, limit_in_bytes: int) -> None:
  cgroup_path = _get_cgroup_path(name)
  with (cgroup_path / "memory.max").open("w") as f:
    f.write(str(limit_in_bytes or "max"))
  with (cgroup_path / "memory.swap.max").open("w") as f:
    f.write("0")


def cgroup_kill(name: str) -> None:
  cgroup_path = _get_cgroup_path(name)
  with (cgroup_path / "cgroup.kill").open("w") as f:
    f.write("1")


def cgroup_is_populated(name: str) -> bool:
  events = (_get_cgroup_path(name) / "cgroup.events").read_text()
  fields = dict(line.split() for line in events.splitlines())
  return fields["populated"] == "1"


def cgroup_clear_all_children(name: str) -> None:
  cgroup_path = _get_cgroup_path(name)
  cgroup_kill(name)
  for de in cgroup_path.iterdir():
    if de.is_dir():
      child_cgroup = f"{name}/{de.name}"
      for attempt in count():
        try:
          cgroup_delete(child_cgroup, recursive=True)
          break
        except OSError as e:
          if e.errno != 16 or attempt >= CGROUP_DELETE_RETRIES:  # errno 16 = device or resource busy, try again
            raise
          time.sleep(1)


def cgroup_exec_args(
  name: str, uid: int, gid: int, extra_groups: list[str], env_file: Path, cmd: list[str],
) -> list[str]:
  extra_gids = ",".join(str(grp.getgrnam(g).gr_gid) for g in extra_groups)
  return [sys.executable, "-IS", str(Path(__file__).resolve()), str(_get_cgroup_path(name)),
          str(uid), str(gid), extra_gids, str(env_file), *cmd]


def _cgroup_exec(cg: str, uid: int, gid: int, extra_gids: list[int], env_file: str, cmd: list[str]) -> None:
  env_path = Path(env_file)
  env = json.loads(env_path.read_text())
  env_path.unlink(missing_ok=True)
  cgfd = os.open(cg, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
  libc = ctypes.CDLL(None, use_errno=True)
  libc.syscall.restype = ctypes.c_long
  cargs = _CloneArgs(flags=CLONE_INTO_CGROUP, exit_signal=signal.SIGCHLD, cgroup=cgfd)
  pid = libc.syscall(ctypes.c_long(SYS_CLONE3), ctypes.byref(cargs), ctypes.c_size_t(ctypes.sizeof(cargs)))
  if pid < 0:
    raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
  if pid == 0:
    try:
      signal.signal(signal.SIGPIPE, signal.SIG_DFL)
      signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
      os.setgroups(extra_gids)
      os.setgid(gid)
      os.setuid(uid)
      os.execve(cmd[0], cmd, env)
    except BaseException as e:
      sys.stderr.write(f"{type(e).__name__}: {e}\n")
      sys.stderr.flush()
    finally:
      os._exit(127)
  libc.prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE=0
  os.close(cgfd)
  os.close(0)
  signal.signal(signal.SIGTERM, signal.SIG_IGN)
  _, st = os.waitpid(pid, 0)
  if os.WIFSIGNALED(st):
    sig = os.WTERMSIG(st)
    if sig != signal.SIGKILL:
      signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)
    os._exit(128 + sig)
  os._exit(os.WEXITSTATUS(st))


if __name__ == "__main__":
  _cg, _uid, _gid, _extra, _env_file, *_cmd = sys.argv[1:]
  _cgroup_exec(_cg, int(_uid), int(_gid), [int(g) for g in _extra.split(",") if g], _env_file, _cmd)

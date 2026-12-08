import ctypes
import grp
import os
import signal
import subprocess
import time
from itertools import count
from pathlib import Path
from typing import BinaryIO

CGROUP_DELETE_RETRIES = 5
POSIX_SPAWN_SETSIGDEF = 0x04
POSIX_SPAWN_SETSID = 0x80
POSIX_SPAWN_SETCGROUP = 0x100

_libc = ctypes.CDLL(None)


def _check(err: int) -> None:
  if err != 0:
    raise OSError(err, os.strerror(err))


def _c_str_array(items: list[str]):
  arr = (ctypes.c_char_p * (len(items) + 1))()
  for i, s in enumerate(items):
    arr[i] = os.fsencode(s)
  return arr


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


class CgroupProcess:
  def __init__(self, pid: int, args: list[str], stdin: BinaryIO):
    self.pid = pid
    self.args = args
    self.stdin: BinaryIO | None = stdin
    self.returncode: int | None = None

  def poll(self) -> int | None:
    if self.returncode is None:
      pid, status = os.waitpid(self.pid, os.WNOHANG)
      if pid == self.pid:
        self.returncode = os.waitstatus_to_exitcode(status)
    return self.returncode

  def wait(self, timeout: float | None = None) -> int:
    if timeout is None and self.returncode is None:
      _, status = os.waitpid(self.pid, 0)
      self.returncode = os.waitstatus_to_exitcode(status)
      return self.returncode
    deadline = time.monotonic() + (timeout or 0)
    while self.poll() is None:
      if time.monotonic() >= deadline:
        raise subprocess.TimeoutExpired(self.args, timeout or 0)
      time.sleep(0.01)
    assert self.returncode is not None
    return self.returncode


def cgroup_spawn(
  name: str, args: list[str], *, user: int, group: int, extra_groups: list[str],
  cwd: str, env: dict[str, str], stdout: BinaryIO, stderr: BinaryIO,
) -> CgroupProcess:
  extra_gids = ",".join(str(grp.getgrnam(g).gr_gid) for g in extra_groups)
  cmd = ["/usr/bin/setpriv", f"--reuid={user}", f"--regid={group}",
         f"--groups={extra_gids}" if extra_gids else "--clear-groups", "--", *args]
  envp = [f"{k}={v}" for k, v in env.items()]

  attr = (ctypes.c_uint64 * 64)()
  actions = (ctypes.c_uint64 * 16)()
  sigset = (ctypes.c_uint64 * 16)()
  cgfd = os.open(_get_cgroup_path(name), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
  r_fd, w_fd = os.pipe()
  _check(_libc.posix_spawnattr_init(attr))
  _check(_libc.posix_spawn_file_actions_init(actions))
  try:
    _libc.sigemptyset(sigset)
    for sig in (signal.SIGPIPE, signal.SIGXFSZ, signal.SIGXCPU):
      _libc.sigaddset(sigset, int(sig))
    _check(_libc.posix_spawnattr_setsigdefault(attr, sigset))
    _check(_libc.posix_spawnattr_setcgroup_np(attr, cgfd))
    _check(_libc.posix_spawnattr_setflags(
      attr, ctypes.c_short(POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSID | POSIX_SPAWN_SETCGROUP)))

    _check(_libc.posix_spawn_file_actions_adddup2(actions, r_fd, 0))
    _check(_libc.posix_spawn_file_actions_adddup2(actions, stdout.fileno(), 1))
    _check(_libc.posix_spawn_file_actions_adddup2(actions, stderr.fileno(), 2))
    _check(_libc.posix_spawn_file_actions_addclosefrom_np(actions, 3))
    _check(_libc.posix_spawn_file_actions_addchdir_np(actions, os.fsencode(cwd)))

    pid = ctypes.c_int()
    _check(_libc.posix_spawn(
      ctypes.byref(pid), os.fsencode(cmd[0]), actions, attr, _c_str_array(cmd), _c_str_array(envp)))
  except BaseException:
    os.close(w_fd)
    raise
  finally:
    os.close(r_fd)
    os.close(cgfd)
    _libc.posix_spawn_file_actions_destroy(actions)
    _libc.posix_spawnattr_destroy(attr)

  return CgroupProcess(pid.value, args, os.fdopen(w_fd, "wb"))

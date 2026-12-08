import ctypes
import grp
import os
import signal
import socket
import subprocess
import sys
import time
from itertools import count
from multiprocessing.connection import Connection
from pathlib import Path

CGROUP_DELETE_RETRIES = 5
CLONE_PARENT = 0x00008000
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


def cgroup_add_pid(name: str, pid: int) -> None:
  cgroup_path = _get_cgroup_path(name)
  with (cgroup_path / "cgroup.procs").open("w") as f:
    f.write(str(pid))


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
  def __init__(self, pid: int):
    self.pid = pid
    self.returncode: int | None = None

  def poll(self) -> int | None:
    if self.returncode is None:
      wpid, status = os.waitpid(self.pid, os.WNOHANG)
      if wpid == self.pid:
        self.returncode = os.waitstatus_to_exitcode(status)
    return self.returncode

  def wait(self, timeout: float = 1.0) -> int:
    deadline = time.perf_counter() + timeout
    while self.poll() is None:
      if time.perf_counter() >= deadline:
        raise subprocess.TimeoutExpired(cmd=str(self.pid), timeout=timeout)
      time.sleep(0.01)
    assert self.returncode is not None
    return self.returncode


class CgroupSpawner:
  def __init__(self):
    p_sock, c_sock = socket.socketpair()
    self._proc = subprocess.Popen(
      [sys.executable, str(Path(__file__).resolve()), str(c_sock.fileno())],
      stdin=subprocess.DEVNULL, pass_fds=(c_sock.fileno(),), start_new_session=True,
    )
    c_sock.close()
    self._conn = Connection(p_sock.detach())

  def popen(
    self, cgroup: str, args: list[str], *, user: int, group: int, extra_groups: list[str],
    cwd: str, env: dict[str, str], stdin: Path, stdout: Path, stderr: Path,
  ) -> CgroupProcess:
    self._conn.send((
      str(_get_cgroup_path(cgroup)), args, cwd, env, user, group,
      [grp.getgrnam(g).gr_gid for g in extra_groups], str(stdin), str(stdout), str(stderr),
    ))
    pid, err = self._conn.recv()
    if err:
      if pid: os.waitpid(pid, 0)
      raise OSError(err)
    return CgroupProcess(pid)

  def close(self) -> None:
    self._conn.close()
    self._proc.wait(timeout=5)


def _spawner_loop(fd: int) -> None:
  os.set_inheritable(fd, False)
  conn = Connection(fd)
  libc = ctypes.CDLL(None, use_errno=True)
  libc.syscall.restype = ctypes.c_long
  while True:
    try:
      cg, args, cwd, env, uid, gid, extra_gids, stdin_p, stdout_p, stderr_p = conn.recv()
    except EOFError:
      break
    cgfd = os.open(cg, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    err_r, err_w = os.pipe()
    cargs = _CloneArgs(flags=CLONE_PARENT | CLONE_INTO_CGROUP, cgroup=cgfd)
    pid = libc.syscall(ctypes.c_long(SYS_CLONE3), ctypes.byref(cargs), ctypes.c_size_t(ctypes.sizeof(cargs)))
    if pid == 0:
      try:
        os.close(err_r)
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
        for target, path, flags in (
          (0, stdin_p, os.O_RDONLY),
          (1, stdout_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC),
          (2, stderr_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC),
        ):
          f = os.open(path, flags, 0o644)
          os.dup2(f, target)
          if f != target: os.close(f)
        os.setsid()
        os.chdir(cwd)
        os.setgroups(extra_gids)
        os.setgid(gid)
        os.setuid(uid)
        os.execve(args[0], args, env)
      except BaseException as e:
        os.write(err_w, f"{type(e).__name__}: {e}".encode()[:4096])
      finally:
        os._exit(127)
    os.close(cgfd)
    os.close(err_w)
    err = f"clone3: {os.strerror(ctypes.get_errno())}" if pid < 0 else os.read(err_r, 4096).decode(errors="replace")
    os.close(err_r)
    conn.send((max(pid, 0), err))


if __name__ == "__main__":
  _spawner_loop(int(sys.argv[1]))

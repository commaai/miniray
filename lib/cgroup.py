import array
import ctypes
import grp
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from itertools import count
from pathlib import Path
from typing import BinaryIO, Optional

CGROUP_DELETE_RETRIES = 5
CLONE_PARENT = 0x00008000
CLONE_INTO_CGROUP = 0x200000000
SYS_CLONE3 = 435


class _CloneArgs(ctypes.Structure):
  _fields_ = [
    ("flags", ctypes.c_uint64),
    ("pidfd", ctypes.c_uint64),
    ("child_tid", ctypes.c_uint64),
    ("parent_tid", ctypes.c_uint64),
    ("exit_signal", ctypes.c_uint64),
    ("stack", ctypes.c_uint64),
    ("stack_size", ctypes.c_uint64),
    ("tls", ctypes.c_uint64),
    ("set_tid", ctypes.c_uint64),
    ("set_tid_size", ctypes.c_uint64),
    ("cgroup", ctypes.c_uint64),
  ]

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


def cgroup_set_numa_nodes(name: str, numa_nodes: Iterable[int]) -> None:
  cgroup_path = _get_cgroup_path(name)
  nodes = list(numa_nodes)
  cpu_lists = [_get_numa_cpu_list(node) for node in nodes]
  with (cgroup_path / "cpuset.cpus").open("w") as f:
    f.write(",".join(cpu_lists))
  with (cgroup_path / "cpuset.mems").open("w") as f:
    f.write(",".join(map(str, nodes)))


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


def _recv_exact(sock: socket.socket, n: int) -> bytes:
  buf = bytearray()
  while len(buf) < n:
    chunk = sock.recv(n - len(buf))
    if not chunk:
      raise EOFError("cgroup spawner socket closed")
    buf.extend(chunk)
  return bytes(buf)


def _send_msg(sock: socket.socket, obj: dict) -> None:
  data = json.dumps(obj).encode()
  sock.sendall(struct.pack("!I", len(data)) + data)


class CgroupProcess:
  def __init__(self, pid: int, stdin: BinaryIO):
    self.pid = pid
    self.stdin: Optional[BinaryIO] = stdin
    self.returncode: Optional[int] = None

  def poll(self) -> Optional[int]:
    if self.returncode is not None:
      return self.returncode
    wpid, status = os.waitpid(self.pid, os.WNOHANG)
    if wpid == self.pid:
      self.returncode = os.waitstatus_to_exitcode(status)
    return self.returncode

  def wait(self, timeout: Optional[float] = None) -> int:
    if self.returncode is not None:
      return self.returncode
    if timeout is None:
      _, status = os.waitpid(self.pid, 0)
      self.returncode = os.waitstatus_to_exitcode(status)
      return self.returncode
    deadline = time.perf_counter() + timeout
    while True:
      rc = self.poll()
      if rc is not None:
        return rc
      if time.perf_counter() >= deadline:
        raise subprocess.TimeoutExpired(cmd=str(self.pid), timeout=timeout)
      time.sleep(0.01)


# Single-threaded helper so clone3(CLONE_INTO_CGROUP | CLONE_PARENT) avoids
# writing cgroup.procs (global rwsem write lock) and stays deadlock-free.
class CgroupSpawner:
  def __init__(self):
    self._sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    self._proc = subprocess.Popen(
      [sys.executable, str(Path(__file__).resolve()), str(child_sock.fileno())],
      stdin=subprocess.DEVNULL,
      pass_fds=(child_sock.fileno(),),
      start_new_session=True,
    )
    child_sock.close()

  def popen(
    self,
    cgroup_name: str,
    args: Sequence[str],
    *,
    user: Optional[int],
    group: Optional[int],
    extra_groups: Optional[Sequence[str | int]],
    cwd: str,
    env: dict[str, str],
    stdout: BinaryIO,
    stderr: BinaryIO,
  ) -> CgroupProcess:
    extra_gids = (
      [grp.getgrnam(g).gr_gid if isinstance(g, str) else g for g in extra_groups]
      if extra_groups is not None else None
    )
    payload = json.dumps({
      "cgroup": str(_get_cgroup_path(cgroup_name)),
      "args": list(args),
      "cwd": cwd,
      "env": env,
      "uid": user,
      "gid": group,
      "extra_gids": extra_gids,
    }).encode()

    stdin_r, stdin_w = os.pipe()
    try:
      try:
        self._sock.sendmsg(
          [struct.pack("!I", len(payload))],
          [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [stdin_r, stdout.fileno(), stderr.fileno()]))],
        )
        self._sock.sendall(payload)
      finally:
        os.close(stdin_r)

      (resp_len,) = struct.unpack("!I", _recv_exact(self._sock, 4))
      resp = json.loads(_recv_exact(self._sock, resp_len))
      if "error" in resp:
        if "pid" in resp:
          os.waitpid(resp["pid"], 0)
        raise OSError(resp["error"])
      return CgroupProcess(resp["pid"], os.fdopen(stdin_w, "wb"))
    except BaseException:
      os.close(stdin_w)
      raise

  def close(self) -> None:
    self._sock.close()
    self._proc.wait(timeout=5)


def _spawner_loop(sock_fd: int) -> None:
  os.set_inheritable(sock_fd, False)
  sock = socket.socket(fileno=sock_fd)
  libc = ctypes.CDLL(None, use_errno=True)
  libc.syscall.restype = ctypes.c_long

  while True:
    fds: list[int] = []
    hdr, ancdata, _, _ = sock.recvmsg(4, socket.CMSG_SPACE(3 * array.array("i").itemsize), socket.MSG_CMSG_CLOEXEC)
    if not hdr:
      break
    if len(hdr) < 4:
      hdr += _recv_exact(sock, 4 - len(hdr))
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
      if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
        a = array.array("i")
        a.frombytes(cmsg_data[:len(cmsg_data) - (len(cmsg_data) % a.itemsize)])
        fds.extend(a)
    (payload_len,) = struct.unpack("!I", hdr)
    req = json.loads(_recv_exact(sock, payload_len))

    stdin_fd, stdout_fd, stderr_fd = fds
    cgfd = err_r = err_w = -1
    try:
      cgfd = os.open(req["cgroup"], os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
      err_r, err_w = os.pipe()
      cargs = _CloneArgs(flags=CLONE_PARENT | CLONE_INTO_CGROUP, exit_signal=0, cgroup=cgfd)
      pid = libc.syscall(ctypes.c_long(SYS_CLONE3), ctypes.byref(cargs), ctypes.c_size_t(ctypes.sizeof(cargs)))
      if pid < 0:
        err = ctypes.get_errno()
        _send_msg(sock, {"error": f"clone3 failed: {os.strerror(err)}"})
        continue
      if pid == 0:
        try:
          os.close(err_r)
          os.close(cgfd)
          signal.signal(signal.SIGPIPE, signal.SIG_DFL)
          signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
          os.dup2(stdin_fd, 0)
          os.dup2(stdout_fd, 1)
          os.dup2(stderr_fd, 2)
          os.setsid()
          os.chdir(req["cwd"])
          if req["extra_gids"] is not None:
            os.setgroups(req["extra_gids"])
          if req["gid"] is not None:
            os.setgid(req["gid"])
          if req["uid"] is not None:
            os.setuid(req["uid"])
          os.execve(req["args"][0], req["args"], req["env"])
        except BaseException as e:
          os.write(err_w, f"{type(e).__name__}: {e}".encode()[:4096])
        finally:
          os._exit(127)

      os.close(err_w)
      err_w = -1
      err_chunks = []
      while True:
        chunk = os.read(err_r, 4096)
        if not chunk:
          break
        err_chunks.append(chunk)
      if err_chunks:
        _send_msg(sock, {"pid": pid, "error": b"".join(err_chunks).decode(errors="replace")})
      else:
        _send_msg(sock, {"pid": pid})
    except BaseException as e:
      _send_msg(sock, {"error": f"{type(e).__name__}: {e}"})
    finally:
      for fd in (cgfd, err_r, err_w, stdin_fd, stdout_fd, stderr_fd):
        if fd >= 0:
          os.close(fd)


if __name__ == "__main__":
  _spawner_loop(int(sys.argv[1]))

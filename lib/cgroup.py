import ctypes
import os
import subprocess
import tempfile
import time
from functools import cache
from itertools import count
from pathlib import Path

CGROUP_DELETE_RETRIES = 5


@cache
def cgroup_spawn_init():
  with tempfile.TemporaryDirectory() as d:
    so = Path(d) / "cgspawn.so"
    subprocess.run(
      ["/usr/bin/cc", "-O2", "-shared", "-fPIC", str(Path(__file__).with_name("_cgspawn.c")), "-o", str(so)],
      env={"PATH": "/usr/bin:/bin"}, check=True,
    )
    fn = ctypes.CDLL(str(so)).cgspawn
  strv = ctypes.POINTER(ctypes.c_char_p)
  fn.argtypes = [ctypes.c_int, strv, strv, ctypes.c_char_p, ctypes.c_uint, ctypes.c_uint,
                 ctypes.c_int, ctypes.POINTER(ctypes.c_uint), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
  fn.restype = ctypes.c_int
  return fn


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


# This is done so we dont have to move procs into cgroups triggering global locks.
# THis can avoided on newer kernel versions without spawn_into
class CgroupPopen(subprocess.Popen):
  def __init__(self, *args, cgroup: str, **kwargs):
    self._cgroup = cgroup
    super().__init__(*args, **kwargs)

  def _execute_child(self, args, executable, preexec_fn, close_fds, pass_fds, cwd, env,
                     startupinfo, creationflags, shell, p2cread, p2cwrite, c2pread, c2pwrite,
                     errread, errwrite, restore_signals, gid, gids, uid, umask,
                     start_new_session, process_group):
    if (executable or preexec_fn or not close_fds or pass_fds or shell or not restore_signals
        or umask != -1 or process_group != -1):
      raise NotImplementedError("Unsupported CgroupPopen option")
    args = [args] if isinstance(args, (str, bytes, os.PathLike)) else list(args)
    env = os.environ if env is None else env
    argv = (ctypes.c_char_p * (len(args) + 1))(*map(os.fsencode, args), None)
    envp = (ctypes.c_char_p * (len(env) + 1))(*(os.fsencode(k) + b"=" + os.fsencode(v) for k, v in env.items()), None)
    ngroups, gids_arr = (-1, None) if gids is None else (len(gids), (ctypes.c_uint * len(gids))(*gids))
    cgfd = os.open(_get_cgroup_path(self._cgroup), os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
      pid = cgroup_spawn_init()(
        cgfd, argv, envp, os.fsencode(cwd) if cwd is not None else None,
        0xFFFFFFFF if uid is None else uid, 0xFFFFFFFF if gid is None else gid,
        ngroups, gids_arr, int(start_new_session), p2cread, c2pwrite, errwrite,
      )
    finally:
      os.close(cgfd)
    if pid < 0:
      raise OSError(-pid, os.strerror(-pid), args[0])
    self.pid = pid
    self._child_created = True
    self._close_pipe_fds(p2cread, p2cwrite, c2pread, c2pwrite, errread, errwrite)  # ty: ignore

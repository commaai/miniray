def spawn(
  cgroup_fd: int, argv: list[str], envp: list[str], cwd: str,
  uid: int, gid: int, groups: list[int],
  stdin_fd: int, stdout_fd: int, stderr_fd: int,
) -> int: ...

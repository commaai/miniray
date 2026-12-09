#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/close_range.h>
#include <linux/sched.h>
#include <signal.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

int cgspawn(int cgroup_fd, char **argv, char **envp, const char *cwd, unsigned uid, unsigned gid,
            int ngroups, const unsigned *groups, int start_new_session, int in, int out, int err) {
  struct clone_args ca = {
    .flags = CLONE_INTO_CGROUP | CLONE_CLEAR_SIGHAND, .exit_signal = SIGCHLD, .cgroup = (uint64_t)cgroup_fd,
  };
  int p[2], e = 0;
  if (pipe2(p, O_CLOEXEC) < 0) return -errno;
  pid_t pid = syscall(SYS_clone3, &ca, sizeof(ca));
  if (pid == 0) {
    signal(SIGPIPE, SIG_DFL);
    signal(SIGXFSZ, SIG_DFL);
    signal(SIGXCPU, SIG_DFL);
    if ((!start_new_session || setsid() >= 0) &&
        (in < 0 || dup2(in, 0) >= 0) && (out < 0 || dup2(out, 1) >= 0) && (err < 0 || dup2(err, 2) >= 0) &&
        syscall(SYS_close_range, 3U, ~0U, CLOSE_RANGE_CLOEXEC) >= 0 &&
        (!cwd || chdir(cwd) >= 0) &&
        (ngroups < 0 || syscall(SYS_setgroups, ngroups, groups) >= 0) &&
        (gid == ~0U || syscall(SYS_setresgid, gid, gid, gid) >= 0) &&
        (uid == ~0U || syscall(SYS_setresuid, uid, uid, uid) >= 0))
      execve(argv[0], argv, envp);
    e = errno;
    while (write(p[1], &e, sizeof(e)) < 0 && errno == EINTR) {}
    _exit(127);
  }
  if (pid < 0) e = errno;
  close(p[1]);
  if (pid > 0) {
    ssize_t r;
    while ((r = read(p[0], &e, sizeof(e))) < 0 && errno == EINTR) {}
    if (r < 0) e = errno;
    else if (r > 0 && r != (ssize_t)sizeof(e)) e = EIO;
    if (e) {
      if (r != (ssize_t)sizeof(e)) kill(pid, SIGKILL);
      while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {}
    }
  }
  close(p[0]);
  return e ? -e : pid;
}

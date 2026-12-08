#define _GNU_SOURCE
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/close_range.h>
#include <linux/sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

_Noreturn static void child_fail(int errfd, int err) {
  while (write(errfd, &err, sizeof(err)) < 0 && errno == EINTR) {}
  _exit(127);
}

static char **seq_to_cstr_array(PyObject *seq, PyObject ***refs_out, Py_ssize_t *len_out) {
  PyObject *fast = PySequence_Fast(seq, "expected a sequence");
  if (!fast) return NULL;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  PyObject **refs = n > 0 ? calloc((size_t)n, sizeof(PyObject *)) : NULL;
  char **arr = calloc((size_t)(n + 1), sizeof(char *));
  if ((n > 0 && !refs) || !arr) {
    free(refs);
    free(arr);
    Py_DECREF(fast);
    PyErr_NoMemory();
    return NULL;
  }
  for (Py_ssize_t i = 0; i < n; i++) {
    PyObject *b = NULL;
    if (!PyUnicode_FSConverter(PySequence_Fast_GET_ITEM(fast, i), &b)) goto fail;
    refs[i] = b;
    char *s = NULL;
    Py_ssize_t slen = 0;
    if (PyBytes_AsStringAndSize(b, &s, &slen) < 0) goto fail;
    if (memchr(s, '\0', (size_t)slen) != NULL) {
      PyErr_SetString(PyExc_ValueError, "embedded null byte");
      goto fail;
    }
    arr[i] = s;
  }
  Py_DECREF(fast);
  *refs_out = refs;
  *len_out = n;
  return arr;

fail:
  for (Py_ssize_t i = 0; i < n; i++) Py_XDECREF(refs[i]);
  free(refs);
  free(arr);
  Py_DECREF(fast);
  return NULL;
}

static int seq_to_gids(PyObject *seq, gid_t **gids_out, size_t *ngids_out) {
  PyObject *fast = PySequence_Fast(seq, "groups must be a sequence");
  if (!fast) return -1;
  Py_ssize_t n = PySequence_Fast_GET_SIZE(fast);
  gid_t *gids = n > 0 ? calloc((size_t)n, sizeof(gid_t)) : NULL;
  if (n > 0 && !gids) {
    Py_DECREF(fast);
    PyErr_NoMemory();
    return -1;
  }
  for (Py_ssize_t i = 0; i < n; i++) {
    unsigned long v = PyLong_AsUnsignedLong(PySequence_Fast_GET_ITEM(fast, i));
    if (v == (unsigned long)-1 && PyErr_Occurred()) {
      free(gids);
      Py_DECREF(fast);
      return -1;
    }
    if (v > (unsigned long)UINT32_MAX) {
      free(gids);
      Py_DECREF(fast);
      PyErr_SetString(PyExc_OverflowError, "gid out of range");
      return -1;
    }
    gids[i] = (gid_t)v;
  }
  Py_DECREF(fast);
  *gids_out = gids;
  *ngids_out = (size_t)n;
  return 0;
}

static void free_cstr_array(char **arr, PyObject **refs, Py_ssize_t n) {
  if (refs) {
    for (Py_ssize_t i = 0; i < n; i++) Py_XDECREF(refs[i]);
    free(refs);
  }
  free(arr);
}

static PyObject *cgspawn_spawn(PyObject *self, PyObject *args) {
  (void)self;
  int cgroup_fd, stdin_fd, stdout_fd, stderr_fd;
  PyObject *argv_obj, *envp_obj, *cwd_bytes = NULL, *groups_obj;
  unsigned int uid, gid;

  if (!PyArg_ParseTuple(
        args, "iOOO&IIOiii",
        &cgroup_fd, &argv_obj, &envp_obj,
        PyUnicode_FSConverter, &cwd_bytes,
        &uid, &gid, &groups_obj,
        &stdin_fd, &stdout_fd, &stderr_fd)) {
    return NULL;
  }

  PyObject **argv_refs = NULL, **envp_refs = NULL;
  char **argv = NULL, **envp = NULL;
  Py_ssize_t argc = 0, envc = 0;
  gid_t *gids = NULL;
  size_t ngids = 0;
  PyObject *ret = NULL;

  char *cwd = NULL;
  Py_ssize_t cwd_len = 0;
  if (PyBytes_AsStringAndSize(cwd_bytes, &cwd, &cwd_len) < 0) goto cleanup;
  if (memchr(cwd, '\0', (size_t)cwd_len) != NULL) {
    PyErr_SetString(PyExc_ValueError, "embedded null byte in cwd");
    goto cleanup;
  }
  if (cgroup_fd < 0 || stdin_fd < 0 || stdout_fd < 0 || stderr_fd < 0) {
    PyErr_SetString(PyExc_ValueError, "file descriptors must be non-negative");
    goto cleanup;
  }

  argv = seq_to_cstr_array(argv_obj, &argv_refs, &argc);
  if (!argv) goto cleanup;
  if (argc == 0) {
    PyErr_SetString(PyExc_ValueError, "argv must not be empty");
    goto cleanup;
  }
  envp = seq_to_cstr_array(envp_obj, &envp_refs, &envc);
  if (!envp) goto cleanup;
  if (seq_to_gids(groups_obj, &gids, &ngids) < 0) goto cleanup;

  int errpipe[2];
  if (pipe2(errpipe, O_CLOEXEC) < 0) {
    PyErr_SetFromErrno(PyExc_OSError);
    goto cleanup;
  }
  if (errpipe[1] <= 2) {
    int nfd = fcntl(errpipe[1], F_DUPFD_CLOEXEC, 3);
    close(errpipe[1]);
    if (nfd < 0) {
      close(errpipe[0]);
      PyErr_SetFromErrno(PyExc_OSError);
      goto cleanup;
    }
    errpipe[1] = nfd;
  }

  struct clone_args cargs;
  memset(&cargs, 0, sizeof(cargs));
  cargs.flags = CLONE_INTO_CGROUP | CLONE_CLEAR_SIGHAND;
  cargs.exit_signal = SIGCHLD;
  cargs.cgroup = (uint64_t)cgroup_fd;

  pid_t pid;
  int saved_errno = 0;
  int child_errno = 0;
  size_t got = 0;

  Py_BEGIN_ALLOW_THREADS
  pid = (pid_t)syscall(SYS_clone3, &cargs, sizeof(cargs));
  if (pid == 0) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = SIG_DFL;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGPIPE, &sa, NULL);
    sigaction(SIGXFSZ, &sa, NULL);
    sigaction(SIGXCPU, &sa, NULL);

    if (setsid() < 0) child_fail(errpipe[1], errno);

    int fds[3] = {stdin_fd, stdout_fd, stderr_fd};
    for (int i = 0; i < 3; i++) {
      for (int j = i + 1; j < 3; j++) {
        if (fds[j] == i) {
          int nfd = fcntl(fds[j], F_DUPFD_CLOEXEC, 3);
          if (nfd < 0) child_fail(errpipe[1], errno);
          fds[j] = nfd;
        }
      }
      if (fds[i] == i) {
        if (fcntl(i, F_SETFD, 0) < 0) child_fail(errpipe[1], errno);
      } else {
        if (dup2(fds[i], i) < 0) child_fail(errpipe[1], errno);
      }
    }

    if (syscall(SYS_close_range, 3U, ~0U, (unsigned int)CLOSE_RANGE_CLOEXEC) < 0)
      child_fail(errpipe[1], errno);

    if (chdir(cwd) < 0) child_fail(errpipe[1], errno);
    if (syscall(SYS_setgroups, ngids, gids) < 0) child_fail(errpipe[1], errno);
    if (syscall(SYS_setresgid, (gid_t)gid, (gid_t)gid, (gid_t)gid) < 0) child_fail(errpipe[1], errno);
    if (syscall(SYS_setresuid, (uid_t)uid, (uid_t)uid, (uid_t)uid) < 0) child_fail(errpipe[1], errno);

    execve(argv[0], argv, envp);
    child_fail(errpipe[1], errno);
  }

  saved_errno = errno;
  close(errpipe[1]);
  if (pid > 0) {
    char *buf = (char *)&child_errno;
    while (got < sizeof(child_errno)) {
      ssize_t r = read(errpipe[0], buf + got, sizeof(child_errno) - got);
      if (r < 0) {
        if (errno == EINTR) continue;
        break;
      }
      if (r == 0) break;
      got += (size_t)r;
    }
    if (got > 0) {
      int st;
      while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    }
  }
  close(errpipe[0]);
  Py_END_ALLOW_THREADS

  if (pid < 0) {
    errno = saved_errno;
    PyErr_SetFromErrno(PyExc_OSError);
  } else if (got > 0) {
    errno = (got == sizeof(child_errno)) ? child_errno : EIO;
    PyErr_SetFromErrno(PyExc_OSError);
  } else {
    ret = PyLong_FromLong((long)pid);
  }

cleanup:
  free(gids);
  free_cstr_array(envp, envp_refs, envc);
  free_cstr_array(argv, argv_refs, argc);
  Py_XDECREF(cwd_bytes);
  return ret;
}

static PyMethodDef cgspawn_methods[] = {
  {"spawn", cgspawn_spawn, METH_VARARGS, NULL},
  {NULL, NULL, 0, NULL},
};

static struct PyModuleDef cgspawn_module = {
  .m_base = PyModuleDef_HEAD_INIT,
  .m_name = "_miniray_cgspawn",
  .m_size = -1,
  .m_methods = cgspawn_methods,
};

PyMODINIT_FUNC PyInit__miniray_cgspawn(void) {
  return PyModule_Create(&cgspawn_module);
}

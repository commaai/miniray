from __future__ import annotations

import hashlib
import os
import pwd
import shutil
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Union

N_RETRIES = 5


def parse_uv_sync_stderr(stderr):
  if stderr is None: return ''
  stderr = stderr.decode('utf-8')
  errs = [line for line in stderr.split('\n') if line.startswith('error')] # filter out infos and warnings
  return '\n'.join(errs) if len(errs) else stderr

def base_venv_path(user_id: int):
  return Path(pwd.getpwuid(user_id).pw_dir) / ".job_venvs"

def pycache_dir_for_venv(venv_name: str, user_id: int) -> Path:
  return Path(f"/var/cache/miniray/pycache_{user_id}") / venv_name

def venv_name_for_codedir(codedir: str) -> str:
  project = Path(codedir).absolute()
  # Editable installs point at the checkout even when the dependencies are identical.
  h = hashlib.sha256(f"{project}\0{sys.implementation.name}\0{sys.version_info[:3]}".encode())
  for name in ("uv.lock", "pyproject.toml", ".python-version"):
    path = project / name
    if name == ".python-version" and not path.exists():
      continue
    h.update(b"\0" + path.read_bytes())
  return f"{project.name}_{h.hexdigest()[:16]}"

def sync_venv_cache(codedir: Union[str, Path], user_id: int, venv_name: str):
  venv_dir = base_venv_path(user_id) / venv_name
  # TODO: Try hardlink mode once the uv cache and job venvs share one writable mount.
  sync_cmd = [
    'uv', 'sync', '--project', codedir, '--frozen', '--link-mode', 'symlink',
    '--config-setting=--global-option=egg_info --egg-base /tmp',
  ]

  errs = []
  for i in range(N_RETRIES):
    try:
      subprocess.run(
        sync_cmd, env={**os.environ, 'UV_PROJECT_ENVIRONMENT': str(venv_dir)},
        user=user_id, check=True, capture_output=True)
      return venv_dir
    except subprocess.CalledProcessError as e:
      errs.append(f'try {i}: {parse_uv_sync_stderr(e.stderr)}')
      if i >=3:
        try:
          shutil.rmtree(venv_dir)
        except Exception:
          pass
  raise ValueError(f"Failed syncing venv={venv_dir} to {codedir} {N_RETRIES} times \n" + "\n".join(errs))


def prepare_venv(codedir: str, user_id: int) -> Path:
  name = venv_name_for_codedir(codedir)
  venv = base_venv_path(user_id) / name
  ready = venv / ".miniray-ready"
  if not ready.exists() or not (venv / "bin/python3").is_file():
    ready.unlink(missing_ok=True)
    sync_venv_cache(codedir, user_id, name)
    if name != venv_name_for_codedir(codedir):
      raise ValueError(f"Dependencies changed during uv sync for {codedir}")
  ready.touch()
  return venv


def cleanup_venvs(user_id: int, size: int, keep: set[Path]):
  entries = set(base_venv_path(user_id).glob("*/"))
  markers = (v / ".miniray-ready" for v in entries)
  recent = sorted((m for m in markers if m.exists()), key=lambda m: m.stat().st_mtime_ns)[-size:]
  for venv in entries - keep - {m.parent for m in recent}:
    try:
      shutil.rmtree(venv)
      shutil.rmtree(pycache_dir_for_venv(venv.name, user_id), ignore_errors=True)
    except OSError as e:
      print(f"[worker] failed to clean up {venv}: {e}")


class VenvCache:
  def __init__(self, user_id: int, size: int):
    self.user_id = user_id
    self.size = size
    self.executor = ThreadPoolExecutor(max_workers=1)
    self.jobs: dict[str, Future[Path]] = {}
    self.pending: dict[str, Future[Path]] = {}
    self.keep: set[Path] = set()

  def update(self, jobs: list[str], active: set[Path]):
    for job in self.jobs.keys() - set(jobs):
      del self.jobs[job]
    if any(not f.done() for f in self.pending.values()):
      return
    # A job can leave Redis while its last tasks are still running.
    keep = active | {f.result() for f in self.jobs.values() if not f.exception()}
    if self.pending or self.keep - keep:
      self.executor.submit(cleanup_venvs, self.user_id, self.size, keep)
    self.keep = keep
    self.pending.clear()

  def ready(self, job: str) -> bool:
    return job in self.jobs and self.jobs[job].done()

  def get(self, job: str, codedir: str) -> Path | None:
    if job not in self.jobs:
      # Only start one checkout at a time. Other jobs on it can share the same sync.
      if not self.pending:
        self.pending[codedir] = self.executor.submit(prepare_venv, codedir, self.user_id)
      if codedir not in self.pending:
        return None
      self.jobs[job] = self.pending[codedir]
    future = self.jobs[job]
    return future.result() if future.done() else None

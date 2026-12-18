from __future__ import annotations

import hashlib
import shutil
import sys
from typing import Union
from pathlib import Path
import subprocess
import pwd
import os
from lru import LRU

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

def sync_venv_cache(codedir: Union[str, Path], user_id: int, cached: set[str]):
  # Editable installs bind the environment to the checkout.
  project = Path(codedir).absolute()
  key = hashlib.sha256(f"{project}\0{sys.version_info[:3]}".encode())
  for name in ("uv.lock", "pyproject.toml", ".python-version"):
    if name != ".python-version" or (project / name).exists():
      key.update(b"\0" + (project / name).read_bytes())
  venv_dir = base_venv_path(user_id) / key.hexdigest()[:16]
  if venv_dir.name in cached:
    return venv_dir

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


def cleanup_venvs(user_id: int, keep_venvs: set[str]):
  base_dir = base_venv_path(user_id)
  if not base_dir.exists():
    return

  for venv in base_dir.iterdir():
    if venv.name not in keep_venvs:
      if venv.is_symlink():
        venv.unlink()
        continue
      shutil.rmtree(venv)
      shutil.rmtree(pycache_dir_for_venv(venv.name, user_id), ignore_errors=True)


def populate_venv_cache_from_disk(venv_cache: LRU[str, str], user_id: int) -> None:
  base_dir = base_venv_path(user_id)
  if not base_dir.exists():
    return
  links = (p for p in base_dir.iterdir() if p.is_symlink() and (p / 'bin/python3').is_file())
  entries = sorted(links, key=lambda p: p.lstat().st_mtime)
  for entry in entries[-venv_cache.get_size():]:
    venv_cache[entry.name] = str(entry.readlink())

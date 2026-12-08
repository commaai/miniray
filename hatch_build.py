import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CustomBuildHook(BuildHookInterface):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._tmpdir: str | None = None

  def initialize(self, version: str, build_data: dict) -> None:
    build_data["force_include"][str(Path(self.root) / "miniray/_miniray_cgspawn.pyi")] = "_miniray_cgspawn.pyi"
    if sys.platform != "linux":
      return
    self._tmpdir = tempfile.mkdtemp(prefix="miniray-cgspawn-")
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    out_name = f"_miniray_cgspawn{ext_suffix}"
    out_path = Path(self._tmpdir) / out_name
    cc = shlex.split(os.environ.get("CC", "cc"))
    include = sysconfig.get_path("include")
    src = Path(self.root) / "miniray/lib/_cgspawn.c"
    subprocess.run(
      [*cc, "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", f"-I{include}", str(src), "-o", str(out_path)],
      check=True,
    )
    build_data["force_include"][str(out_path)] = out_name
    build_data["pure_python"] = False
    build_data["infer_tag"] = True

  def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
    if self._tmpdir:
      shutil.rmtree(self._tmpdir, ignore_errors=True)
      self._tmpdir = None

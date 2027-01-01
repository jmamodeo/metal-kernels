# SPDX-License-Identifier: Apache-2.0
"""Build a macOS arm64 wheel that vendors a compiled ``.metallib``.

The sdist stays source-only. Wheel builds compile each registered ``.metal``
file with the Metal toolchain and tag the wheel for Apple silicon. Editable
installs skip that compile so a checkout can still be developed without a
prebuilt library.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

PLAT_NAME = "macosx_14_0_arm64"


def _is_macos_arm64() -> bool:
    return sys.platform == "darwin" and platform.machine() in {"arm64", "aarch64"}


def _require_macos_arm64() -> None:
    if not _is_macos_arm64():
        raise SystemExit(
            "metal-kernels wheels are built for macOS arm64. "
            "Build on Apple silicon, or install the published wheel."
        )


def _materialize_kernels(package_root: Path) -> Path:
    kernels = package_root / "kernels"
    if kernels.is_symlink():
        target = kernels.resolve()
        kernels.unlink()
        shutil.copytree(target, kernels, symlinks=False)
    if not kernels.is_dir():
        raise SystemExit(f"vendored kernels directory is missing: {kernels}")
    return kernels


def compile_metallibs(kernels: Path) -> None:
    """Compile each registered kernel's ``.metal`` file to a ``.metallib``."""
    _require_macos_arm64()
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        raise SystemExit("xcrun is required to compile Metal kernels")

    for kernel_dir in sorted(kernels.iterdir()):
        if not kernel_dir.is_dir() or kernel_dir.name.startswith(("_", ".")):
            continue
        sources = sorted(path for path in kernel_dir.glob("*.metal") if path.is_file())
        if len(sources) != 1:
            continue
        source = sources[0]
        air = kernel_dir / f"{source.stem}.air"
        metallib = kernel_dir / f"{source.stem}.metallib"
        subprocess.run(
            [xcrun, "-sdk", "macosx", "metal", "-c", str(source), "-o", str(air)],
            check=True,
        )
        subprocess.run(
            [xcrun, "-sdk", "macosx", "metallib", str(air), "-o", str(metallib)],
            check=True,
        )
        air.unlink(missing_ok=True)
        if not metallib.is_file():
            raise SystemExit(f"Metal compile did not produce {metallib}")


class BinaryDistribution(Distribution):
    def has_ext_modules(self) -> bool:
        return True

    def is_pure(self) -> bool:
        return False


class BuildPy(build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        if not _is_macos_arm64():
            return
        kernels = _materialize_kernels(Path(self.build_lib) / "metal_kernels")
        compile_metallibs(kernels)


class BdistWheel(bdist_wheel):
    def finalize_options(self) -> None:
        # Set plat_name before finalize so setuptools records it as supplied.
        # On macOS, an unsupplied macosx plat_name is ignored and replaced
        # with the interpreter platform, which is macosx_10_13_universal2
        # for the python.org build.
        self.plat_name = PLAT_NAME
        super().finalize_options()
        self.root_is_pure = False
        self.plat_name = PLAT_NAME

    def get_tag(self) -> tuple[str, str, str]:
        # The wheel vendors a compiled metallib and Python sources. It does
        # not ship a CPython extension, so the tag is py3-none plus the
        # Apple silicon platform.
        return ("py3", "none", PLAT_NAME)

    def run(self) -> None:
        _require_macos_arm64()
        super().run()


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPy, "bdist_wheel": BdistWheel},
)

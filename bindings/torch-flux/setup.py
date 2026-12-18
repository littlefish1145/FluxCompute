from pathlib import Path

from setuptools import Distribution, setup


class WindowsBinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


package = Path(__file__).parent / "torch_flux"
for library in ("torch_flux_native.dll", "fluxcompute_ffi.dll"):
    if not (package / library).is_file():
        raise RuntimeError("Run build.ps1 in an x64 MSVC developer environment first")

setup(distclass=WindowsBinaryDistribution)


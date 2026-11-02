"""Build script for the native extension `suprb_cpp._core`.

Metadata lives in pyproject.toml; this file only describes the C++ extension.
Install with:  pip install .        (or  pip install -e .  for development)
"""
import glob
import sys

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

extra_compile_args = []
extra_link_args = []
if sys.platform == "win32":
    extra_compile_args += ["/permissive-", "/EHsc", "/fp:precise"]
else:
    # No FMA contraction: keeps results bit-identical across platforms.
    extra_compile_args += ["-O2", "-ffp-contract=off"]
    if sys.platform.startswith("linux"):
        extra_link_args += ["-pthread"]

ext = Pybind11Extension(
    "suprb_cpp._core",
    sources=sorted(["python/src/bindings.cpp"] + glob.glob("src/*.cpp")),
    include_dirs=["include"],
    cxx_std=17,
    extra_compile_args=extra_compile_args,
    extra_link_args=extra_link_args,
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})

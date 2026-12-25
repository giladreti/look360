"""Optional CPU accelerator. All operations also have a NumPy implementation."""
import sys

from setuptools import Extension, setup

flags = ["/O2", "/fp:precise"] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]
setup(ext_modules=[Extension("look360._dis_native", ["src/look360/_dis_native.c"],
                             optional=True, extra_compile_args=flags)])

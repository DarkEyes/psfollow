"""Builds the C code of PS-Follow at install time. All other settings are in pyproject.toml.
The C library has no Python interface. psfollow/ffr.py loads the built file with ctypes."""
import sys

from setuptools import Extension, setup

posix = sys.platform != "win32"
setup(ext_modules=[Extension("psfollow._ffr", sources=["psfollow/ffr.c"],
                             extra_compile_args=["-O3"] if posix else [], libraries=["m"] if posix else [])])

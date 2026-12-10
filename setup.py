"""Setuptools shim; the package metadata lives in setup.cfg."""

from setuptools import find_packages, setup

setup(name="rce", package_dir={"": "src"}, packages=find_packages(where="src"))

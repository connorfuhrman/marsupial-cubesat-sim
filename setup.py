#!/usr/bin/env python

from distutils.core import setup
from setuptools import find_packages

with open("./requirements.txt") as f:
    reqs = [l for l in f.read().splitlines() if not l.startswith("#")]


setup(
    name="DSRC",
    version="0.1",
    description="Simulation backend for AAS GN&C 2023 paper",
    author="Connor Fuhramn",
    author_email="connorfuhrman@arizona.edu",
    license="LicenseRef-MITNC-1.0",
    classifiers=[
        "License :: Other/Proprietary License",
    ],
    packages=find_packages(),
    install_requires=reqs,
)

#!/usr/bin/env python3
"""The version is stated once, in pyproject.toml; CITATION.cff repeats it and must agree (the
release workflow also checks that the tag names this version)."""
import re
import sys
import tomllib

version = tomllib.load(open("pyproject.toml", "rb"))["project"]["version"]
cff = re.search(r"^version:\s*(\S+)", open("CITATION.cff", encoding="utf-8").read(), re.M)
if not cff or cff.group(1) != version:
    print(f"CITATION.cff states version {cff.group(1) if cff else None}, pyproject.toml {version}")
    sys.exit(1)
print(f"version {version}")

"""Preflight check. Run from the repo root: python scripts/verify_env.py"""
import importlib
import shutil
import sys

checks = []


def check(name, ok, fix):
    checks.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok else f"\n       fix: {fix}"))


check(f"Python >= 3.10 (found {sys.version.split()[0]})", sys.version_info >= (3, 10),
      "install a newer Python from python.org")
check("git is installed", shutil.which("git") is not None, "install git from git-scm.com")
for mod in ("numpy", "pandas", "matplotlib", "sklearn", "pytest"):
    try:
        importlib.import_module(mod)
        ok = True
    except ImportError:
        ok = False
    check(f"import {mod}", ok, "pip install -r requirements.txt")

sys.exit(0 if all(checks) else 1)

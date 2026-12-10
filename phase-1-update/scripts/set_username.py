"""Replace the YOUR-USERNAME placeholder everywhere with your GitHub username.

Run once from the repository root, before your first push:
    python scripts/set_username.py your-github-name

It replaces the placeholder in the README, mkdocs.yml, LICENSE and the setup guide.
Lesson pages under docs/phases/ are left alone, because their examples tell the
READER to use their own name. After the placeholder is replaced, running this again
does nothing; to change your name later, edit those files manually.
"""
import re
import sys
from pathlib import Path

PLACEHOLDER = "YOUR" + "-USERNAME"  # split so this script does not rewrite itself
SKIP_DIRS = {".git", ".venv", "site", "__pycache__", ".pytest_cache", "node_modules"}
SKIP_PREFIXES = ("docs/phases/",)  # lesson examples are for the reader to adapt
TEXT_SUFFIXES = {".md", ".yml", ".yaml", ".txt", ".toml", ".cfg", ".py", ".html", ""}
VALID = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?$")  # GitHub username rules


def main() -> int:
    if len(sys.argv) != 2 or not VALID.match(sys.argv[1]):
        print("usage: python scripts/set_username.py your-github-name")
        print("(letters, digits and single hyphens; max 39 characters)")
        return 2
    name = sys.argv[1]
    root = Path(__file__).resolve().parent.parent
    changed = []
    for path in root.rglob("*"):
        rel = path.relative_to(root).as_posix() if path.is_file() else ""
        if not path.is_file() or any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if rel.startswith(SKIP_PREFIXES):
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES or path.resolve() == Path(__file__).resolve():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if PLACEHOLDER in text:
            path.write_text(text.replace(PLACEHOLDER, name), encoding="utf-8")
            changed.append(path.relative_to(root).as_posix())
    if changed:
        print(f"Replaced the placeholder with {name!r} in {len(changed)} files:")
        for item in sorted(changed):
            print("  ", item)
    else:
        print("No placeholder found. Nothing to change.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

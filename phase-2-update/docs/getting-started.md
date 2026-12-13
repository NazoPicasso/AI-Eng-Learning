# Getting started

This page takes you from nothing installed to running your first lesson. It works on Windows, macOS and Linux. Budget about 30 to 45 minutes.

## 1. Install Python (3.10 or newer)

| System | How |
|---|---|
| Windows | Download the installer from [python.org](https://www.python.org/downloads/). **Tick "Add python.exe to PATH"** on the first screen. |
| macOS | Download from python.org, or `brew install python` if you use Homebrew. |
| Linux | Usually preinstalled. Otherwise `sudo apt install python3 python3-venv python3-pip` (Debian/Ubuntu). |

Check it worked by opening a terminal and running:

```bash
python --version      # on macOS/Linux you may need: python3 --version
```

You want 3.10 or higher. Python 3.12 is a good choice.

## 2. Install git

Download from [git-scm.com](https://git-scm.com/downloads) (Windows and macOS) or use your package manager (`sudo apt install git`). You need **git 2.28 or newer**. Check with `git --version`.

Tell git who you are, once:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## 3. Pick an editor

[Visual Studio Code](https://code.visualstudio.com/) with its Python extension is a friendly default. Any editor works.

## 4. Get the code and create a virtual environment

```bash
git clone https://github.com/YOUR-USERNAME/ground-up-ai.git
cd ground-up-ai
python -m venv .venv
```

Activate it. This step differs by system, and you must repeat it in every new terminal:

| System | Command |
|---|---|
| macOS / Linux | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows cmd | `.venv\Scripts\activate.bat` |

Your prompt should now start with `(.venv)`. Then install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## 5. Check everything

```bash
python scripts/verify_env.py
```

You should see a `[PASS]` line for every check (Python, git, and each package). If you see `[FAIL]`, the line tells you how to fix it.

## 6. Run your first lesson

```bash
python docs/phases/00-foundations/01-python-toolkit/code/stats_toolkit.py
pytest docs -q
```

All commands in this project are run **from the repository root**, the folder that contains `README.md`.

## Something went wrong?

The [Phase 0 overview](phases/00-foundations/index.md#common-problems) lists the most common problems and fixes: `python` not found, PowerShell refusing to activate, the `externally-managed-environment` error, and more.

## Where to go next

Start with [Phase 0: Foundations](phases/00-foundations/index.md), and read [Mastery gates](mastery.md) to see how to tell when you have really learned a lesson.

# STS1 Ironclad PPO Lab

Learning project: a small entity-transformer PPO agent for Slay the Spire 1 (Ironclad), built from scratch on the `sts_env` Rust engine from Apotheosis.

- Design: `docs/superpowers/specs/2026-12-16-sts1-ironclad-ppo-design.md`
- Plan: `docs/superpowers/plans/2026-12-16-sts1-ironclad-ppo.md`
- Engine facts measured on this machine: `docs/engine-notes.md`

## Environment

- Python 3.15.2 (system `torch 2.15.0+cu132` is shared via `--system-site-packages`), RTX 4060 Laptop.
- Engine: `self-sts-engine==1.6.0` (`import sts_env`, schema 2.1). `pip install` is blocked on
  this machine because its temp dir is sandboxed, so the wheel is downloaded into `vendor/`
  with `urllib` and extracted into `.venv/Lib/site-packages` with `zipfile`. `.venv/`,
  `vendor/` and `runs/` are not committed.

### One-time setup (PowerShell, from the project root)

```powershell
# --without-pip: ensurepip writes to the sandboxed temp dir and fails on this machine;
# the venv still sees torch/numpy through --system-site-packages.
python -m venv .venv --system-site-packages --without-pip
New-Item -ItemType Directory -Force vendor | Out-Null
.venv\Scripts\python.exe -c "import urllib.request; open('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl','wb').write(urllib.request.urlopen('https://github.com/StS-Apotheosis/Apotheosis/releases/download/v1.6.0/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl', timeout=120).read())"
.venv\Scripts\python.exe -c "import zipfile; zipfile.ZipFile('vendor/self_sts_engine-1.6.0-cp311-abi3-win_amd64.whl').extractall('.venv/Lib/site-packages')"
Set-Content -Path .venv\Lib\site-packages\ppo_lab_src.pth -Value (Resolve-Path .\src).Path -Encoding ASCII
```

Never run Python from the workspace root: a root `inspect.py` shadows the stdlib `inspect`
module. Always use `.venv\Scripts\python.exe` with the project directory as the cwd.

## Checks

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v   # stdlib unittest
.venv\Scripts\python.exe scripts\inspect_engine.py           # dump schema/actions, probe configs
```

Status: implementation in progress (M0 environment and smoke tests done).

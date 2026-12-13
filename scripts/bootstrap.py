"""Create the unified `.venv` and install the full LoRA Forge stack into it.

Run by a base Python (system 3.10/3.11 or the downloaded standalone) from install.bat:

    <base_python> scripts/bootstrap.py

Creates `.venv` at the repo root, then installs — in order so torch (cu126) wins over
the CPU torch that sd-scripts' `diffusers[torch]` would otherwise pull:
  1. pip upgrade
  2. torch 2.8 + torchvision from the cu126 index
     (RTX 50-series / Blackwell detected → torch 2.8 from cu128 instead; cu126
     wheels lack sm_120 kernels and fail with "no kernel image is available")
  3. sd-scripts/requirements.txt  (its trailing `-e .` installs the kohya lib editable)
  4. requirements.txt             (GUI: PySide6, Pillow, toml)
  5. onnx + onnxruntime-gpu + timm (WD14 tagger: onnx loads the model, ort runs it;
                                    timm is needed by the PixAI tagger's model code)
  6. triton-windows               (MOSS-Image kernels; last, so nothing re-pins around it)
Then fetches the pinned llama.cpp engine (local GGUF captioning) and verifies the install. Windows-only. Pure helpers are unit-tested; see
docs/superpowers/specs/2026-06-24-venv-install-design.md.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
TORCH_INDEX_CU128 = "https://download.pytorch.org/whl/cu128"
MIN_PY = (3, 10)
MAX_PY = (3, 11)  # inclusive: 3.10 and 3.11 are both supported by the torch/sd-scripts pins

# sd-scripts is fetched (not a submodule) at this exact upstream commit (v0.12.2: Anima +
# MOSS-Image) so that even "Download ZIP" users get the capable code. Bump to adopt a newer kohya.
SD_SCRIPTS_URL = "https://github.com/kohya-ss/sd-scripts.git"
SD_SCRIPTS_COMMIT = "11d8cedd0c67b93a10f8b2d75f43554f6f12c794"


# llama.cpp runs the local-GGUF describe choice (Setup → Describe model). Fetched as the
# official prebuilt Windows CUDA release at this exact build; bump to adopt a newer one.
LLAMA_CPP_BUILD = "b13171"
LLAMA_CPP_RELEASES = "https://github.com/ggml-org/llama.cpp/releases/download"


# ---- pure helpers (unit-tested) -------------------------------------------

def parse_version(text: str):
    """Parse 'Python 3.10.14' → (3, 10, 14); return None if no match."""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    return tuple(int(g) for g in m.groups()) if m else None


def python_ok(version_str: str) -> bool:
    """True if a `python --version` string is a supported 3.10/3.11 interpreter."""
    v = parse_version(version_str)
    if not v:
        return False
    return MIN_PY <= (v[0], v[1]) <= MAX_PY


def torch_step(rtx50: bool):
    """pip args (requirement, index) for the torch install. Blackwell → cu128. Pure."""
    if rtx50:
        return ["torch==2.8.*", "torchvision", "--index-url", TORCH_INDEX_CU128]
    return ["torch==2.8.*", "torchvision", "--index-url", TORCH_INDEX]


def pip_commands(venv_py: str, repo: str, rtx50: bool = False):
    """Ordered list of pip command argv lists to populate the venv. Pure."""
    repo_p = Path(repo)
    base = [venv_py, "-m", "pip", "install"]
    return [
        [venv_py, "-m", "pip", "install", "--upgrade", "pip"],
        base + torch_step(rtx50),
        base + ["-r", str(repo_p / "sd-scripts" / "requirements.txt")],
        base + ["-r", str(repo_p / "requirements.txt")],
        base + ["onnx", "onnxruntime-gpu", "timm"],
        base + ["triton-windows>=3.4,<3.5"],
    ]


def step_cwd(cmd, repo):
    """Working directory a pip step must run in, or None for the default.

    The sd-scripts requirements file ends with `-e .` to install the kohya library
    editable. pip resolves `.` against the *current working directory*, not the
    requirements file's location — so that step MUST run from the sd-scripts dir
    (where setup.py lives), or `.` points at the repo root (no setup.py) and the
    install aborts before the GUI deps are installed. Pure."""
    repo_p = Path(repo)
    if str(repo_p / "sd-scripts" / "requirements.txt") in cmd:
        return str(repo_p / "sd-scripts")
    return None


def llama_cpp_urls(build: str, rtx50: bool):
    """The two release zips (engine, CUDA runtime) for this card. Pure.
    RTX 50-series needs the CUDA 13 build; 12.4 has no Blackwell kernels."""
    cuda = "13.5" if rtx50 else "12.4"
    base = f"{LLAMA_CPP_RELEASES}/{build}"
    return [f"{base}/llama-{build}-bin-win-cuda-{cuda}-x64.zip",
            f"{base}/cudart-llama-bin-win-cuda-{cuda}-x64.zip"]


def llama_cpp_current(dest: str, build: str) -> bool:
    """True when `dest` already holds this exact llama.cpp build."""
    d = Path(dest)
    marker = d / "BUILD.txt"
    try:
        return ((d / "llama-server.exe").is_file()
                and marker.read_text(encoding="utf-8").strip() == build)
    except OSError:
        return False


def needs_sd_scripts(repo: str) -> bool:
    """True if sd-scripts hasn't been fetched yet (the Anima entrypoint is missing)."""
    return not (Path(repo) / "sd-scripts" / "anima_train_network.py").is_file()


def sd_scripts_clone_commands(repo: str, commit: str):
    """argv lists to clone kohya sd-scripts and pin it to `commit`. Pure."""
    dest = Path(repo) / "sd-scripts"
    return [
        ["git", "clone", SD_SCRIPTS_URL, str(dest)],
        ["git", "-C", str(dest), "checkout", commit],
    ]


def sd_scripts_update_commands(repo: str, commit: str):
    """argv lists to move an existing sd-scripts checkout to `commit`. `repo` is the
    sd-scripts directory itself. Pure."""
    return [
        ["git", "-C", repo, "fetch", "origin"],
        ["git", "-C", repo, "checkout", commit],
    ]


def sd_scripts_state(repo: str, run=subprocess.run) -> str:
    """State of the sd-scripts checkout at `repo`: "absent" (no checkout), "dirty"
    (local edits to tracked files), "at_pin" (HEAD is SD_SCRIPTS_COMMIT) or "behind"
    (anything else). Untracked files (e.g. the WD14 tagger models downloaded into
    sd-scripts/wd14_models/) do not count as local changes. Any git failure, or an
    sd-scripts folder that is not its own git checkout, stops with a plain message."""
    if not Path(repo).is_dir():
        return "absent"

    def git(*args):
        r = run(["git", "-C", repo, *args], capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(
                f"git {' '.join(args)} failed in sd-scripts (exit {r.returncode}): "
                f"{(getattr(r, 'stderr', '') or '').strip()}\n"
                "Check that `git` is installed and sd-scripts/ is a healthy checkout, "
                "then re-run install.bat.")
        return (r.stdout or "").strip()

    top = git("rev-parse", "--show-toplevel")
    if os.path.normcase(os.path.realpath(top)) != os.path.normcase(os.path.realpath(repo)):
        raise SystemExit("sd-scripts/ is not its own git checkout (git resolves it to "
                         f"{top}). Delete or rename the sd-scripts folder, then re-run "
                         "install.bat.")
    if git("status", "--porcelain", "--untracked-files=no"):
        return "dirty"
    return "at_pin" if git("rev-parse", "HEAD") == SD_SCRIPTS_COMMIT else "behind"


SSL_MARKER = "CERTIFICATE_VERIFY_FAILED"


def is_ssl_cert_error(text: str) -> bool:
    """True if pip output shows a TLS cert verification failure (intercepting proxy)."""
    return SSL_MARKER in (text or "")


def with_truststore(cmd):
    """Add pip's `--use-feature=truststore` to a `pip install` command (validates
    against the OS trust store, where a corporate proxy's root CA lives). Pure."""
    if "install" in cmd and "--use-feature=truststore" not in cmd:
        i = cmd.index("install")
        return cmd[: i + 1] + ["--use-feature=truststore"] + cmd[i + 1:]
    return cmd


# ---- side-effecting steps -------------------------------------------------

def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / "Scripts" / "python.exe"


def _run(cmd, **kw):
    print(f"\n>>> {' '.join(str(c) for c in cmd)}", flush=True)
    return subprocess.run(cmd, **kw)


def _run_tee(cmd, cwd=None):
    """Run cmd, streaming output live AND capturing it. Returns (returncode, text)."""
    print(f"\n>>> {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, errors="replace", cwd=cwd)
    buf = []
    for line in proc.stdout:
        sys.stdout.write(line)
        buf.append(line)
    sys.stdout.flush()
    proc.wait()
    return proc.returncode, "".join(buf)


def create_venv(base_python: str, venv_dir: Path) -> Path:
    if not _venv_python(venv_dir).is_file():
        r = _run([base_python, "-m", "venv", str(venv_dir)])
        if r.returncode != 0:
            raise SystemExit(f"venv creation failed (exit {r.returncode}).")
    return _venv_python(venv_dir)


def ensure_sd_scripts():
    """Bring sd-scripts to the pinned commit: clone if absent, fetch + checkout if it
    is on another commit, no-op if already there. A checkout with local changes is
    refused rather than overwritten. Submodule-free so GitHub 'Download ZIP' users get
    the code too."""
    dest = str(REPO / "sd-scripts")
    state = sd_scripts_state(dest)
    if state == "at_pin":
        return
    if state == "dirty":
        raise SystemExit("sd-scripts has local changes; commit or discard them in "
                         "sd-scripts/, then re-run install.bat.")
    cmds = (sd_scripts_clone_commands(str(REPO), SD_SCRIPTS_COMMIT) if state == "absent"
            else sd_scripts_update_commands(dest, SD_SCRIPTS_COMMIT))
    for cmd in cmds:
        r = _run(cmd)
        if r.returncode != 0:
            raise SystemExit(
                f"\nFailed to fetch sd-scripts (exit {r.returncode}): {' '.join(cmd)}\n"
                "Check your internet connection and that `git` is installed, then re-run."
            )


def ensure_llama_cpp(rtx50: bool):
    """Fetch the pinned llama.cpp engine into llama_cpp/. Not fatal: without it only
    the local-GGUF describe choice is unavailable, and Setup says so."""
    import shutil
    import tempfile
    import urllib.request
    import zipfile
    dest = REPO / "llama_cpp"
    if llama_cpp_current(str(dest), LLAMA_CPP_BUILD):
        return
    print(f"\n>>> Fetching llama.cpp {LLAMA_CPP_BUILD} (local GGUF captioning)…", flush=True)
    try:
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir()
        with tempfile.TemporaryDirectory() as tmp:
            for url in llama_cpp_urls(LLAMA_CPP_BUILD, rtx50):
                zpath = Path(tmp) / url.rsplit("/", 1)[1]
                urllib.request.urlretrieve(url, zpath)
                with zipfile.ZipFile(zpath) as z:
                    z.extractall(dest)
        (dest / "BUILD.txt").write_text(LLAMA_CPP_BUILD, encoding="utf-8")
        print(f"OK: llama.cpp {LLAMA_CPP_BUILD} in llama_cpp/")
    except Exception as e:
        print(f"\nWARNING: could not fetch llama.cpp ({e}). Captioning with a local GGUF "
              "file won't work until install.bat is re-run; everything else is unaffected.")


def detect_rtx50() -> bool:
    """Best-effort Blackwell detection (nvidia-smi via core.gpu_check). False on any
    failure — the cu121 default is the safe fallback for everything but 50-series."""
    try:
        sys.path.insert(0, str(REPO))
        from core.gpu_check import gpu_name, is_rtx_50_series
        name = gpu_name()
        if is_rtx_50_series(name):
            print(f"\n[bootstrap] {name} detected — using the CUDA 12.8 PyTorch build "
                  "(Blackwell needs cu128 wheels).")
            return True
    except Exception:
        pass
    return False


def install_all(venv_py: Path, rtx50: bool):
    for cmd in pip_commands(str(venv_py), str(REPO), rtx50=rtx50):
        cwd = step_cwd(cmd, str(REPO))
        rc, out = _run_tee(cmd, cwd=cwd)
        if rc == 0:
            continue
        # TLS-intercepting proxy? pip's certifi bundle rejects the proxy's root CA even
        # though the OS trusts it. Retry once validating against the OS trust store.
        if is_ssl_cert_error(out) and "install" in cmd:
            print("\n[bootstrap] TLS certificate verification failed — likely a corporate/"
                  "intercepting proxy. Retrying via the OS trust store (truststore)…")
            rc2, _ = _run_tee(with_truststore(cmd), cwd=cwd)
            if rc2 == 0:
                continue
            raise SystemExit(
                "\nStill failing after the OS-trust-store retry. If you are behind a TLS-"
                "intercepting proxy, point pip at your corporate root CA, e.g.:\n"
                "  .venv\\Scripts\\python -m pip config set global.cert <path-to-corp-ca.pem>\n"
                "then re-run install.bat."
            )
        raise SystemExit(
            f"\nInstall step failed (exit {rc}):\n  {' '.join(cmd)}\n"
            "Check your network connection and that you have an NVIDIA GPU + driver, "
            "then re-run install.bat."
        )


def verify(venv_py: Path):
    check = (
        "import PySide6, torch;"
        "print('PySide6', PySide6.__version__);"
        "print('torch', torch.__version__, 'cuda', torch.cuda.is_available());"
        "import transformers, triton;"
        "print('transformers', transformers.__version__);"
        "print('triton', triton.__version__)"
    )
    _run([str(venv_py), "-c", check])
    moss_script = REPO / "sd-scripts" / "moss_image_train_network.py"
    if not moss_script.is_file():
        print("\nWARNING: sd-scripts/moss_image_train_network.py not found — sd-scripts "
              "is not at the pinned commit. Re-run install.bat.")
    train_script = REPO / "sd-scripts" / "anima_train_network.py"
    if train_script.is_file():
        print(f"\nOK: found {train_script.relative_to(REPO)}")
    else:
        print("\nWARNING: sd-scripts/anima_train_network.py not found — the fetch step "
              "may have failed. Re-run install.bat (needs git + internet).")


def main():
    print("=" * 64)
    print("  LoRA Forge — environment bootstrap (unified .venv)")
    print("=" * 64)
    venv_dir = REPO / ".venv"
    venv_py = create_venv(sys.executable, venv_dir)
    ensure_sd_scripts()
    rtx50 = detect_rtx50()
    install_all(venv_py, rtx50)
    ensure_llama_cpp(rtx50)
    verify(venv_py)
    print("\n" + "=" * 64)
    print("  Done. Launch the app with:  launch.bat")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())

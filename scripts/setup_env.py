"""Check / install everything the pipeline needs. Safe to re-run (idempotent).

    python scripts/setup_env.py            # check + install missing pieces (any Python >= 3.8 can run this)
    python scripts/setup_env.py --check    # report only, install nothing

Strategy (never touches the system Python):
  * If `conda` is available: one conda env per component (dependency isolation).
  * Otherwise: one venv per component under ./.envs/.
Components:
  core  - analysis, rendering, composition (faster-whisper, speechbrain, pillow, opencv, ffmpeg)
  tts   - voice-cloning TTS (selected backend; see TTS_BACKENDS) + the listen check (SenseVoice)
Writes ./.askback/env.json with the python executable of each component and an
ffmpeg path, so later steps call e.g.  <core_python> scripts/analyze.py ...
"""
import argparse, json, os, pathlib, platform, shutil, subprocess, sys, time

REPO = pathlib.Path(__file__).resolve().parents[1]
STATE = pathlib.Path.cwd() / ".askback"
TORCH = {"version": "2.8.0", "audio": "2.8.0", "index": "https://download.pytorch.org/whl/cu128"}

COMPONENTS = {
    "core": {
        "python": "3.10",
        "pip": ["faster-whisper", "opencc-python-reimplemented", "pypinyin", "speechbrain", "soundfile",
                "pillow", "numpy", "matplotlib", "imageio-ffmpeg", "huggingface_hub"],
        "torch": True,
        "verify": "import torch, faster_whisper, speechbrain, PIL, matplotlib, opencc, pypinyin",
    },
    "tts": {
        "python": "3.10",
        # some sdists (argbind, jieba, oss2, crcmod, antlr4) fail to build with very new setuptools
        "pre": [["-m", "pip", "install", "-q", "setuptools<75", "wheel"],
                ["-m", "pip", "install", "-q", "--no-build-isolation", "argbind", "jieba", "oss2", "crcmod",
                 "antlr4-python3-runtime==4.9.3"]],
        # tts.py --listen checks each beat in the same process with SenseVoice (funasr comes with voxcpm)
        "pip": ["voxcpm==2.0.3", "soundfile", "pypinyin", "opencc-python-reimplemented"],
        "torch": True,
        "verify": "import torch, voxcpm, funasr, pypinyin, opencc",
    },
}

# model weights fetched ahead of time so the first real run does not stall on downloads
PREFETCH = {
    "core": ["mobiuslabsgmbh/faster-whisper-large-v3-turbo", "speechbrain/spkrec-ecapa-voxceleb"],
    "tts": ["openbmb/VoxCPM2", "modelscope:iic/SenseVoiceSmall"],  # modelscope: = ModelScope hub (FunASR's)
}

FONTS = {  # name -> url (OFL licensed)
    "LXGWWenKaiTC-Regular.ttf": "https://github.com/lxgw/LxgwWenKaiTC/releases/download/v1.330/LXGWWenKaiTC-Regular.ttf",
    "NotoSansTC-VF.ttf": "https://github.com/google/fonts/raw/main/ofl/notosanstc/NotoSansTC%5Bwght%5D.ttf",
}
FONT_DIR = pathlib.Path.home() / ".cache" / "askback" / "fonts"


def sh(cmd, **kw):
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def has_cuda():
    return shutil.which("nvidia-smi") is not None and subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True).returncode == 0


def conda_exe():
    for c in (os.environ.get("CONDA_EXE"), shutil.which("conda"), shutil.which("mamba")):
        if c:
            return c
    # conda is often installed but not on PATH: look in the usual places
    home = pathlib.Path.home()
    exe = "Scripts/conda.exe" if os.name == "nt" else "bin/conda"
    for root in [home / d for d in ("miniconda3", "anaconda3", "miniforge3", "mambaforge")] +                 [pathlib.Path(p) for p in ("/opt/conda", "/opt/miniconda3", "C:/ProgramData/miniconda3",
                                           "C:/ProgramData/anaconda3")]:
        if (root / exe).exists():
            return str(root / exe)
    return None


def env_python(name):
    conda = conda_exe()
    if conda:
        base = pathlib.Path(subprocess.run([conda, "info", "--base"], capture_output=True, text=True).stdout.strip())
        root = base / "envs" / f"askback-{name}"
    else:
        root = pathlib.Path.cwd() / ".envs" / name
    exe = root / ("python.exe" if os.name == "nt" else "bin/python")
    if not exe.exists() and not conda:
        exe = root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return root, exe


def recorded_python(name):
    """Reuse an env recorded in .askback/env.json if it still verifies."""
    f = STATE / "env.json"
    if not f.exists():
        return None
    try:
        py = json.loads(f.read_text(encoding="utf-8"))["components"][name]["python"]
    except Exception:
        return None
    if py and pathlib.Path(py).exists() and subprocess.run(
            [py, "-c", COMPONENTS[name]["verify"]], capture_output=True).returncode == 0:
        return pathlib.Path(py)
    return None


def ensure_env(name, spec, check_only):
    rec = recorded_python(name)
    if rec:
        print(f"[setup] {name}: reusing {rec}", flush=True)
        return rec, "ok"
    root, py = env_python(name)
    if not py.exists():
        if check_only:
            return None, "missing env"
        conda = conda_exe()
        if conda:
            sh([conda, "create", "-y", "-q", "-n", f"askback-{name}",
                "-c", "conda-forge", f"python={spec['python']}"])
        else:
            # no conda: let uv fetch the exact Python version instead of reusing whatever runs this script
            sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
            sh([sys.executable, "-m", "uv", "venv", "--seed", "--python", spec["python"], str(root)])
        root, py = env_python(name)
    ok = subprocess.run([str(py), "-c", spec["verify"]], capture_output=True).returncode == 0
    if ok or check_only:
        return py, "ok" if ok else "missing packages"
    pip = [str(py), "-m", "pip", "install", "-q", "--no-warn-script-location"]
    for pre in spec.get("pre", []):
        sh([str(py)] + pre)
    if spec.get("torch"):
        if has_cuda():
            sh(pip + [f"torch=={TORCH['version']}", f"torchaudio=={TORCH['audio']}", "--index-url", TORCH["index"]])
        else:
            sh(pip + [f"torch=={TORCH['version']}", f"torchaudio=={TORCH['audio']}"])
    sh(pip + spec["pip"])
    for extra in spec.get("post", []):
        sh([str(py)] + extra)
    ok = subprocess.run([str(py), "-c", spec["verify"]], capture_output=True).returncode == 0
    return py, "ok" if ok else "verify failed"


def ensure_fonts(check_only):
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for name, url in FONTS.items():
        dst = FONT_DIR / name
        if not dst.exists() and not check_only:
            import urllib.request
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url, dst)
                    break
                except Exception as e:
                    print(f"font download failed ({e}), retry {attempt + 1}/3", flush=True)
                    dst.unlink(missing_ok=True)
                    time.sleep(3)
        status[name] = dst.exists()
    return status


def prefetch(py, repos, check_only):
    """Download HF (or modelscope:) repos into the default cache (retry; fall back from Xet to plain HTTP)."""
    if not py or check_only:
        return {}
    out = {}
    for repo in repos:
        code = ("import sys;from huggingface_hub import snapshot_download as d;d(sys.argv[1])")
        if repo.startswith("modelscope:"):
            code = ("import sys;from modelscope.hub.snapshot_download import snapshot_download as d;"
                    "d(sys.argv[1].split(':', 1)[1])")
        ok = False
        for attempt, env_extra in enumerate([{}, {"HF_HUB_DISABLE_XET": "1"}, {"HF_HUB_DISABLE_XET": "1"}]):
            env = dict(os.environ, **env_extra)
            if subprocess.run([str(py), "-c", code, repo], env=env).returncode == 0:
                ok = True
                break
            print(f"prefetch {repo} failed, retry {attempt + 1}", flush=True)
        out[repo] = ok
    return out


def find_ffmpeg(core_py):
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    if core_py:
        r = subprocess.run([str(core_py), "-c", "import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    report = {"platform": platform.platform(), "cuda": has_cuda(), "conda": conda_exe(), "components": {}}
    for name, spec in COMPONENTS.items():
        py, status = ensure_env(name, spec, args.check)
        report["components"][name] = {"python": str(py) if py else None, "status": status}
    report["fonts"] = ensure_fonts(args.check)
    report["prefetch"] = {}
    for name, repos in PREFETCH.items():
        report["prefetch"].update(prefetch(report["components"].get(name, {}).get("python"), repos, args.check))
    report["ffmpeg"] = find_ffmpeg(report["components"].get("core", {}).get("python"))
    report["setup_seconds"] = round(time.time() - t0, 1)
    STATE.mkdir(exist_ok=True)
    (STATE / "env.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    bad = [n for n, c in report["components"].items() if c["status"] != "ok"] + ([] if report["ffmpeg"] else ["ffmpeg"])
    bad += [r for r, ok in report["prefetch"].items() if not ok]
    if not any(report["fonts"].values()):
        bad.append("fonts")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Dispatch pipeline steps to the right Python environment.

    python <skill>/run.py analyze      # input/ -> work/analysis/
    python <skill>/run.py preview      # work/spec.json -> work/stills/*.jpg (no audio)
    python <skill>/run.py produce      # readings -> tts (+ listen, fix misreads) -> render -> validate
    python <skill>/run.py tts | check | render | validate   # single steps
    python <skill>/run.py frames 47 118.5   # full-res frames at those seconds (+ _grid.jpg) -> work/analysis/at/
    python <skill>/run.py grid work/analysis/at/t0047.0.jpg [--zoom 0.3,0.0,0.6,0.4]   # coordinate grid (zoom: 0.01 grid)

Python executables come from .askback/env.json (written by scripts/setup_env.py),
or from env vars ASKBACK_CORE_PY / ASKBACK_TTS_PY, or default to the current interpreter.
Stage timings are appended to work/timing.json.
"""
import json, os, pathlib, shutil, subprocess, sys, time

SKILL = pathlib.Path(__file__).resolve().parent
S = SKILL / "scripts"
CWD = pathlib.Path.cwd()


def pythons():
    core = os.environ.get("ASKBACK_CORE_PY")
    tts = os.environ.get("ASKBACK_TTS_PY")
    env = CWD / ".askback" / "env.json"
    if env.exists():
        comp = json.loads(env.read_text(encoding="utf-8")).get("components", {})
        core = core or (comp.get("core") or {}).get("python")
        tts = tts or (comp.get("tts") or {}).get("python")
    return core or sys.executable, tts or core or sys.executable


def env_for(py):
    """Put the env's own bin dirs (conda: Library/bin holds ffmpeg/dlls) first on PATH."""
    root = pathlib.Path(py).parent
    extra = [root, root / "Library" / "bin", root / "Scripts", root / "bin"]
    e = dict(os.environ)
    e["PATH"] = os.pathsep.join(str(p) for p in extra if p.exists()) + os.pathsep + e.get("PATH", "")
    e.setdefault("PYTHONIOENCODING", "utf-8")
    e.setdefault("PYTHONWARNINGS", "ignore")
    e.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return e


def step(name, py, args):
    t0 = time.time()
    print(f"== {name}", flush=True)
    r = subprocess.run([py] + args, env=env_for(py))
    dt = round(time.time() - t0, 1)
    tf = CWD / "work" / "timing.json"
    tf.parent.mkdir(exist_ok=True)
    log = json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else []
    log.append({"step": name, "seconds": dt, "ok": r.returncode == 0, "at": time.strftime("%H:%M:%S")})
    tf.write_text(json.dumps(log, indent=1), encoding="utf-8")
    if r.returncode:
        sys.exit(f"step '{name}' failed (exit {r.returncode}) after {dt}s")
    return dt


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd, extra = sys.argv[1], sys.argv[2:]
    core, tts = pythons()
    spec = "work/spec.json"
    if cmd == "analyze":
        step("analyze", core, [str(S / "analyze.py"), "--input", "input", "--work", "work"] + extra)
    elif cmd == "preview":
        shutil.rmtree(CWD / "work" / "stills", ignore_errors=True)
        step("preview", core, [str(S / "render.py"), "--spec", spec, "--placeholder", "--stills", "work/stills"] + extra)
    elif cmd == "frames":
        code = ("import sys,pathlib;sys.path.insert(0,sys.argv[1]);import analyze;"
                "print(chr(10).join(analyze.extract_at(pathlib.Path('input/prefix.mp4'),sys.argv[2:],"
                "pathlib.Path('work/analysis/at'))))")
        step("frames", core, ["-c", code, str(S)] + extra)
    elif cmd == "grid":
        # run.py grid <image> [--zoom x0,y0,x1,y1]
        code = "import sys;sys.path.insert(0,sys.argv[1]);import analyze;analyze.grid_cli(sys.argv[2:])"
        step("grid", core, ["-c", code, str(S)] + extra)
    elif cmd == "check":
        step("check", tts, [str(S / "check_audio.py"), "--tts", "work/tts/timing.json"] + extra)
    elif cmd == "tts":
        step("readings", core, [str(S / "readings.py"), "--spec", spec, "--out", "work/tts"])
        step("tts", tts, [str(S / "tts.py"), "--spec", spec, "--out", "work/tts"] + extra)
    elif cmd == "render":
        step("render", core, [str(S / "render.py"), "--spec", spec, "--tts", "work/tts/timing.json",
                              "--out", "output/answer.mp4"] + extra)
    elif cmd == "validate":
        step("validate", core, [str(S / "validate.py"), "--video", "output/answer.mp4", "--spec", spec] + extra)
    elif cmd == "produce":
        t = step("readings", core, [str(S / "readings.py"), "--spec", spec, "--out", "work/tts"])
        # tts --listen: synthesize, listen to each beat, re-synthesize misread beats once (model stays loaded)
        t += step("tts", tts, [str(S / "tts.py"), "--spec", spec, "--out", "work/tts", "--listen"] + extra)
        t += step("render", core, [str(S / "render.py"), "--spec", spec, "--tts", "work/tts/timing.json",
                                   "--out", "output/answer.mp4"])
        t += step("validate", core, [str(S / "validate.py"), "--video", "output/answer.mp4", "--spec", spec])
        print(f"produce done in {t:.0f}s -> output/answer.mp4")
    else:
        sys.exit(f"unknown step {cmd}\n{__doc__}")


if __name__ == "__main__":
    main()

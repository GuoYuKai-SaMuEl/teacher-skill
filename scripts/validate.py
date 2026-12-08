"""Check the final video against the hard requirements. Exit code 0 = pass.

    python scripts/validate.py --video output/answer.mp4 --spec work/spec.json [--case input/case_input.json]

Checks: file plays, has video + audio streams, duration 30-90 s, audio is not silent,
the spec has real narration. The AI label is drawn on every frame by render.py.
Writes output/report.json next to the video.
"""
import argparse, json, pathlib, re, shutil, subprocess, sys


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe(video):
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video)], stderr=subprocess.PIPE, text=True,
                       encoding="utf-8", errors="ignore")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    return dur, "Video:" in r.stderr, "Audio:" in r.stderr


def stream_info(video):
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video)], stderr=subprocess.PIPE, text=True,
                       encoding="utf-8", errors="ignore").stderr
    v = re.search(r"Video: (\w+).*?, (\d{2,5})x(\d{2,5})", r)
    return (v[1], int(v[2]), int(v[3])) if v else (None, 0, 0)


def total_seconds(timing_file):
    """Wall time from the first analyze to the last step, from work/timing.json (HH:MM:SS stamps)."""
    try:
        log = json.loads(pathlib.Path(timing_file).read_text(encoding="utf-8"))
        to_s = lambda hms: sum(int(x) * k for x, k in zip(hms.split(":"), (3600, 60, 1)))
        start = next(to_s(x["at"]) - x["seconds"] for x in log if x["step"] == "analyze")
        end = to_s(log[-1]["at"])
        return round((end - start) % 86400, 1)
    except Exception:
        return None


def mean_volume(video):
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video), "-vn", "-af", "volumedetect", "-f", "null", "-"],
                       stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="ignore")
    m = re.search(r"mean_volume: (-?[\d.]+) dB", r.stderr)
    return float(m[1]) if m else -99.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="output/answer.mp4")
    ap.add_argument("--spec", default="work/spec.json")
    ap.add_argument("--min", type=float, default=30.0)
    ap.add_argument("--max", type=float, default=90.0)
    a = ap.parse_args()

    video = pathlib.Path(a.video)
    checks = {}
    if not video.exists():
        print(json.dumps({"pass": False, "error": f"{video} not found"}))
        sys.exit(1)
    dur, has_v, has_a = probe(video)
    vol = mean_volume(video) if has_a else -99.0
    checks["playable"] = dur > 0
    checks["has_video"] = has_v
    checks["has_audio"] = has_a and vol > -45
    checks["duration_ok"] = a.min <= dur <= a.max
    codec, w, h = stream_info(video)
    checks["format_ok"] = codec == "h264" and (w, h) == (1280, 720)
    spec = {}
    if pathlib.Path(a.spec).exists():
        spec = json.loads(pathlib.Path(a.spec).read_text(encoding="utf-8"))
        n_beats = sum(len(s["beats"]) for s in spec.get("scenes", []))
        narr = "".join(b.get("say", "") for s in spec.get("scenes", []) for b in s["beats"])
        checks["has_narration"] = len(narr) >= 60
    elapsed = total_seconds(pathlib.Path(a.spec).parent / "timing.json")
    report = {"pass": all(checks.values()), "duration": round(dur, 2), "mean_volume_db": vol,
              "elapsed_since_analyze_s": elapsed,
              "checks": checks, "ai_label": "drawn on every frame by render.py",
              "beats": n_beats if spec else None}
    hints = []
    if not checks["duration_ok"]:
        hints.append("太短：增加一個例子或檢核步驟" if dur < a.min else "太長：刪掉次要的拍點或縮短旁白")
    if checks["duration_ok"] and dur < 50:
        hints.append(f"影片只有 {dur:.0f} 秒，偏短：可以加 1–2 個拍點（例如再一個例子或檢驗）後重跑 produce，沒改的句子會沿用快取")
    if not checks["has_audio"]:
        hints.append("音軌缺失或幾乎無聲：確認 tts.py 有產生 timing.json，且 render.py 使用了 --tts")
    if elapsed and elapsed > 700:
        hints.append(f"已經用了 {elapsed:.0f} 秒（上限 900 秒）：除非驗證失敗，否則不要再重做")
    report["hints"] = hints
    (video.parent / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()

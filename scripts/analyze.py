"""Analyze input/ : transcript, keyframes, teacher-voice reference clips.

    python scripts/analyze.py --input input --work work

Outputs (under <work>/analysis/):
  case.json            copy of case_input.json
  audio_16k.wav        mono 16 kHz audio of prefix.mp4
  transcript.json      [{start,end,text,source}]  (VTT if present, else ASR; ASR segments always kept for timing)
  transcript.txt       readable transcript with timestamps
  frames/              keyframes (scene changes + uniform samples + last frame)
  contact_sheet.jpg    grid of keyframes with timestamps (look at this first)
  last_frame.jpg       the frame at the question time
  last_frame_grid.jpg  same frame with a 0.05/0.1 coordinate grid (read x/y for the spec from it)
  ref/ref_main.wav     best reference clip of the dominant speaker (24 kHz mono)
  ref/ref.json         {wav, text (from subtitles when available), other_voices:[{wav,text,sample_lines}], ...}
  ref/speaker_<k>.wav  reference clips of other speakers (e.g. a student character in animation)
  timing.json          seconds per stage
"""
import argparse, json, math, pathlib, re, shutil, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def probe_duration(path) -> float:
    out = subprocess.run([ffmpeg(), "-i", str(path)], stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="ignore").stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


# ---------------------------------------------------------------- transcript
def secs(stamp: str) -> float:
    parts = stamp.split(":")
    if len(parts) == 2:
        parts = ["0"] + parts
    h, m, s = parts
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_vtt(path):
    cues = []
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        m = re.search(r"([\d:.]+)\s+-->\s+([\d:.]+)", block)
        if not m:
            continue
        text = " ".join(l.strip() for l in block.splitlines()[block.splitlines().index(
            next(l for l in block.splitlines() if "-->" in l)) + 1:] if l.strip())
        if text:
            cues.append({"start": secs(m[1]), "end": secs(m[2]), "text": text, "source": "vtt"})
    return cues


def to_traditional(texts):
    try:
        from opencc import OpenCC
        cc = OpenCC("s2tw")
        return [cc.convert(t) for t in texts]
    except Exception:
        return texts


_FOREIGN = re.compile(r"[Ѐ-ӿ؀-ۿ฀-๿぀-ヿ가-힯]")


def run_asr(wav, device, model_name, duration):
    from faster_whisper import WhisperModel
    compute = "float16" if device == "cuda" else "int8"
    model = WhisperModel(model_name, device=device, compute_type=compute)
    raw, _ = model.transcribe(str(wav), language="zh", vad_filter=True, beam_size=5,
                              condition_on_previous_text=False,
                              initial_prompt="以下是繁體中文的教學影片逐字稿。")
    segs = []
    for s in raw:
        text = s.text.strip()
        # drop hallucinations: past the end, low confidence, repetition, foreign scripts
        if (s.start >= duration - 0.2 or not text or s.avg_logprob < -1.0
                or s.compression_ratio > 2.4 or s.no_speech_prob > 0.6 or _FOREIGN.search(text)):
            continue
        segs.append({"start": s.start, "end": min(s.end, duration), "text": text, "source": "asr",
                     "logprob": round(s.avg_logprob, 3)})
    for s, t in zip(segs, to_traditional([s["text"] for s in segs])):
        s["text"] = t
    del model
    return segs


# ---------------------------------------------------------------- keyframes
def extract_frames(video, out_dir, duration, max_frames=32):
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "_scene"
    tmp.mkdir(exist_ok=True)
    # scene-change frames with their pts
    res = subprocess.run([ffmpeg(), "-hide_banner", "-i", str(video), "-vf",
                          "select='gt(scene,0.15)',showinfo", "-vsync", "vfr",
                          str(tmp / "s_%04d.jpg")], stderr=subprocess.PIPE, text=True,
                         encoding="utf-8", errors="ignore")
    times = [float(x) for x in re.findall(r"pts_time:([\d.]+)", res.stderr)]
    scene = list(zip(times, sorted(tmp.glob("s_*.jpg"))))
    # uniform samples so slow-changing videos (handwriting) are still covered
    n_uniform = max(8, min(30, int(duration // 10)))
    uniform_t = [duration * (i + 0.5) / n_uniform for i in range(n_uniform)]
    picks = [(t, None) for t in uniform_t] + scene
    picks.sort(key=lambda x: x[0])
    # thin to max_frames (keep spread), always keep last frame separately
    if len(picks) > max_frames - 1:
        step = len(picks) / (max_frames - 1)
        picks = [picks[int(i * step)] for i in range(max_frames - 1)]
    frames = []
    for i, (t, src) in enumerate(picks):
        dst = out_dir / f"f{i:02d}_{t:06.1f}s.jpg"
        if src is not None:
            shutil.copy(src, dst)
        else:
            run([ffmpeg(), "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(dst)])
        frames.append({"t": round(t, 1), "path": dst.name})
    last_t = max(0.0, duration - 0.3)
    last = out_dir.parent / "last_frame.jpg"
    run([ffmpeg(), "-y", "-ss", f"{last_t:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(last)])
    shutil.rmtree(tmp, ignore_errors=True)
    return frames, last


def extract_at(video, times, out_dir):
    """Full-resolution frames at given seconds, each with a coordinate-grid twin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for t in times:
        dst = out_dir / f"t{float(t):06.1f}.jpg"
        run([ffmpeg(), "-y", "-ss", f"{float(t):.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(dst)])
        grid_overlay(dst, dst.with_name(dst.stem + "_grid.jpg"))
        made.append(str(dst))
    return made


def grid_overlay(src, out, zoom=None):
    """Draw a coordinate grid with labels so positions can be read off directly.
    zoom=(x0,y0,x1,y1): enlarge that region with a 0.01 grid; labels stay in full-frame coordinates."""
    from PIL import Image, ImageDraw
    from render import trim_border  # same edge trim as the renderer, so grid coords == spec coords
    im = trim_border(Image.open(src).convert("RGBA")).convert("RGB").resize((1280, 720))
    if zoom:
        x0, y0, x1, y1 = zoom
        crop = im.crop((int(x0 * 1280), int(y0 * 720), int(x1 * 1280), int(y1 * 720)))
        k = min(1280 / crop.width, 720 / crop.height)
        im = crop.resize((int(crop.width * k), int(crop.height * k)), Image.LANCZOS)
        d = ImageDraw.Draw(im, "RGBA")
        step = 0.01
        i0, i1 = int(x0 / step + 0.999), int(x1 / step)
        for i in range(i0, i1 + 1):
            x = (i * step - x0) / (x1 - x0) * im.width
            major = i % 5 == 0
            d.line([(x, 0), (x, im.height)], fill=(255, 0, 255, 170 if major else 60), width=1)
            if major:
                d.text((x + 2, 2), f"{i * step:.2f}", fill=(255, 0, 255, 255))
        j0, j1 = int(y0 / step + 0.999), int(y1 / step)
        for j in range(j0, j1 + 1):
            y = (j * step - y0) / (y1 - y0) * im.height
            major = j % 5 == 0
            d.line([(0, y), (im.width, y)], fill=(255, 0, 255, 170 if major else 60), width=1)
            if major:
                d.text((2, y + 2), f"{j * step:.2f}", fill=(255, 0, 255, 255))
        im.save(out, quality=90)
        return
    d = ImageDraw.Draw(im, "RGBA")
    for i in range(1, 20):
        x, y = i * 64, i * 36
        major = i % 2 == 0
        col = (255, 0, 255, 170) if major else (255, 0, 255, 70)
        d.line([(x, 0), (x, 720)], fill=col, width=1)
        d.line([(0, y), (1280, y)], fill=col, width=1)
        if major:
            d.text((x + 2, 2), f"{i / 20:.1f}", fill=(255, 0, 255, 255))
            d.text((2, y + 2), f"{i / 20:.1f}", fill=(255, 0, 255, 255))
    im.save(out, quality=88)


def grid_cli(argv):
    """run.py grid <image> [--zoom x0,y0,x1,y1]"""
    src = pathlib.Path(argv[0])
    zoom = None
    if "--zoom" in argv:
        zoom = [float(v) for v in argv[argv.index("--zoom") + 1].split(",")]
    # each zoom region gets its own file, so zooming twice does not overwrite the first one
    tag = "_zoom_" + "_".join(f"{v:.2f}" for v in zoom) if zoom else "_grid"
    out = src.with_name(src.stem + tag + ".jpg")
    grid_overlay(src, out, zoom)
    print(out)


def contact_sheet(frame_dir, frames, out, cols=4):
    from PIL import Image, ImageDraw
    ims = [Image.open(frame_dir / f["path"]).convert("RGB") for f in frames]
    if not ims:
        return
    w, h = 400, int(400 * ims[0].height / ims[0].width)
    rows = math.ceil(len(ims) / cols)
    sheet = Image.new("RGB", (cols * w, rows * (h + 22)), "white")
    d = ImageDraw.Draw(sheet)
    for i, (im, f) in enumerate(zip(ims, frames)):
        x, y = (i % cols) * w, (i // cols) * (h + 22)
        sheet.paste(im.resize((w, h)), (x, y + 22))
        d.text((x + 4, y + 4), f"{f['t']:.1f}s", fill="black")
    sheet.save(out, quality=85)


# ---------------------------------------------------------------- reference voice
def load_speaker_encoder(device):
    from speechbrain.inference.speaker import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    return EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                          savedir=str(pathlib.Path.home() / ".cache" / "askback" / "ecapa"),
                                          run_opts={"device": "cuda:0" if device == "cuda" else device},
                                          local_strategy=LocalStrategy.COPY)


def pick_reference(wav16, segments, ref_dir, device, min_len=4.0, max_len=12.0, vtt=None):
    """Find the dominant speaker (most speaking time) by clustering per-segment speaker
    embeddings, then build 4-12 s windows from consecutive segments of that speaker only
    and pick the cleanest one. Avoids mixing characters in multi-voice videos."""
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(str(wav16), dtype="float32")
    n = len(audio) / sr
    segs = [dict(s) for s in segments if min(s["end"], n) - s["start"] >= 0.8]
    if not segs:
        return None

    labels = np.zeros(len(segs), dtype=int)
    try:
        import torch
        enc = load_speaker_encoder(device)
        vecs = []
        for s in segs:
            x = torch.tensor(audio[int(s["start"] * sr):int(min(s["end"], n) * sr)]).unsqueeze(0)
            v = enc.encode_batch(x.to(device)).squeeze().detach().cpu().numpy()
            vecs.append(v / (np.linalg.norm(v) + 1e-9))
        E = np.stack(vecs)
        durs = np.array([s["end"] - s["start"] for s in segs])
        # greedy clustering: assign to the most similar centroid if cos > thr
        thr, cents, members = 0.55, [], []
        for i in np.argsort(-durs):
            if cents:
                sims = [float(E[i] @ c / (np.linalg.norm(c) + 1e-9)) for c in cents]
                j = int(np.argmax(sims))
                if sims[j] > thr:
                    members[j].append(i); cents[j] = E[members[j]].mean(0); labels[i] = j
                    continue
            cents.append(E[i].copy()); members.append([i]); labels[i] = len(cents) - 1
        talk = [durs[m].sum() for m in members]
        main = int(np.argmax(talk))
        for s, lab in zip(segs, labels):
            s["speaker"] = int(lab)
        speakers = [{"id": k, "seconds": round(float(t), 1)} for k, t in enumerate(talk)]
    except Exception as e:  # speaker model unavailable -> treat as one speaker
        print(f"[analyze] speaker embedding skipped: {e}", file=sys.stderr)
        main, speakers = 0, [{"id": 0, "seconds": None}]

    def windows(target):
        cands, cur = [], None
        for s_, lab in zip(segs, labels):
            ok = lab == target
            if ok and cur and s_["start"] - cur["end"] < 0.6 and s_["end"] - cur["start"] <= max_len:
                cur["end"] = s_["end"]; cur["text"] += "，" + s_["text"]; continue
            if cur and cur["end"] - cur["start"] >= min_len:
                cands.append(cur)
            cur = dict(start=s_["start"], end=min(s_["end"], n), text=s_["text"]) if ok else None
        if cur and cur["end"] - cur["start"] >= min_len:
            cands.append(cur)
        if not cands:  # fallback: longest segments of this speaker
            cands = sorted((dict(start=s_["start"], end=min(s_["end"], n), text=s_["text"])
                            for s_, lab in zip(segs, labels) if lab == target),
                           key=lambda c: c["start"] - c["end"])[:3]
        for c in cands:
            seg = audio[int(c["start"] * sr):int(c["end"] * sr)]
            rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-9)
            fr = seg[: max(400, len(seg) // 400 * 400)].reshape(-1, 400) if len(seg) >= 400 else seg.reshape(1, -1)
            frms = np.sqrt((fr ** 2).mean(1)) + 1e-9
            floor = float(np.percentile(frms, 10) / rms)  # high = music/noise under the voice
            c.update(rms=rms, noise_floor=floor, score=-floor * 1.5 - abs((c["end"] - c["start"]) - 8) * 0.05)
            if vtt:  # human subtitles are more accurate than ASR for the prompt text
                cues = [q["text"] for q in vtt if c["start"] - 0.3 <= (q["start"] + q["end"]) / 2 <= c["end"] + 0.3]
                if cues:
                    c["asr_text"], c["text"] = c["text"], "，".join(cues)
                    c["text_source"] = "vtt"
        cands.sort(key=lambda c: c["score"], reverse=True)
        return cands

    def cut(c, name):
        run([ffmpeg(), "-y", "-ss", f"{c['start']:.2f}", "-to", f"{c['end']:.2f}",
             "-i", str(wav16.parent / "audio_full.wav"), "-ac", "1", "-ar", "24000", str(ref_dir / name)])
        c["wav"] = name

    ref_dir.mkdir(parents=True, exist_ok=True)
    cands = windows(main)
    if not cands:
        return None
    for i, c in enumerate(cands[:3]):
        cut(c, "ref_main.wav" if i == 0 else f"ref_alt{i}.wav")
    # other speakers with enough speech (e.g. characters in animation): one reference each
    voices = []
    for spk in sorted(speakers, key=lambda x: -(x["seconds"] or 0)):
        if spk["id"] == main or (spk["seconds"] or 0) < 6:
            continue
        oc = windows(spk["id"])
        if not oc:
            continue
        cut(oc[0], f"speaker_{spk['id']}.wav")
        lines = [f'[{s_["start"]:.1f}s] {s_["text"]}' for s_, lab in zip(segs, labels) if lab == spk["id"]][:6]
        voices.append({"speaker": spk["id"], "seconds": spk["seconds"], "wav": oc[0]["wav"],
                       "text": oc[0]["text"], "sample_lines": lines})
        if len(voices) >= 3:
            break
    # speaking rate of the main speaker (Chinese chars + alnum per second of speech)
    spk_segs = [s_ for s_, lab in zip(segs, labels) if lab == main]
    n_chars = sum(len(re.findall(r"[一-鿿0-9A-Za-z]", s_["text"])) for s_ in spk_segs)
    secs = sum(s_["end"] - s_["start"] for s_ in spk_segs)
    rate = round(n_chars / secs, 2) if secs > 5 else None
    info = {"speech_rate_cps": rate, "wav": "ref_main.wav", "text": cands[0]["text"], "text_source": cands[0].get("text_source", "asr"),
            "start": cands[0]["start"], "end": cands[0]["end"], "main_speaker": main, "speakers": speakers,
            "other_voices": voices, "candidates": cands[:8], "segments": segs}
    (ref_dir / "ref.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    return info


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="input")
    ap.add_argument("--work", default="work")
    ap.add_argument("--asr-model", default="large-v3-turbo")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    inp, out = pathlib.Path(args.input), pathlib.Path(args.work) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    case = json.loads((inp / "case_input.json").read_text(encoding="utf-8"))
    (out / "case.json").write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
    video = inp / (case.get("video_path") or "prefix.mp4")
    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    timing = {}

    t0 = time.time()
    duration = probe_duration(video)
    run([ffmpeg(), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", str(out / "audio_16k.wav")])
    run([ffmpeg(), "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", "44100", str(out / "audio_full.wav")])
    timing["audio_extract"] = time.time() - t0

    t0 = time.time()
    asr = run_asr(out / "audio_16k.wav", device, args.asr_model, duration)
    timing["asr"] = time.time() - t0
    vtt = inp / "prefix.vtt"
    content = parse_vtt(vtt) if vtt.exists() else asr
    (out / "transcript.json").write_text(json.dumps(
        {"source": "vtt" if vtt.exists() else "asr", "segments": content, "asr_segments": asr},
        ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "transcript.txt").write_text("\n".join(
        f"[{s['start']:7.1f}-{s['end']:7.1f}] {s['text']}" for s in content), encoding="utf-8")

    t0 = time.time()
    frames, _ = extract_frames(video, out / "frames", duration)
    contact_sheet(out / "frames", frames, out / "contact_sheet.jpg")
    grid_overlay(out / "last_frame.jpg", out / "last_frame_grid.jpg")
    timing["frames"] = time.time() - t0

    t0 = time.time()
    ref = pick_reference(out / "audio_16k.wav", asr, out / "ref", device,
                         vtt=parse_vtt(vtt) if vtt.exists() else None)
    timing["reference"] = time.time() - t0

    (out / "timing.json").write_text(json.dumps(timing, indent=1), encoding="utf-8")
    rate = (ref or {}).get("speech_rate_cps") or 4.0
    # T7-T8 runs: pauses, scene changes and the intro card add 2-10 s on top of chars/rate (more scenes, more), so the
    # range is set to land the preview in its 62-66 s window; the preview estimate stays the final check.
    # the cloned voice speaks ~9% faster than the original (render.TTS_SPEEDUP), so more characters fit
    lo, hi = int(rate * 1.09 * 54), int(rate * 1.09 * 60)
    summary = {"speech_rate_cps": rate, "narration_chars_target": [lo, hi],
               "duration": round(duration, 1), "transcript_source": "vtt" if vtt.exists() else "asr",
               "n_segments": len(content), "n_frames": len(frames),
               "ref": ref and {k: ref[k] for k in ("wav", "text", "start", "end")}, "timing": timing}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

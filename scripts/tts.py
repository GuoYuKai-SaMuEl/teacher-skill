"""Synthesize every beat's narration with the cloned teacher voice.

    python scripts/tts.py --spec work/spec.json --out work/tts

Unchanged beats (same text + voice + backend) are reused from <out>/cache/, so re-running after
editing a few lines only synthesizes those lines.
Writes <out>/b000.wav ... and <out>/timing.json:
  {"backend": ..., "beats": [{"wav": ..., "dur": seconds, "text": spoken text}], "seconds": total wall time}
Beat order is scenes[*].beats[*] flattened, exactly as render.py reads it.
"""
import argparse, hashlib, json, pathlib, re, sys, time
import numpy as np
import soundfile as sf

_D = "零一二三四五六七八九"


def num2zh(n: int) -> str:
    if n < 10:
        return _D[n]
    if n >= 10000:
        hi, lo = divmod(n, 10000)
        return num2zh(hi) + "萬" + ("" if lo == 0 else ("零" if lo < 1000 else "") + num2zh(lo))
    out, zero = "", False
    for d, u in zip(str(n).zfill(4), ["千", "百", "十", ""]):
        d = int(d)
        if d == 0:
            zero = bool(out)
            continue
        if zero:
            out += "零"; zero = False
        out += ("" if (d == 1 and u == "十" and not out) else _D[d]) + u
    return out


# reading marks written by the agent right after a polyphone in `say`, e.g. 長{chang2}: sent to the TTS as pinyin,
# removed from subtitles
MARK = re.compile(r"\{([a-z]+[1-5])\}")


def unmarked(text: str) -> str:
    return MARK.sub("", text)


def split_marks(text: str):
    """'一樣長{chang2}' -> ('一樣長', {2: 'chang2'}): the reading belongs to the character just before the mark."""
    out, marks, pos = [], {}, 0
    for m in MARK.finditer(text):
        out.append(text[pos:m.start()])
        n = sum(len(x) for x in out)
        if n:
            marks[n - 1] = m.group(1)
        pos = m.end()
    out.append(text[pos:])
    return "".join(out), marks


def beat_text(say):
    """Spoken text of a beat without reading marks, plus the marks ({index: reading}) - the key used by
    readings.json, check.json and timing.json."""
    return split_marks(spoken(say).strip())


def spoken(text: str) -> str:
    """Last-resort normalisation; the storyboard should already be in spoken form. Reading marks are kept as is."""
    parts = re.split(r"(\{[a-z]+[1-5]\})", text)
    return "".join(p if MARK.fullmatch(p) else _spoken(p) for p in parts)


def _spoken(text: str) -> str:
    t = text
    t = re.sub(r"(\d+)\s*/\s*(\d+)", lambda m: f"{num2zh(int(m[2]))}分之{num2zh(int(m[1]))}", t)
    t = re.sub(r"(\d+)\.(\d+)", lambda m: num2zh(int(m[1])) + "點" + "".join(_D[int(c)] for c in m[2]), t)
    t = re.sub(r"\d+", lambda m: num2zh(int(m.group())) if len(m.group()) <= 8 else m.group(), t)
    for a, b in [("√", "根號"), ("≠", "不等於"), ("≈", "約等於"), ("=", "等於"), ("＋", "加"), ("+", "加"),
                 ("×", "乘以"), ("÷", "除以"), ("−", "減"), ("－", "減"), ("<", "小於"), (">", "大於"),
                 ("≤", "小於等於"), ("≥", "大於等於"), ("%", "趴"), ("°C", "度C"), ("…", "，")]:
        t = t.replace(a, b)
    return t


def trim(x, sr, thr_db=-42, keep=0.06):
    """Cut leading/trailing silence, keep a short margin."""
    if len(x) == 0:
        return x
    frame = int(0.02 * sr)
    n = len(x) // frame
    if n == 0:
        return x
    e = 20 * np.log10(np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(1)) + 1e-9)
    idx = np.where(e > e.max() + thr_db)[0]
    if len(idx) == 0:
        return x
    # a short burst at the very start followed by a gap is a leftover of the voice prompt (heard as a thump before
    # every sentence), not speech: start from the first sustained sound after the gap instead
    # shape test on 10 ms frames: a peak in the first 60 ms, then a dip >= 15 dB below it within 300 ms, then
    # sound rising again well above the dip -> cut at the dip
    a = max(0, idx[0] * frame - int(keep * sr))
    f10 = int(0.01 * sr)
    m10 = len(x) // f10
    if m10 > 40:
        e10 = 20 * np.log10(np.sqrt((x[: m10 * f10].reshape(m10, f10) ** 2).mean(1)) + 1e-9)
        head = e10[:6].max()
        dip = 3 + int(np.argmin(e10[3:30]))
        if e10[dip] <= head - 15 and e10[dip:].max() >= e10[dip] + 15 and head > e.max() + thr_db:
            a = dip * f10
    b = min(len(x), (idx[-1] + 1) * frame + int(keep * sr))
    y = x[a:b].copy()
    f = min(len(y) // 2, int(0.008 * sr))  # short fades: no click at either edge
    if f:
        ramp = np.linspace(0, 1, f, dtype=y.dtype)
        y[:f] *= ramp
        y[-f:] *= ramp[::-1]
    return y


def snr_db(wav):
    """Speech level (90th percentile of 20 ms frames) minus noise floor (10th percentile)."""
    x, sr = sf.read(str(wav), dtype="float32")
    x = x.mean(1) if x.ndim > 1 else x
    f = int(0.02 * sr); n = len(x) // f
    e = 20 * np.log10(np.sqrt((x[: n * f].reshape(n, f) ** 2).mean(1)) + 1e-9)
    return float(np.percentile(e, 90) - np.percentile(e, 10))


# Below this the background noise is audible and gets cloned into every sentence, so the reference is denoised.
# Cleaner references are not: for some speakers the denoised (16 kHz) prompt makes VoxCPM run away (T12 V02: 11
# failed generations in 6 sentences, 8x the time), and listeners heard no gain on references above ~24 dB.
DENOISE_BELOW_DB = 22


def prompt_kind(ref_wav):
    return "dn-pad" if snr_db(ref_wav) < DENOISE_BELOW_DB else "pad"


# ---------------------------------------------------------------- backends
class VoxCPMBackend:
    def __init__(self, model_id):
        from voxcpm import VoxCPM
        self.model = VoxCPM.from_pretrained(model_id)
        self.sr = self.model.tts_model.sample_rate
        self.v2 = "VoxCPM2" in model_id
        self.clean = {}

    def prompt(self, ref_wav, kind="pad"):
        """Voice prompt prepared once per reference and kind:
        - "dn-pad" only: denoised, so the original's background noise is not cloned into every sentence (and
          start/stop at each sentence boundary);
        - both: faded out + 0.4 s of silence: the reference clip is usually cut mid-speech, and the model continues
          that cut-off sound at the start of every sentence (heard as a thump)."""
        if (ref_wav, kind) not in self.clean:
            p = pathlib.Path(ref_wav)
            src = p
            if kind == "dn-pad" and self.model.denoiser is not None:
                src = p.with_name(p.stem + "_denoised.wav")
                if not src.exists():
                    self.model.denoiser.enhance(str(p), output_path=str(src))
            out = p.with_name(f"{p.stem}_prompt_{kind}.wav")
            x, sr = sf.read(str(src), dtype="float32")
            if x.ndim > 1:
                x = x.mean(1)
            f = min(len(x), int(0.03 * sr))
            x = x.copy()
            x[len(x) - f:] *= np.linspace(1, 0, f, dtype=np.float32)
            sf.write(str(out), np.concatenate([x, np.zeros(int(0.4 * sr), np.float32)]), sr)
            self.clean[(ref_wav, kind)] = str(out)
        return self.clean[(ref_wav, kind)]

    def say(self, text, ref_wav, ref_text, kind="pad"):
        ref_wav = self.prompt(ref_wav, kind)
        kw = dict(text=text, prompt_wav_path=ref_wav, prompt_text=ref_text, cfg_value=2.0, inference_timesteps=10)
        if self.v2:
            kw["reference_wav_path"] = ref_wav
        return np.asarray(self.model.generate(**kw), dtype=np.float32), self.sr


BACKENDS = {"voxcpm2": lambda: VoxCPMBackend("openbmb/VoxCPM2"),
            "voxcpm1.5": lambda: VoxCPMBackend("openbmb/VoxCPM1.5")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", default="work/tts")
    ap.add_argument("--backend", default="voxcpm2", choices=list(BACKENDS))
    ap.add_argument("--max-sec-per-char", type=float, default=0.45,
                    help="retry a beat once if its audio is longer than this many seconds per character")
    ap.add_argument("--listen", action="store_true",
                    help="after synthesis, listen to every new beat with the recogniser (check_audio.py) and "
                         "re-synthesize misread beats once, without reloading the TTS model")
    args = ap.parse_args()

    t0 = time.time()
    spec_path = pathlib.Path(args.spec)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    base = spec_path.parent
    voices = spec.get("voices") or {}
    if "teacher" not in voices:
        ref = json.loads((base / "analysis/ref/ref.json").read_text(encoding="utf-8"))
        voices["teacher"] = {"ref": "analysis/ref/" + ref["wav"], "text": ref["text"]}
    for v in voices.values():
        v["ref"] = str((base / v["ref"]).resolve()) if not pathlib.Path(v["ref"]).is_absolute() else v["ref"]

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "cache"
    cache_dir.mkdir(exist_ok=True)
    kinds = {}  # voice reference -> prompt kind ("dn-pad" or "pad", see prompt_kind)
    state = {"tts": None, "load_s": 0.0}  # model loaded lazily: an all-cached re-run skips loading entirely

    beats = [b for sc in spec["scenes"] for b in sc["beats"]]
    # reading guard (scripts/readings.py): marked polyphones and Taiwan readings are sent as inline pinyin ({chang2})
    rp = out / "readings.json"
    table = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}

    def synth(i):
        b = beats[i]
        text = beat_text(b.get("say", ""))[0]
        path = out / f"b{i:03d}.wav"
        if not text:
            return {"wav": None, "dur": 0.0, "text": ""}
        v = voices.get(b.get("voice", "teacher"), voices["teacher"])
        tts_text = table.get(text, {}).get("tts", text)
        salt = table.get(text, {}).get("salt", 0)  # bumped after listening: try this beat again
        if v["ref"] not in kinds:
            kinds[v["ref"]] = prompt_kind(v["ref"])

        def cache_file():
            key = hashlib.sha1(json.dumps([args.backend, tts_text, v["ref"], v["text"], kinds[v["ref"]], salt],
                                          ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
            return cache_dir / f"{key}.wav"
        hit = cache_file()
        if hit.exists():
            x, sr = sf.read(str(hit), dtype="float32")
            sf.write(path, x, sr)
            return {"wav": str(path.resolve()), "dur": round(len(x) / sr, 3), "text": text, "tts_text": tts_text,
                    "cached": True}
        if state["tts"] is None:
            t_load = time.time()
            state["tts"] = BACKENDS[args.backend]()
            state["load_s"] = time.time() - t_load
        tts = state["tts"]
        x, sr = tts.say(tts_text, v["ref"], v["text"], kinds[v["ref"]])
        x = trim(x, sr)
        # guard against run-away generations (way too long for the text): retry once
        n_chars = len(re.sub(r"[^一-鿿0-9A-Za-z]", "", text)) or 1
        if len(x) / sr / n_chars > args.max_sec_per_char:
            if kinds[v["ref"]] == "dn-pad":  # the denoised prompt makes some voices run away: drop it for this voice
                kinds[v["ref"]] = "pad"
                hit = cache_file()
            print(f"[tts] beat {i}: {len(x)/sr:.1f}s for {n_chars} chars looks run-away, retrying "
                  f"(prompt: {kinds[v['ref']]})", file=sys.stderr)
            x2, sr = tts.say(tts_text, v["ref"], v["text"], kinds[v["ref"]])
            x2 = trim(x2, sr)
            if len(x2) < len(x):
                x = x2
        sf.write(path, x, sr)
        sf.write(hit, x, sr)
        print(f"[tts] {i + 1}/{len(beats)} {len(x) / sr:.1f}s  {text[:30]}", flush=True)
        return {"wav": str(path.resolve()), "dur": round(len(x) / sr, 3), "text": text, "tts_text": tts_text}

    rows = [synth(i) for i in range(len(beats))]
    cached = sum(1 for r in rows if r.get("cached"))

    checks, t_listen = {}, 0.0
    if args.listen:
        import check_audio
        t1 = time.time()
        old = {}
        cp = out / "check.json"
        if cp.exists():  # beats that were already checked with the same audio are not checked again
            old = {r["text"]: r for r in json.loads(cp.read_text(encoding="utf-8")).get("beats", [])
                   if r.get("tts_text")}
        lis = None
        redo = []
        for i, r in enumerate(rows):
            if not r["wav"]:
                continue
            prev = old.get(r["text"])
            if r.get("cached") and prev and prev.get("tts_text") == r["tts_text"]:
                checks[i] = prev
                continue
            if lis is None:
                lis = check_audio.Listener()
            checks[i] = {**lis.check(i, r["wav"], r["text"], table.get(r["text"], {}).get("marks")),
                         "tts_text": r["tts_text"]}
            if check_audio.plan_fixes(table, checks[i]):
                redo.append(i)
        if redo:
            rp.write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[listen] re-synthesizing {len(redo)} beat(s) that sounded wrong: {redo}", flush=True)
            for i in redo:
                rows[i] = synth(i)
                checks[i] = {**lis.check(i, rows[i]["wav"], rows[i]["text"],
                                         table.get(rows[i]["text"], {}).get("marks")),
                             "tts_text": rows[i]["tts_text"], "retried": True,
                             "first": checks[i]["problems"] or "garbled"}
        cp.write_text(json.dumps({"beats": [checks[i] for i in sorted(checks)]}, ensure_ascii=False, indent=1),
                      encoding="utf-8")
        check_audio.report([checks[i] for i in sorted(checks)])
        t_listen = time.time() - t1

    total = round(time.time() - t0, 1)
    (out / "timing.json").write_text(json.dumps({"backend": args.backend, "load_seconds": round(state["load_s"], 1),
                                                 "listen_seconds": round(t_listen, 1), "seconds": total,
                                                 "prompts": {pathlib.Path(k).name: kd for k, kd in kinds.items()},
                                                 "beats": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    speech = sum(r["dur"] for r in rows)
    print(json.dumps({"beats": len(rows), "cached": cached, "speech_seconds": round(speech, 1), "wall_seconds": total}))


if __name__ == "__main__":
    main()

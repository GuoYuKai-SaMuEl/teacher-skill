"""Listen to every synthesized beat with the recogniser and compare it with the script, syllable by syllable
(pinyin with tones), to catch misread characters. The recogniser often writes a different character with the same
sound, so only a different *sound* counts.

    python scripts/check_audio.py --tts work/tts/timing.json [--fix]      (tts env: needs funasr)

Recogniser: SenseVoice-Small (FunASR). T14: replaces Whisper large-v3-turbo; on 67 human-judged characters it
caught more misreadings (24/27 vs 20/27) with fewer false alarms (6/40 vs 10/40), about 8x faster
(lab/exp_t14/README.md). Whisper stays in analyze.py (transcripts) and in the lab metrics.
Script side: each character must sound like its reading *in this sentence* (the agent's mark, the Taiwan list,
else pypinyin's context reading), tone included, so 約 heard as 越 or 湯 heard as 楊 count. Recogniser side: any
dictionary reading of the character it wrote (except HEARD: 中 counts as zhōng, so 重 read as 鐘 is caught, T15).

With --fix, each misheard character gets a forced inline pinyin in work/tts/readings.json, so the next `tts` run
re-synthesizes only those beats.
Writes work/tts/check.json ({"fixes_added": n, "beats": [...]}).
"""
import argparse, json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tts import num2zh  # noqa: E402
import readings  # noqa: E402

_S2T = None


def to_traditional(t):
    global _S2T
    if _S2T is None:
        import opencc
        _S2T = opencc.OpenCC("s2tw")
    return _S2T.convert(t)

# particles and function words the recogniser swaps by itself; not counted
STOP = set("的了是也啊呢嗎吧呀喔哦嗯好那這就")


def norm(t):
    for a, b in [("√", "根號"), ("=", "等於"), ("+", "加"), ("×", "乘"), ("÷", "除以")]:
        t = t.replace(a, b)
    t = re.sub(r"\d+", lambda m: num2zh(int(m.group())) if len(m.group()) <= 8 else m.group(), t)
    return re.sub(r"[^一-鿿A-Za-z]", "", t).lower()


def align(a, b):
    """Levenshtein alignment -> [(op, i, j)]"""
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("eq" if a[i - 1] == b[j - 1] else "sub", i - 1, j - 1)); i -= 1; j -= 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("del", i - 1, None)); i -= 1
        else:
            ops.append(("ins", None, j - 1)); j -= 1
    return ops[::-1]


def syllable(p):
    """'zhang3' -> 'zan3'. Taiwan Mandarin merges -eng/-en, -ing/-in and zh/z, ch/c, sh/s; the cloned teacher
    may too, and listeners do not mind. No tone number = neutral tone (5)."""
    m = re.match(r"([a-zv]+)(\d?)", p.replace("ü", "v"))
    base = re.sub(r"^([zcs])h", r"\1", re.sub(r"(?<=[ei])ng$", "n", m.group(1)))
    return base + (m.group(2) or "5")


class Sound:
    """The toned syllables a character may stand for; two Sounds match when they share one (a neutral tone
    matches any tone) or are the same character."""
    def __init__(self, char, syls):
        self.char, self.raw = char, sorted(syls)
        self.syls = {syllable(x) for x in syls}

    def __eq__(self, other):
        if readings._t2s(self.char) == readings._t2s(other.char) or {self.char, other.char} <= set("兩二"):
            return True  # the recogniser writes 2000 for 兩千
        a, b = self.syls, other.syls
        if any(x.endswith("5") for x in a | b):
            a, b = {x[:-1] for x in a}, {x[:-1] for x in b}
        return bool(a & b)

    def __ne__(self, other):
        return not self == other


# what the recogniser means when it writes these: 中 is zhōng (it writes 重 for zhòng), so 重 -> 中 is a misreading
HEARD = {"中": {"zhong1"}}


def all_readings(c):
    if c in HEARD:
        return HEARD[c]
    from pypinyin import pinyin, Style
    return {p for x in {c, readings._t2s(c)}
            for p in pinyin(x, style=Style.TONE3, heteronym=True, neutral_tone_with_five=True, errors="ignore")[0]}


def sounds(text, script=True, marks=None):
    """[(index, Sound)] for the Han characters of text. Script: the reading in this sentence (mark, Taiwan list,
    else pypinyin's context reading). Recogniser's text: every dictionary reading (it picks characters by context,
    not by the reading it heard)."""
    ctx = readings.context_readings(text) if script else None
    out = []
    for m in re.finditer(r"[一-鿿]", text):
        i, c = m.start(), m.group()
        r = (readings.intended(text, i, marks) or ctx[i]) if script else None
        syls = {r} if r else all_readings(c)
        if r and c in "一不":  # tone sandhi: any tone of yi / bu
            syls = {re.sub(r"\d", "", r) + t for t in "1245"}
        out.append((i, Sound(c, syls)))
    return out


class Listener:
    """Recogniser + comparison, usable from this script or inside tts.py (tts env, model kept loaded)."""

    def __init__(self):
        try:
            import torch
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            dev = "cpu"
        from funasr import AutoModel
        self.model = AutoModel(model="iic/SenseVoiceSmall", device=dev, disable_update=True)

    def check(self, k, wav, text, marks=None):
        r = self.model.generate(input=str(wav), language="zh", use_itn=False, disable_pbar=True)
        heard = to_traditional(re.sub(r"<\|[^|]*\|>", "", r[0]["text"]))  # drop <|zh|><|NEUTRAL|>... tags
        ref, hyp = sounds(text, marks=marks), sounds(norm(heard), script=False)
        ops = align([r[1] for r in ref], [h[1] for h in hyp])
        problems = []
        for op, i, j in ops:
            # a dropped character counts too (the TTS skipped it, or said something the recogniser could not
            # place)
            if op in ("sub", "del") and ref[i][1].char not in STOP:
                problems.append({"index": ref[i][0], "char": ref[i][1].char, "expected": "/".join(ref[i][1].raw),
                                 "heard": f"{hyp[j][1].char}({'/'.join(hyp[j][1].raw)})" if j is not None
                                 else "(missing)"})
        n_edit = sum(1 for op, *_ in ops if op != "eq")
        garbled = n_edit > max(3, len(ref) // 4)
        return {"beat": k, "text": text, "heard": heard, "problems": problems, "edits": n_edit, "garbled": garbled,
                "flagged": bool(problems) or garbled}


def plan_fixes(table, row, max_fix=3):
    """Update the readings table for a flagged beat: misheard characters are sent as inline pinyin; a garbled
    beat (or one with many misheard characters) also gets a fresh take. Returns True if the beat should be
    re-synthesized. (T12: a garbled beat used to get only a fresh take, so 鈉/霧 were never sent as pinyin.)"""
    if not row["flagged"]:
        return False
    many = row["garbled"] or len(row["problems"]) > max_fix
    # when nearly everything differs the audio is noise, not misreadings: then only a fresh take
    idx = [p["index"] for p in row["problems"]] if len(row["problems"]) <= 2 * max_fix else []
    readings.fix_chars(table, row["text"], idx, fresh=many)
    return True


def report(rows):
    flagged = [r for r in rows if r["flagged"]]
    if not flagged:
        print(f"[check] all {len(rows)} beats sound as written")
        return
    print(f"[check] {len(flagged)} beat(s) may still be misread (the recogniser can also mishear; a different "
          f"character with the same sound is never flagged):")
    for r in flagged:
        what = ", ".join(f"{p['char']} expected {p['expected']} heard {p['heard']}" for p in r["problems"]) or \
            f"{r['edits']} differences (garbled?)"
        print(f"  beat {r['beat']}: {what}\n    text : {r['text']}\n    heard: {r['heard']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", default="work/tts/timing.json")
    ap.add_argument("--fix", action="store_true", help="plan re-synthesis of flagged beats in readings.json")
    a = ap.parse_args()
    tdir = pathlib.Path(a.tts).parent
    timing = json.loads(pathlib.Path(a.tts).read_text(encoding="utf-8"))
    table = readings.load(tdir / "readings.json")
    lis = Listener()
    rows, fixes = [], 0
    for k, b in enumerate(timing["beats"]):
        if b.get("wav"):
            rows.append(lis.check(k, b["wav"], b["text"], table.get(b["text"], {}).get("marks")))
            if a.fix:
                fixes += plan_fixes(table, rows[-1])
    if a.fix and fixes:
        (tdir / "readings.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    (tdir / "check.json").write_text(json.dumps({"fixes_added": fixes, "beats": rows}, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    report(rows)


if __name__ == "__main__":
    main()

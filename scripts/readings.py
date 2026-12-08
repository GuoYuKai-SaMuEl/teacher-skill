"""Reading guard: keep the TTS from misreading Chinese characters.

VoxCPM accepts inline pinyin with tone numbers ({chang2}), so a character whose reading is known for sure is sent
as pinyin instead of the character. Only the audio changes; subtitles keep the original text. A reading is known
when
  - the agent marked it in `say` right after the character, e.g. 一樣長{chang2} (polyphones whose readings are
    both common - the agent knows what the sentence means; a word list does not), or
  - the character is in TW: the Taiwan reading differs from the model's default (質 zhí, 約 yuē), whatever the
    context.
A few characters are sent as a same-sound character instead (SAME_SOUND: 重 zhòng -> 眾), where pinyin itself made
the model misread.
Everything else is left to the model: most polyphones are read correctly from context (T0-T5, no guard), and a
curated word list caused new misreadings (多重, 對調, 長在, 粒子彈回來 -> 子彈).

    python scripts/readings.py --spec work/spec.json --out work/tts     # writes work/tts/readings.json

readings.json = {"<spoken text, no marks>": {"tts": "<text sent to the TTS>", "marks": {index: reading},
                                            "subs": [[i, char, reading, "{reading}"]], "force": [indices],
                                            "salt": n}}   (tts e.g. "一樣{chang2}")
After listening, check_audio.py adds forced indices (fix_chars) (a misheard character is then sent as pinyin) or bumps the
salt (re-synthesize).
"""
import argparse, json, pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from tts import beat_text  # noqa: E402

HAN = re.compile(r"[一-鿿]")
# Taiwan standard readings that differ from the model's default (common in school subjects)
TW = {"質": "zhi2", "期": "qi2", "微": "wei2", "危": "wei2", "研": "yan2", "企": "qi4", "暫": "zhan4", "頻": "pin2",
      "綜": "zong4", "擁": "yong3", "液": "yi4", "殼": "ke2", "垃": "le4", "圾": "se4", "肖": "xiao4", "穴": "xue2",
      "迄": "qi4", "癌": "yan2", "崖": "ya2", "約": "yue1"}
# sent as a single-reading character with the same sound instead of pinyin: VoxCPM read {zhong4} as zhōng in 9 of
# 20 takes, 眾 in 0 of 20 (T15, lab/exp_t15)
SAME_SOUND = {("重", "zhong4"): "眾"}


def _int_keys(marks):
    return {int(k): v for k, v in (marks or {}).items()}


def intended(text, i, marks=None):
    """Intended reading of text[i] if it is known for sure (the agent's mark, or the Taiwan list), else None."""
    marks = _int_keys(marks)
    if i in marks:
        return marks[i]
    return TW.get(text[i])


_T2S = None


def _t2s(t):
    global _T2S
    if _T2S is None:
        import opencc
        _T2S = opencc.OpenCC("t2s")
    return _T2S.convert(t)


def context_readings(text):
    """pypinyin's reading of each character of text within its sentence (looked up on the Simplified text),
    e.g. 'ce4'; None for non-Han characters."""
    from pypinyin import pinyin, Style
    s = _t2s(text)
    if len(s) != len(text):
        s = text
    r = pinyin(s, style=Style.TONE3, neutral_tone_with_five=True, errors=lambda x: [None] * len(x))
    return [x[0].replace("ü", "v") if x[0] else None for x in r] + [None] * (len(text) - len(r))


def context_reading(text, i):
    return context_readings(text)[i]


def guard(text, marks=None, force=()):
    """Return (tts_text, subs): characters with a known reading (marked, Taiwan list) or forced after listening
    are sent as inline pinyin (or as a same-sound character, SAME_SOUND)."""
    chars, subs = list(text), []
    for m in HAN.finditer(text):
        i, c = m.start(), m.group()
        r = intended(text, i, marks)
        if r is None and i in force:
            # already heard wrong: use the dictionary's reading of it in this sentence (its common reading; many
            # characters list rare extra readings, e.g. 側 ce/ze/zhai)
            r = context_reading(text, i)
        if r:
            chars[i] = SAME_SOUND.get((c, r), "{" + r + "}")
            subs.append([i, c, r, chars[i]])
    return "".join(chars), subs


def load(path):
    p = pathlib.Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _row(table, text):
    return table.get(text) or {"tts": text, "marks": {}, "subs": [], "force": [], "salt": 0}


def fix_chars(table, text, indices, fresh=False):
    """After the recogniser heard these characters wrong: send them as pinyin (their reading in this sentence).
    A fresh take (new salt) is also asked for when `fresh`, or when nothing changed. Returns True."""
    row = _row(table, text)
    force = set(row.get("force", [])) | set(indices)
    new, subs = guard(text, row.get("marks"), force)
    changed = new != row.get("tts", text)
    row = {**row, "tts": new, "subs": subs, "force": sorted(force)}
    if fresh or not changed:
        row["salt"] = row.get("salt", 0) + 1
    table[text] = row
    return True


def retry(table, text):
    """Ask for a fresh take of the whole beat (garbled audio, or an unknown reading)."""
    row = _row(table, text)
    table[text] = {**row, "salt": row.get("salt", 0) + 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="work/spec.json")
    ap.add_argument("--out", default="work/tts")
    a = ap.parse_args()
    spec = json.loads(pathlib.Path(a.spec).read_text(encoding="utf-8"))
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = load(out / "readings.json")
    table, n = {}, 0
    for b in (b for s in spec.get("scenes", []) for b in s.get("beats", [])):
        text, marks = beat_text(b.get("say", ""))
        if not text:
            continue
        prev = old.get(text, {})  # keep fixes from earlier listening rounds
        force = set(prev.get("force", []))
        tts_text, subs = guard(text, marks, force)
        table[text] = {"tts": tts_text, "marks": marks, "subs": subs, "force": sorted(force),
                       "salt": prev.get("salt", 0)}
        n += len(subs)
    (out / "readings.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[readings] {n} character(s) sent to the TTS as pinyin (subtitles unchanged): "
          + " ".join(f"{s[1]}->{s[3]}" for r in table.values() for s in r["subs"])[:400])


if __name__ == "__main__":
    main()

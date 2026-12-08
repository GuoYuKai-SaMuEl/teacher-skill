"""Render a storyboard spec (JSON) + per-beat narration audio into an MP4.

    python scripts/render.py --spec work/spec.json --tts work/tts/timing.json --out output/answer.mp4
    python scripts/render.py --spec work/spec.json --placeholder --out work/preview.mp4   # silent, estimated timing
    python scripts/render.py --spec work/spec.json --placeholder --stills work/stills    # one PNG per beat end

Coordinates are normalized (0-1) on a 16:9 canvas; sizes are pixels at 720p.
See docs/SPEC.md for the full schema.
"""
import argparse, json, math, pathlib, re, shutil, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = pathlib.Path(__file__).resolve().parent
W, H = 1280, 720
AI_LABEL = "AI 生成教學示範，非原講者本人"
DEFAULT_COLORS = {"bg": "#000000", "main": "#ffffff", "hand": "#e8e66a", "accent": "#5bd1c4", "warn": "#ff6b6b",
                  "dark": "#222222", "light": "#f5f2ea"}

# ---------------------------------------------------------------- fonts
FONT_CANDIDATES = {
    "hand": ["LXGWWenKaiTC-Regular.ttf", "LXGWWenKaiTC-Medium.ttf", "kaiu.ttf", "NotoSansTC-VF.ttf",
             "NotoSansCJK-Regular.ttc", "NotoSansTC-Regular.otf"],
    "sans": ["NotoSansTC-VF.ttf", "NotoSansTC-Regular.otf", "NotoSansCJK-Regular.ttc", "msjh.ttc"],
    "bold": ["NotoSansTC-Bold.otf", "NotoSansCJK-Bold.ttc", "msjhbd.ttc", "NotoSansTC-VF.ttf"],
    "serif": ["NotoSerifTC-VF.ttf", "NotoSerifTC-Regular.otf", "NotoSerifCJK-Regular.ttc", "mingliu.ttc"],
}
FONT_DIRS = [pathlib.Path.home() / ".cache" / "askback" / "fonts", HERE.parent / "assets" / "fonts",
             pathlib.Path("C:/Windows/Fonts"), pathlib.Path("/usr/share/fonts"), pathlib.Path("/usr/local/share/fonts"),
             pathlib.Path.home() / ".local/share/fonts", pathlib.Path("/System/Library/Fonts"),
             pathlib.Path("/Library/Fonts")]
_font_cache = {}


def find_font_file(kind):
    for name in FONT_CANDIDATES.get(kind, FONT_CANDIDATES["sans"]):
        for d in FONT_DIRS:
            if d.exists():
                hit = d / name if (d / name).exists() else next(iter(d.rglob(name)), None)
                if hit:
                    return str(hit)
    if kind != "sans":
        return find_font_file("sans")
    sys.exit("No CJK font found. Run scripts/setup_env.py (downloads fonts) first.")


def font(kind, size):
    key = (kind, int(size))
    if key not in _font_cache:
        path = find_font_file(kind)
        f = ImageFont.truetype(path, int(size))
        if "VF" in pathlib.Path(path).name:  # variable font: default instance is Thin -> pick a real weight
            try:
                f.set_variation_by_name("Bold" if kind == "bold" else "Regular")
            except Exception:
                pass
        _font_cache[key] = f
    return _font_cache[key]


_cmaps = {}


def _cmap(path):
    if path not in _cmaps:
        try:
            from fontTools.ttLib import TTFont
            t = TTFont(path, fontNumber=0, lazy=True)
            _cmaps[path] = set(t.getBestCmap() or {})
        except Exception:
            _cmaps[path] = None  # unknown -> assume everything is covered
    return _cmaps[path]


def _fallback_path(kind):
    import matplotlib
    d = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    return str(d / ("DejaVuSans-Bold.ttf" if kind == "bold" else "DejaVuSans.ttf"))


class TextFont:
    """CJK font + per-character fallback (DejaVu) for glyphs it lacks, e.g. ≈ − ≠ α."""

    def __init__(self, kind, size):
        self.kind, self.size = kind, int(size)
        self.main = font(kind, size)
        self.cmap = _cmap(find_font_file(kind))
        self._fb = None

    @property
    def fb(self):
        if self._fb is None:
            self._fb = ImageFont.truetype(_fallback_path(self.kind), self.size)
        return self._fb

    def runs(self, text):
        out = []
        for ch in text:
            f = self.main if (self.cmap is None or ord(ch) in self.cmap or ch.isspace()) else self.fb
            if out and out[-1][1] is f:
                out[-1][0] += ch
            else:
                out.append([ch, f])
        return out

    def getlength(self, text):
        return sum(f.getlength(t) for t, f in self.runs(text))

    def getmetrics(self):
        return self.main.getmetrics()

    def draw(self, d, xy, text, **kw):
        """xy is the top-left of the line box of the main font; every run shares one baseline."""
        x, y = xy
        base = y + self.main.getmetrics()[0]
        for t, f in self.runs(text):
            d.text((x, base), t, font=f, anchor="ls", **kw)
            x += f.getlength(t)


_tfont_cache = {}


def tfont(kind, size):
    key = (kind, int(size))
    if key not in _tfont_cache:
        _tfont_cache[key] = TextFont(kind, size)
    return _tfont_cache[key]


# ---------------------------------------------------------------- helpers
def color(c, style, alpha=None):
    c = style.get("colors", {}).get(c, DEFAULT_COLORS.get(c, c))
    c = c.lstrip("#")
    rgba = tuple(int(c[i:i + 2], 16) for i in (0, 2, 4)) + ((int(c[6:8], 16),) if len(c) == 8 else (255,))
    if alpha is not None:
        rgba = rgba[:3] + (int(alpha * 255),)
    return rgba


def px(x, y):
    return int(round(x * W)), int(round(y * H))


def wrap(text, f, max_w):
    lines = []
    for para in text.split("\n"):
        cur = ""
        for ch in para:
            if f.getlength(cur + ch) > max_w and cur:
                lines.append(cur); cur = ch
            else:
                cur += ch
        lines.append(cur)
    return lines


def ease(t):
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def resolve(path, base):
    p = pathlib.Path(path)
    return p if p.is_absolute() else (base / p)


# ---------------------------------------------------------------- sprites
class Element:
    """Pre-rendered sprite (RGBA) + placement + animation."""

    def __init__(self, spec, style, base_dir):
        self.spec, self.id, self.kind = spec, spec.get("id"), spec["type"]
        self.anim = spec.get("anim", "write" if self.kind in ("text", "math", "line", "arrow", "rect",
                                                             "circle", "strike") else "fade")
        self.vector = self.kind in ("line", "arrow", "rect", "circle", "strike", "highlight", "particles")
        self.elapsed = 1e9  # seconds since the element appeared; set per frame by render()
        self.beat_len = 1.0
        self.moves = []
        # draw order: highlights and filled boxes sit under text/formulas; override with "z"
        self.z = spec.get("z", -1 if self.kind == "highlight" or (self.kind == "rect" and spec.get("fill")) else 0)
        self.style = style
        if not self.vector:
            self.sprite = self.make_sprite(base_dir)
            self.place()

    # -- raster sprites
    def make_sprite(self, base_dir):
        s, st = self.spec, self.style
        if self.kind == "text":
            f = tfont(s.get("font", st.get("font", "sans")), s.get("size", 40))
            max_w = s.get("max_width", 0.9) * W
            lines = wrap(s["text"], f, max_w)
            asc, desc = f.getmetrics()
            lh = int((asc + desc) * s.get("line_height", 1.25))
            w = int(max(f.getlength(l) for l in lines)) + 8
            pad = int(s.get("pad", 14 if (s.get("box") or s.get("border")) else 4))
            img = Image.new("RGBA", (w + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            if s.get("box") or s.get("border"):
                d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=s.get("radius", 14),
                                    fill=color(s["box"], st) if s.get("box") else None,
                                    outline=color(s["border"], st) if s.get("border") else None, width=3)
            stroke = s.get("stroke")
            self.line_boxes = []
            for i, l in enumerate(lines):
                if s.get("align", "left") == "center":
                    x = pad + (w - f.getlength(l)) / 2
                else:
                    x = pad
                y = pad + i * lh
                f.draw(d, (x, y), l, fill=color(s.get("color", "main"), st),
                       stroke_width=2 if stroke else 0, stroke_fill=color(stroke, st) if stroke else None)
                self.line_boxes.append((int(x), y, int(x + f.getlength(l)) + 4, y + lh))
            return img
        if self.kind == "math":
            return render_math(s["tex"], s.get("size", 44), color(s.get("color", "main"), st),
                               s.get("font", st.get("font", "sans")))
        if self.kind == "image":
            im = Image.open(resolve(s["src"], base_dir)).convert("RGBA")
            if s.get("crop"):
                x0, y0, x1, y1 = s["crop"]
                im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
            if s.get("key"):  # remove a flat background colour (e.g. white) -> transparent
                arr = np.array(im).astype(np.int16)
                kc = np.array(color(s["key"], st)[:3])
                dist = np.abs(arr[..., :3] - kc).sum(-1)
                arr[..., 3] = np.where(dist < s.get("key_tol", 60), 0, arr[..., 3])
                im = Image.fromarray(arr.astype(np.uint8))
            tw = int(s.get("w", 0.3) * W)
            th = int(im.height * tw / im.width)
            im = im.resize((tw, th), Image.LANCZOS)
            if s.get("flip"):
                im = im.transpose(Image.FLIP_LEFT_RIGHT)
            if s.get("border"):
                b = Image.new("RGBA", (tw + 12, th + 12), color(s["border"], st))
                b.alpha_composite(im, (6, 6)); im = b
            return im
        raise ValueError(f"unknown element type {self.kind}")

    def place(self):
        s = self.spec
        x, y = px(s.get("x", 0.5), s.get("y", 0.5))
        anchor = s.get("anchor", "mm")
        # keep the element inside a safe margin: shrink if it would overflow the canvas
        m = int(0.02 * W)
        w, h = self.sprite.size
        room_x = {"l": W - m - x, "m": 2 * min(x - m, W - m - x), "r": x - m}[anchor[0]]
        room_y = {"t": H - m - y, "m": 2 * min(y - m, H - m - y), "b": y - m}[anchor[1]]
        k = min(1.0, room_x / w if w else 1, room_y / h if h else 1)
        if k < 1.0:
            self.sprite = self.sprite.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
            if hasattr(self, "line_boxes"):
                self.line_boxes = [tuple(int(v * k) for v in b) for b in self.line_boxes]
            print(f"[render] element {self.id or self.kind} shrunk to {k:.2f} to fit the canvas", file=sys.stderr)
        w, h = self.sprite.size
        ox = {"l": 0, "m": w // 2, "r": w}[anchor[0]]
        oy = {"t": 0, "m": h // 2, "b": h}[anchor[1]]
        self.pos = (x - ox, y - oy)

    # -- motion ("to": move / scale / fade during the beat, once or back and forth)
    # moves: [(seconds after appearing, {"dx","dy","scale","alpha","origin","dur","repeat","loop"})], from the
    # element's own "to" and from later beats' "change"; they add up (dx/dy) and multiply (scale/alpha)
    def motion_end(self):
        """Seconds after appearing when the element stops changing (inf: never, e.g. particles, loops)."""
        if self.kind == "particles":
            return math.inf
        ends = [math.inf if m.get("loop") else t0 + m.get("dur", 1.0) * (2 * m["repeat"] if m.get("repeat") else 1)
                for t0, m in self.moves]
        return max(ends, default=0.0)

    def motion(self):
        """(dx px, dy px, sx, sy, alpha) at self.elapsed, or None when unmoved."""
        dx = dy = 0.0
        sx = sy = a = 1.0
        moved = False
        for t0, m in self.moves:
            u = (self.elapsed - t0) / max(0.05, m.get("dur", 1.0))
            if u <= 0:
                continue
            if m.get("loop") or m.get("repeat"):  # back and forth
                if not m.get("loop") and u >= 2 * m["repeat"]:
                    continue
                c = u % 2
                k = ease(c if c <= 1 else 2 - c)
            else:
                k = ease(u)
            sc = m.get("scale", 1.0)
            msx, msy = (sc, sc) if isinstance(sc, (int, float)) else sc
            dx += k * m.get("dx", 0) * W; dy += k * m.get("dy", 0) * H
            sx *= 1 + k * (msx - 1); sy *= 1 + k * (msy - 1); a *= 1 + k * (m.get("alpha", 1.0) - 1)
            moved = True
        return (dx, dy, sx, sy, a) if moved else None

    def bbox(self):
        s = self.spec
        if not self.vector:
            return self.pos[0], self.pos[1], self.pos[0] + self.sprite.width, self.pos[1] + self.sprite.height
        pts = s.get("points") or s.get("path") or [s["box"][:2], s["box"][2:]]
        pts = [px(*p) for p in pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    # -- drawing at progress p (0..1)
    def draw(self, frame, p):
        if p <= 0:
            return
        mo = self.motion()
        if mo and mo != (0, 0, 1, 1, 1):
            dx, dy, sx, sy, a = mo
            layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
            self._draw(layer, p)
            x0, y0, x1, y1 = self.bbox()
            # fixed point when scaling, e.g. "mb" = bottom centre
            org = next((m["origin"] for _, m in self.moves if m.get("origin")), "mm")
            cx = {"l": x0, "m": (x0 + x1) / 2, "r": x1}[org[0]]
            cy = {"t": y0, "m": (y0 + y1) / 2, "b": y1}[org[1]]
            sx, sy = max(sx, 1e-3), max(sy, 1e-3)
            layer = layer.transform(frame.size, Image.AFFINE,
                                    (1 / sx, 0, cx - (cx + dx) / sx, 0, 1 / sy, cy - (cy + dy) / sy),
                                    resample=Image.BILINEAR)
            if a < 1:
                layer.putalpha(layer.getchannel("A").point(lambda v: int(v * max(0.0, a))))
            frame.alpha_composite(layer)
            return
        self._draw(frame, p)

    def _draw(self, frame, p):
        if self.kind == "particles":
            return self.draw_particles(frame, p)
        if self.vector:
            return self.draw_vector(frame, p)
        sp = self.sprite
        if self.anim == "write" and p < 1:
            sp = self.reveal(sp, p)
        elif self.anim in ("fade", "pop") and p < 1:
            a = ease(p)
            sp = sp.copy()
            sp.putalpha(sp.getchannel("A").point(lambda v: int(v * a)))
            if self.anim == "pop":
                k = 0.85 + 0.15 * a
                sp = sp.resize((max(1, int(sp.width * k)), max(1, int(sp.height * k))))
                cx, cy = self.pos[0] + self.sprite.width // 2, self.pos[1] + self.sprite.height // 2
                frame.alpha_composite(sp, (cx - sp.width // 2, cy - sp.height // 2))
                return
        frame.alpha_composite(sp, (max(-sp.width + 1, self.pos[0]), max(-sp.height + 1, self.pos[1])))

    def reveal(self, sp, p):
        """Handwriting-style wipe: line by line, left to right. A text box stays visible;
        only the glyphs are revealed."""
        mask = Image.new("L", sp.size, 0)
        d = ImageDraw.Draw(mask)
        boxes = getattr(self, "line_boxes", None) or [(0, 0, sp.width, sp.height)]
        done = p * sum(b[2] - b[0] for b in boxes)
        for (x0, y0, x1, y1) in boxes:
            if done <= 0:
                break
            d.rectangle([x0, y0, x0 + min(x1 - x0, done), y1], fill=255)
            done -= x1 - x0
        if self.spec.get("box") or self.spec.get("border"):
            if not hasattr(self, "_box_only"):
                self._box_only = self.make_sprite_box()
            out = self._box_only.copy()
            glyphs = sp.copy()
            glyphs.putalpha(Image.fromarray(np.minimum(np.array(sp.getchannel("A")), np.array(mask))))
            out.alpha_composite(glyphs)
            return out
        out = sp.copy()
        out.putalpha(Image.fromarray(np.minimum(np.array(sp.getchannel("A")), np.array(mask))))
        return out

    def make_sprite_box(self):
        s, st = self.spec, self.style
        img = Image.new("RGBA", self.sprite.size, (0, 0, 0, 0))
        ImageDraw.Draw(img).rounded_rectangle(
            [0, 0, img.width - 1, img.height - 1], radius=s.get("radius", 14),
            fill=color(s["box"], st) if s.get("box") else None,
            outline=color(s["border"], st) if s.get("border") else None, width=3)
        return img

    def draw_vector(self, frame, p):
        s, st = self.spec, self.style
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        col = color(s.get("color", "accent"), st)
        lw = int(s.get("width", 5))
        q = ease(p) if self.anim in ("write", "draw") else 1.0
        alpha = ease(p) if self.anim == "fade" else 1.0
        if self.kind in ("line", "arrow"):
            pts = [px(*pt) for pt in s["points"]]
            segs = list(zip(pts, pts[1:]))
            lens = [math.dist(a, b) for a, b in segs]
            remain = q * sum(lens)
            drawn = [pts[0]]
            for (a, b), L in zip(segs, lens):
                if remain <= 0:
                    break
                t = min(1, remain / L) if L else 1
                drawn.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
                remain -= L
            d.line(drawn, fill=col, width=lw, joint="curve")
            if self.kind == "arrow" and q >= 0.98 and len(drawn) >= 2:
                (x0, y0), (x1, y1) = drawn[-2], drawn[-1]
                ang = math.atan2(y1 - y0, x1 - x0)
                hl = lw * 4
                d.polygon([(x1, y1), (x1 - hl * math.cos(ang - 0.45), y1 - hl * math.sin(ang - 0.45)),
                           (x1 - hl * math.cos(ang + 0.45), y1 - hl * math.sin(ang + 0.45))], fill=col)
        elif self.kind in ("rect", "circle", "highlight", "strike"):
            x0, y0 = px(*s["box"][:2]); x1, y1 = px(*s["box"][2:])
            if self.kind == "circle" and s.get("round"):  # a true circle (pixels), centred in the box
                cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, min(x1 - x0, y1 - y0) / 2
                x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
            if self.kind == "highlight":
                d.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=color(s.get("color", "hand"), st, s.get("alpha", 0.3)))
                alpha = ease(p)
            elif self.kind == "strike":
                if s.get("mode", "x") == "x":
                    d.line([(x0, y0), (x0 + (x1 - x0) * q, y0 + (y1 - y0) * q)], fill=col, width=lw)
                    if q > 0.5:
                        r = (q - 0.5) * 2
                        d.line([(x1, y0), (x1 - (x1 - x0) * r, y0 + (y1 - y0) * r)], fill=col, width=lw)
                else:
                    ym = (y0 + y1) // 2
                    d.line([(x0, ym), (x0 + (x1 - x0) * q, ym)], fill=col, width=lw)
            else:
                if s.get("fill"):
                    d.rounded_rectangle([x0, y0, x1, y1], radius=s.get("radius", 10),
                                        fill=color(s["fill"], st, s.get("fill_alpha", 1.0))) if self.kind == "rect" else \
                        d.ellipse([x0, y0, x1, y1], fill=color(s["fill"], st, s.get("fill_alpha", 1.0)))
                if self.kind == "circle":
                    d.arc([x0, y0, x1, y1], start=-90, end=-90 + 360 * q, fill=col, width=lw)
                else:
                    per = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
                    L = 2 * ((x1 - x0) + (y1 - y0)); remain = q * L; drawn = [per[0]]
                    for a, b in zip(per, per[1:]):
                        seg = math.dist(a, b)
                        if remain <= 0:
                            break
                        t = min(1, remain / seg)
                        drawn.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); remain -= seg
                    d.line(drawn, fill=col, width=lw)
        if alpha < 1:
            layer.putalpha(layer.getchannel("A").point(lambda v: int(v * alpha)))
        frame.alpha_composite(layer)

    # -- particles: dots flowing along a path, or moving inside a box; "then" changes them mid-way
    def particle_setup(self):
        s = self.spec
        rng = np.random.default_rng(s.get("seed", sum(map(ord, self.id or "p"))))
        n = int(s.get("n", 40))
        self.pu = rng.random(n)                # place along the path / in the box
        self.pv = rng.random(n)
        self.pf = 0.6 + 0.8 * rng.random(n)    # personal speed / wiggle frequency
        self.pph = rng.random((n, 2)) * 2 * math.pi
        if s.get("path"):
            pts = np.array([px(*p) for p in s["path"]], float)
            seg = np.diff(pts, axis=0)
            ln = np.hypot(seg[:, 0], seg[:, 1])
            self.path = (pts, seg, ln, np.concatenate([[0], np.cumsum(ln)]))

    def particle_state(self):
        """(distance travelled in canvas units, size, rgba) at self.elapsed, with "then" interpolated."""
        s, st, e = self.spec, self.style, self.elapsed
        v0, size0, c0 = s.get("speed", 0.15), s.get("size", 7), np.array(color(s.get("color", "main"), st,
                                                                                s.get("alpha", 0.9)), float)
        th = s.get("then")
        if not th:
            return v0 * e, size0, c0
        dl = th.get("delay", 0.5)
        t0 = th["_t0"] if "_t0" in th else (dl * self.beat_len if dl <= 1 else dl)  # _t0: set by a "change"
        d = max(0.05, th.get("dur", 1.0))
        v1, size1 = th.get("speed", v0), th.get("size", size0)
        c1 = np.array(color(th.get("color", s.get("color", "main")), st, th.get("alpha", s.get("alpha", 0.9))),
                      float)
        k = min(1.0, max(0.0, (e - t0) / d))
        if e <= t0:
            dist = v0 * e
        elif e <= t0 + d:
            dist = v0 * e + (v1 - v0) * (e - t0) ** 2 / (2 * d)
        else:
            dist = v0 * t0 + (v0 + v1) / 2 * d + v1 * (e - t0 - d)
        kk = ease(k)
        return dist, size0 + kk * (size1 - size0), c0 + kk * (c1 - c0)

    def draw_particles(self, frame, p):
        s = self.spec
        if not hasattr(self, "pu"):
            self.particle_setup()
        dist, size, rgba = self.particle_state()
        spread = s.get("spread", 0.015)
        if s.get("path"):
            pts, seg, ln, cum = self.path
            L = cum[-1]
            pos = (self.pu * L + dist * W * self.pf ** 0.3) % L
            i = np.clip(np.searchsorted(cum, pos, side="right") - 1, 0, len(seg) - 1)
            f = (pos - cum[i]) / np.maximum(ln[i], 1e-6)
            xy = pts[i] + seg[i] * f[:, None]
            nrm = np.stack([-seg[i][:, 1], seg[i][:, 0]], 1) / np.maximum(ln[i], 1e-6)[:, None]
            xy += nrm * ((self.pv - 0.5) * 2 * spread * W)[:, None]
            edge = np.minimum(pos, L - pos) / max(1.0, 0.04 * L)   # fade in/out at the path ends
            frac = pos / max(L, 1e-6)                                # 0 at the start of the path, 1 at the end
        else:
            x0, y0 = px(*s["box"][:2]); x1, y1 = px(*s["box"][2:])
            w, h = x1 - x0, y1 - y0
            mode = s.get("motion", "jitter")
            ph = dist * 25 * self.pf
            wig = np.stack([np.sin(ph + self.pph[:, 0]) + 0.5 * np.sin(2.3 * ph + self.pph[:, 1]),
                            np.cos(1.3 * ph + self.pph[:, 1]) + 0.5 * np.sin(1.9 * ph + self.pph[:, 0])], 1)
            amp = spread * W / 1.5
            if mode == "jitter":
                xy = np.stack([x0 + self.pu * w, y0 + self.pv * h], 1) + wig * amp
                edge = np.ones(len(self.pu))
                frac = np.zeros(len(self.pu))
            else:
                along = {"rise": (0, -1), "fall": (0, 1), "left": (-1, 0), "right": (1, 0)}[mode]
                span = h if along[0] == 0 else w
                q = (self.pv * span + dist * H * self.pf) % span   # distance travelled, wrapped
                frac = q / max(span, 1e-6)                           # 0 where the dots enter, 1 where they leave
                q = q if along[0] + along[1] > 0 else span - q
                if along[0] == 0:
                    xy = np.stack([x0 + self.pu * w + wig[:, 0] * amp, y0 + q], 1)
                else:
                    xy = np.stack([x0 + q, y0 + self.pu * h + wig[:, 1] * amp], 1)
                edge = np.minimum(q, span - q) / max(1.0, 0.12 * span)
        layer = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        a_in = ease(p) if self.anim in ("fade", "pop", "write") else 1.0
        # "end": the look the dots gradually take on by the far end of the path / box (e.g. vapor -> droplets)
        n = len(xy)
        sizes, cols = np.full(n, float(size)), np.tile(rgba, (n, 1))
        if s.get("end"):
            en, k = s["end"], np.clip(frac, 0, 1)[:, None]
            k = k * k * (3 - 2 * k)
            c_end = np.array(color(en.get("color", s.get("color", "main")), self.style,
                                   en.get("alpha", s.get("alpha", 0.9))), float)
            cols = cols + k * (c_end - cols)
            sizes = sizes + k[:, 0] * (en.get("size", size) - sizes)
        # thin contrasting rim so solid dots read on photos and busy art (faint or blurred dots stay soft)
        rim = s.get("outline", not s.get("blur"))
        for (x, y), ed, r, c in zip(xy, np.clip(edge, 0, 1), sizes, cols):
            a = int(c[3] * a_in * ed)
            if rim and (c[3] >= 150 or "outline" in s):
                rc = color(rim, self.style)[:3] if isinstance(rim, str) else \
                    ((40, 40, 40) if 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] > 150 else (255, 255, 255))
                rr = r + max(1.0, r / 4)
                d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=tuple(int(v) for v in rc) + (int(a * 0.6),))
            d.ellipse([x - r, y - r, x + r, y + r], fill=tuple(int(v) for v in c[:3]) + (a,))
        if s.get("blur"):  # soft dots (steam, mist)
            m = 3 * sizes.max() + 10
            bx0, by0, bx1, by1 = (int(v) for v in (xy[:, 0].min() - m, xy[:, 1].min() - m,
                                                   xy[:, 0].max() + m, xy[:, 1].max() + m))
            bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
            if bx1 > bx0 and by1 > by0:
                layer.paste(layer.crop((bx0, by0, bx1, by1)).filter(ImageFilter.GaussianBlur(s["blur"])),
                            (bx0, by0))
        frame.alpha_composite(layer)


_math_font_ready = {}


def setup_math_font(kind):
    """hand: typeset digits/letters in the handwriting face (operators from STIX sans);
    serif: STIX (Times-like, as in printed textbooks); sans/bold: DejaVu Sans."""
    import matplotlib
    from matplotlib import font_manager
    if kind in _math_font_ready:
        return
    _math_font_ready.clear()
    _math_font_ready[kind] = True
    if kind == "hand":
        try:
            path = find_font_file("hand")
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            matplotlib.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": name, "mathtext.it": name,
                                        "mathtext.bf": name, "mathtext.fallback": "stixsans"})
            return
        except Exception as e:
            print(f"[render] math font fallback ({e})", file=sys.stderr)
    matplotlib.rcParams.update({"mathtext.fontset": "stix" if kind == "serif" else "dejavusans"})


def render_math(tex, size, rgba, kind="sans"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from io import BytesIO
    setup_math_font(kind)
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex if tex.startswith("$") else f"${tex}$", fontsize=size * 0.75,
             color=tuple(c / 255 for c in rgba[:3]))
    buf = BytesIO()
    fig.savefig(buf, dpi=100, transparent=True, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


# ---------------------------------------------------------------- backgrounds
def make_background(bg, style, base_dir):
    if not bg or bg.get("type", "color") == "color":
        return Image.new("RGBA", (W, H), color((bg or {}).get("color", "bg"), style))
    im = Image.open(resolve(bg["src"], base_dir)).convert("RGBA")
    im = trim_border(im)
    if bg.get("crop"):
        x0, y0, x1, y1 = bg["crop"]
        im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    if bg.get("crop") and abs(im.width / im.height - W / H) > 0.02:  # author crop not 16:9: centre-crop, never stretch
        print(f"[render] background {bg['src']} is not 16:9 after crop; centre-cropping it", file=sys.stderr)
        if im.width / im.height > W / H:
            nw = int(im.height * W / H); x = (im.width - nw) // 2
            im = im.crop((x, 0, x + nw, im.height))
        else:
            nh = int(im.width * H / W); y = (im.height - nh) // 2
            im = im.crop((0, y, im.width, y + nh))
    im = im.resize((W, H), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    for c in bg.get("clear", []):
        # [x0,y0,x1,y1,"#color"]  paint a flat colour, or
        # {"box":[x0,y0,x1,y1], "patch":[sx0,sy0,sx1,sy1]}  tile a clean texture sample (lined paper, grid...)
        if isinstance(c, dict):
            x0, y0 = px(*c["box"][:2]); x1, y1 = px(*c["box"][2:4])
            if c.get("patch"):
                pt = c["patch"]
                if len(pt) == 2:  # [sx0, sx1]: take the same rows as the box -> horizontal tiling keeps ruled lines aligned
                    pt = [pt[0], c["box"][1], pt[1], c["box"][3]]
                a0, b0 = px(*pt[:2]); a1, b1 = px(*pt[2:4])
                tile = im.crop((a0, b0, max(a1, a0 + 1), max(b1, b0 + 1)))
                for ty in range(y0, y1, tile.height):
                    for tx in range(x0, x1, tile.width):
                        im.paste(tile.crop((0, 0, min(tile.width, x1 - tx), min(tile.height, y1 - ty))), (tx, ty))
                continue
            fill = color(c["color"], style) if c.get("color") else None
        else:
            x0, y0 = px(*c[:2]); x1, y1 = px(*c[2:4])
            fill = color(c[4], style) if len(c) > 4 else None
        if fill is None:  # no colour given: continue the surrounding background (flat or gradient)
            im = blend_fill(im, x0, y0, x1, y1)
            d = ImageDraw.Draw(im)
        else:
            d.rectangle([x0, y0, x1, y1], fill=fill)
    if bg.get("blur"):
        im = im.filter(ImageFilter.GaussianBlur(bg["blur"]))
    if bg.get("dim"):
        im = Image.alpha_composite(im, Image.new("RGBA", (W, H), (0, 0, 0, int(255 * bg["dim"]))))
    return im


def trim_border(im, max_frac=0.02):
    """Drop thin edge strips that are uniform AND clearly different from the picture next to them
    (letterboxing / transcoding artefacts). Content is never trimmed just for differing from the centre."""
    a = np.asarray(im.convert("L")).astype(np.int16)
    h, w = a.shape
    limit = int(max_frac * max(h, w))

    def edge(lines):  # lines: sequence of 1-D pixel rows/columns, outermost first
        n = 0
        while n < min(limit, len(lines) - 4):
            line, inner = lines[n], lines[n + 3]
            if line.std() < 10 and abs(float(line.mean()) - float(inner.mean())) > 35:
                n += 1
            else:
                break
        return n
    l, r = edge(a.T), edge(a.T[::-1])
    t, b = edge(a), edge(a[::-1])
    return im.crop((l, t, w - r, h - b)) if (l or r or t or b) else im


def blend_fill(im, x0, y0, x1, y1, k=9):
    """Fill the box with the background just outside its left and right edges, interpolated across each row.
    Follows vertical and horizontal gradients; edge samples are median-filtered so a stray stroke does not streak."""
    a = np.asarray(im).astype(np.float32)
    h, w = a.shape[:2]
    x0, x1 = max(0, min(x0, x1)), min(w - 1, max(x0, x1))
    y0, y1 = max(0, min(y0, y1)), min(h - 1, max(y0, y1))
    lx, rx = max(0, x0 - 3), min(w - 1, x1 + 3)
    left = np.median(a[y0:y1 + 1, max(0, lx - 2):lx + 1], axis=1)
    right = np.median(a[y0:y1 + 1, rx:min(w, rx + 3)], axis=1)
    if len(left) >= k:  # smooth along y
        pad = k // 2
        lp = np.pad(left, ((pad, pad), (0, 0)), mode="edge"); rp = np.pad(right, ((pad, pad), (0, 0)), mode="edge")
        left = np.stack([np.median(lp[i:i + k], axis=0) for i in range(len(left))])
        right = np.stack([np.median(rp[i:i + k], axis=0) for i in range(len(right))])
    t = np.linspace(0, 1, x1 - x0 + 1, dtype=np.float32)[None, :, None]
    a[y0:y1 + 1, x0:x1 + 1] = left[:, None, :] * (1 - t) + right[:, None, :] * t
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), im.mode)


def sample_color(im, x, y):
    x, y = min(max(x, 0), im.width - 1), min(max(y, 0), im.height - 1)
    return im.getpixel((x, y))


# ---------------------------------------------------------------- overlays
LABEL_BOX = (0.17, 0.035)  # compact corner badge (w, h) as a fraction of the canvas (documented in SPEC.md)
SUB_TOP = 0.80             # subtitles occupy y >= SUB_TOP when enabled
INTRO_S = 2.2              # opening card with the full label + attribution, then it shrinks to the badge


def draw_label(frame, style, attribution, t=99.0):
    """Opening card (first INTRO_S s): full AI label + complete attribution, centred.
    Afterwards: a one-line badge in a top corner (label_pos tl | tr; bl/br are mapped to the top)."""
    if t < INTRO_S + 0.4:
        a = 1.0 if t < INTRO_S else max(0.0, 1 - (t - INTRO_S) / 0.4)
        f1, f2 = tfont("bold", 30), tfont("sans", 18)
        lines = wrap(attribution, f2, W * 0.6) if attribution else []
        w = int(max([f1.getlength(AI_LABEL)] + [f2.getlength(l) for l in lines]) + 60)
        h = 70 + 28 * len(lines)
        layer = Image.new("RGBA", (w, h), (0, 0, 0, int(185 * a)))
        d = ImageDraw.Draw(layer)
        f1.draw(d, ((w - f1.getlength(AI_LABEL)) / 2, 16), AI_LABEL, fill=(255, 255, 255, int(255 * a)))
        for i, l in enumerate(lines):
            f2.draw(d, ((w - f2.getlength(l)) / 2, 62 + 28 * i), l, fill=(235, 235, 235, int(255 * a)))
        frame.alpha_composite(layer, ((W - w) // 2, int(H * 0.42) - h // 2))
        if t < INTRO_S:
            return
    pos = style.get("label_pos", "tl")
    f = tfont("sans", 14)
    w, h = int(f.getlength(AI_LABEL) + 14), 24
    x = 6 if pos[1] == "l" else W - w - 6
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 120))
    f.draw(ImageDraw.Draw(layer), (7, 3), AI_LABEL, fill=(255, 255, 255, 230))
    frame.alpha_composite(layer, (x, 6))


def draw_subtitle(frame, text, style):
    if not text:
        return
    f = tfont("sans", 30)
    lines = wrap(text, f, W * 0.86)
    y = H - 24 - 42 * len(lines)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for i, l in enumerate(lines):
        tw = f.getlength(l)
        f.draw(d, ((W - tw) / 2, y + 42 * i), l, fill=(255, 255, 255, 255), stroke_width=3,
               stroke_fill=(0, 0, 0, 255))
    frame.alpha_composite(layer)


def subtitle_chunks(text, dur, max_chars=22):
    """Split a beat's narration into subtitle chunks timed by character count."""
    parts = [p for p in re.split(r"(?<=[，。！？；：,!?;:])|(?<=\.)(?!\d)", text) if p.strip()]
    chunks, cur = [], ""
    for p in parts:
        if len(cur) + len(p) > max_chars and cur:
            chunks.append(cur); cur = p
        else:
            cur += p
    if cur:
        chunks.append(cur)
    total = sum(len(c) for c in chunks) or 1
    out, t = [], 0.0
    for c in chunks:
        d = dur * len(c) / total
        out.append((t, t + d, c.rstrip("，、,")))
        t += d
    return out


# ---------------------------------------------------------------- timeline
# the cloned voice speaks faster than the original speaker, and silences at both ends of each beat are trimmed:
# actual/estimated speech was 0.92 (median, 0.78-1.02) over the T12 runs
TTS_SPEEDUP = 1.09
RATE = {"cps": 3.9}  # chars/s used for previews; replaced by the measured speaker rate (analysis/ref/ref.json)


MARK = re.compile(r"\{[a-z]+[1-5]\}")  # reading marks in `say` (長{chang2}): spoken as pinyin, never shown


def estimate_seconds(text):
    n = len(re.findall(r"[一-鿿0-9A-Za-z]", MARK.sub("", text)))
    return max(1.2, n / RATE["cps"])


def build_timeline(spec, timing):
    """Return list of beats with absolute start/end and audio file."""
    beats, t, k = [], 0.0, 0
    lead = spec.get("lead_in", 0.4)
    t = lead
    for si, scene in enumerate(spec["scenes"]):
        for bi, beat in enumerate(scene["beats"]):
            tm = timing[k] if timing else None
            k += 1
            dur = tm["dur"] if tm else (estimate_seconds(beat.get("say", "")) if beat.get("say") else 1.0)
            if beat.get("hold"):
                dur = max(dur, beat["hold"])
            pause = beat.get("pause", 0.35)
            beats.append({"scene": si, "beat": bi, "start": t, "speech_end": t + dur, "end": t + dur + pause,
                          "spec": beat, "wav": tm["wav"] if tm else None})
            t += dur + pause
    return beats, t + spec.get("tail", 0.6)


# ---------------------------------------------------------------- main render
# control char -> the backslash escape it came from (form feed -> f, carriage return -> r, tab -> t, ...)
_CTRL = {chr(12): chr(92) + "f", chr(13): chr(92) + "r", chr(9): chr(92) + "t", chr(8): chr(92) + "b",
         chr(7): chr(92) + "a", chr(11): chr(92) + "v"}


def repair_escapes(obj, path="spec", fixed=None):
    """Strings in a storyboard never contain real control characters; if one appears it is a lost
    backslash (a TeX command such as frac, written with a single backslash in a Python or shell string, became a control character). Put it back."""
    fixed = [] if fixed is None else fixed

    def walk(o, where):
        if isinstance(o, dict):
            return {k: walk(v, f"{where}.{k}") for k, v in o.items()}
        if isinstance(o, list):
            return [walk(v, f"{where}[{i}]") for i, v in enumerate(o)]
        if isinstance(o, str) and any(c in o for c in _CTRL):
            new = "".join(_CTRL.get(c, c) for c in o)
            fixed.append(f"{where}: {o!r} -> {new!r}")
            return new
        return o
    return walk(obj, path), fixed


def render(spec_path, timing_path, out, placeholder=False, stills=None, crf=20):
    spec_path = pathlib.Path(spec_path)
    spec, fixed = repair_escapes(json.loads(spec_path.read_text(encoding="utf-8")))
    for f in fixed:
        print(f"[render] repaired lost backslash in {f}", file=sys.stderr)
    base = pathlib.Path(spec.get("base_dir", spec_path.parent))
    if not base.is_absolute():
        base = (spec_path.parent / base).resolve()
    style = spec.get("style", {})
    style.setdefault("colors", {})
    style["colors"] = {**DEFAULT_COLORS, **style["colors"]}
    fps = spec.get("fps", 25)
    timing = None
    if timing_path and not placeholder:
        timing = json.loads(pathlib.Path(timing_path).read_text(encoding="utf-8"))["beats"]
    beats, total = build_timeline(spec, timing)
    subtitles = style.get("subtitles", True)
    ref_file = base / "ref" / "ref.json"
    if ref_file.exists():
        r = json.loads(ref_file.read_text(encoding="utf-8")).get("speech_rate_cps")
        if r:
            RATE["cps"] = min(max(r * TTS_SPEEDUP, 3.3), 5.5)
    attribution = spec.get("attribution")
    if attribution is None:  # default: the case's own attribution line
        case_file = base / "case.json"
        attribution = ("原課程：" + json.loads(case_file.read_text(encoding="utf-8")).get("attribution", "")
                       if case_file.exists() else "")

    # element schedule: (start, anim_dur, element, scene, removed_at)
    sched, by_id = [], {}
    for b in beats:
        scene = spec["scenes"][b["scene"]]
        for rid in b["spec"].get("remove", []):
            if rid in by_id:
                by_id[rid]["end"] = b["start"]
        beat_len = b["speech_end"] - b["start"]

        def secs(v):  # "delay"-style time: 0-1 = share of this beat, > 1 = seconds
            return v * beat_len if v <= 1 else v

        for ch in b["spec"].get("change", []):  # move an element that is already on screen
            rec = by_id.get(ch.get("id"))
            if not rec:
                continue
            if ch.get("to"):
                rec["el"].moves.append((b["start"] - rec["start"] + secs(ch["to"].get("delay", 0)), ch["to"]))
                rec["busy"] = rec["start"] + max(rec["dur"], rec["el"].motion_end())
            if ch.get("then") and rec["el"].kind == "particles":
                rec["el"].spec["then"] = {**ch["then"],
                                          "_t0": b["start"] - rec["start"] + secs(ch["then"].get("delay", 0))}
        for es in b["spec"].get("add", []):
            el = Element(es, style, base)
            el.beat_len = beat_len
            st = b["start"] + secs(es.get("delay", 0.0))
            if es.get("to"):
                el.moves.append((secs(es["to"].get("delay", 0)), es["to"]))
            if el.anim == "write" and el.kind == "text":
                ad = es.get("dur", min(max(0.5, beat_len * 0.85), len(es["text"]) / 7 + 0.3))
            elif el.anim in ("write", "draw"):
                ad = es.get("dur", min(1.2, max(0.4, beat_len * 0.5)))
            elif el.anim == "none":
                ad = 0.0
            else:
                ad = es.get("dur", 0.45)
            rec = {"start": st, "dur": ad, "el": el, "scene": b["scene"], "end": 1e9,
                   "busy": st + max(ad, el.motion_end())}  # still changing until then (never cached)
            sched.append(rec)
            if el.id:
                by_id[el.id] = rec
    scene_start = {}
    for b in beats:
        scene_start.setdefault(b["scene"], b["start"] if b["scene"] else 0.0)
    scene_end = {s: (scene_start.get(s + 1, total)) for s in scene_start}
    backgrounds = {i: make_background(sc.get("background"), style, base) for i, sc in enumerate(spec["scenes"])}
    subs = []
    for b in beats:
        if b["spec"].get("say") and subtitles:
            sub = MARK.sub("", b["spec"].get("subtitle", b["spec"]["say"]))
            for a, c, txt in subtitle_chunks(sub, b["speech_end"] - b["start"]):
                subs.append((b["start"] + a, b["start"] + c, txt))

    n_frames = int(math.ceil(total * fps))
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg") or __import__("imageio_ffmpeg").get_ffmpeg_exe()

    # audio track (not needed for stills); kept in work/, output/ only holds deliverables
    audio_path = spec_path.parent / "answer_audio.wav"
    if not stills:
        build_audio(beats, total, audio_path, spec.get("bgm"))

    proc = None
    if not stills:
        proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-i", str(audio_path),
                                 "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p",
                                 "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(out)],
                                stdin=subprocess.PIPE)
    still_times = [b["end"] - 0.05 for b in beats]
    # preview: beats that start motion (particles, "to", "change") also get a strip of frames across the beat,
    # so the motion can be checked before produce (work/stills/motion_bNN.jpg)
    motion_frames = {}   # frame index -> (beat index, time)
    if stills:
        for bi, b in enumerate(beats):
            bs = b["spec"]
            if bs.get("change") or any(e.get("type") == "particles" or e.get("to") for e in bs.get("add", [])):
                t0, t1 = b["start"] + 0.15, max(b["start"] + 0.3, b["speech_end"])
                for j in range(MOTION_SHOTS):
                    tt = t0 + (t1 - t0) * j / (MOTION_SHOTS - 1)
                    motion_frames[int(round(tt * fps))] = (bi, tt)
    motion_shots = {}
    cache = {}  # scene -> (frozen image, set of frozen element ids)
    for fi in range(n_frames):
        t = fi / fps
        is_still = stills and any(abs(t - st) < 0.5 / fps for st in still_times)
        if stills and not is_still and fi not in motion_frames:
            continue
        sc = max((s for s, st in scene_start.items() if st <= t + 1e-6), default=0)
        live = sorted((r for r in sched if r["scene"] == sc and r["start"] <= t < r["end"]),
                      key=lambda r: (r["el"].z, r["start"]))
        for r in live:
            r["el"].elapsed = t - r["start"]
        animating = [r for r in live if t < r["busy"]]
        zcut = min((r["el"].z for r in animating), default=99)
        # finished elements below every animating one can be cached; the rest is drawn per frame in z order
        frozen = [r for r in live if r not in animating and r["el"].z <= zcut and
                  all(r["el"].z < a["el"].z or r["start"] <= a["start"] for a in animating)]
        key = (sc, tuple(id(r) for r in frozen))
        if cache.get("key") != key:
            img = backgrounds[sc].copy()
            for r in frozen:
                r["el"].draw(img, 1.0)
            cache = {"key": key, "img": img}
        frame = cache["img"].copy()
        for r in live:
            if r not in frozen:
                r["el"].draw(frame, min(1.0, (t - r["start"]) / r["dur"]) if r["dur"] else 1.0)
        if stills:  # show the beat's last subtitle chunk so overlaps are visible in previews
            sub = max((s for s in subs if s[0] <= t), key=lambda s: s[0], default=None)
        else:
            sub = next((s for s in subs if s[0] <= t < s[1]), None)
        if sub:
            draw_subtitle(frame, sub[2], style)
        draw_label(frame, {**style, "label_pos": spec["scenes"][sc].get("label_pos", style.get("label_pos", "tl"))},
                   attribution, t)
        if stills:
            pathlib.Path(stills).mkdir(parents=True, exist_ok=True)
            if is_still:
                frame.convert("RGB").save(pathlib.Path(stills) / f"t{t:06.2f}.jpg", quality=88)
            if fi in motion_frames:
                motion_shots.setdefault(motion_frames[fi][0], []).append((t, frame.convert("RGB")))
        else:
            proc.stdin.write(frame.convert("RGB").tobytes())
    if proc:
        proc.stdin.close()
        proc.wait()
        if proc.returncode:
            sys.exit("ffmpeg failed")
    if stills:
        sheets = [motion_sheet(shots, pathlib.Path(stills) / f"motion_b{bi:02d}.jpg")
                  for bi, shots in sorted(motion_shots.items())]
        return {"estimated_duration": round(total, 2), "beats": len(beats), "stills": str(stills),
                "motion_sheets": sheets,
                "note": "preview only: no video written; duration is an estimate from the speaker's speaking rate"}
    return {"duration": round(total, 2), "frames": n_frames, "beats": len(beats), "out": str(out)}


MOTION_SHOTS = 6


def motion_sheet(shots, path, cols=3):
    """Frames across one beat, in reading order, each stamped with its time."""
    w, h = W // 2, H // 2
    sheet = Image.new("RGB", (cols * w, -(-len(shots) // cols) * h), "white")
    for i, (t, fr) in enumerate(shots):
        im = fr.resize((w, h), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 92, 30], fill=(0, 0, 0))
        d.text((8, 2), f"{t:.1f}s", fill=(255, 220, 0), font=font("sans", 22))
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    sheet.save(path, quality=85)
    return path.name


def build_audio(beats, total, path, bgm=None, sr=24000):
    import soundfile as sf
    track = np.zeros(int(total * sr) + sr, dtype=np.float32)
    for b in beats:
        if not b["wav"]:
            continue
        x, s = sf.read(b["wav"], dtype="float32")
        if x.ndim > 1:
            x = x.mean(1)
        if s != sr:
            idx = np.linspace(0, len(x) - 1, int(len(x) * sr / s))
            x = np.interp(idx, np.arange(len(x)), x).astype(np.float32)
        i = int(b["start"] * sr)
        track[i:i + len(x)] += x[: len(track) - i]
    peak = np.abs(track).max()
    if peak > 0.98:
        track *= 0.98 / peak
    sf.write(str(path), track[: int(total * sr)], sr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--tts", help="timing.json from tts step")
    ap.add_argument("--out", default="output/answer.mp4")
    ap.add_argument("--placeholder", action="store_true", help="ignore audio; estimate timing (preview)")
    ap.add_argument("--stills", help="write one JPG per beat end into this dir instead of a video")
    a = ap.parse_args()
    print(json.dumps(render(a.spec, a.tts, a.out, a.placeholder, a.stills), ensure_ascii=False))

import base64, io, json, os, re, subprocess, time, uuid
from pathlib import Path
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image, ImageFilter
from facepaint import paint_face

ROOT = Path(__file__).parent
OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
BLENDER = os.environ.get("BLENDER_PATH", "blender")
MODEL = os.environ.get("AVATAR_LLM_MODEL", "claude-sonnet-5-5")
HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
app = Flask(__name__)

DEFAULT_PARAMS = {
    "skin": "#d9a384",
    "hair": "#4a3626",
    "eyes": "#3b2a20",
    "shirt": "#3355aa",
    "pants": "#2b3445",
    "shoes": "#e9e7e2",
    "hair_style": "short",
    "hair_texture": "straight",
    "glasses": "none",
    "beard": False,
    "beard_style": "none",
    "face_shape": "oval",
    "jaw_strength": 1.0,
    "nose_size": 1.0,
    "brow_thickness": 1.0,
    "eye_spacing": 1.0,
    "age_group": "adult",
    "clothing_style": "casual",
    "expression": "neutral",
    "height": 1.0,
    "build": 1.0,
    "head_scale": 1.0,
}


def hexc(rgb):
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(v))) for v in rgb)


def skin_median(im, box):
    px = []
    for r, g, b, a in im.crop(box).getdata():
        if a < 200:
            continue
        cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
        if 77 <= cb <= 127 and 133 <= cr <= 173 and r > 80 and r > b:
            px.append((r, g, b))
    if len(px) < 30:
        return None
    return tuple(sorted(p[i] for p in px)[len(px) // 2] for i in range(3))


def prepare(raw):
    """Crop head/portrait cleanly and estimate initial colors."""
    im = Image.open(io.BytesIO(raw)).convert("RGBA")
    x0, y0, x1, y1 = im.split()[3].point(lambda a: 255 if a > 20 else 0).getbbox() or (0, 0, *im.size)
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)

    def avg(box):
        c = im.crop((
            max(0, x0 + int(box[0] * bw)),
            max(0, y0 + int(box[1] * bh)),
            min(im.width, x0 + int(box[2] * bw)),
            min(im.height, y0 + int(box[3] * bh)),
        ))
        px = [p for p in c.getdata() if p[3] > 200]
        return tuple(sum(p[i] for p in px) / len(px) for i in range(3)) if px else None

    skin = skin_median(im, (
        x0 + int(0.28 * bw),
        y0 + int(0.20 * bh),
        x0 + int(0.68 * bw),
        y0 + int(0.65 * bh),
    )) or (217, 163, 132)
    hair = (74, 54, 38)
    shirt = avg((0.30, 0.82, 0.75, 1.0)) or (51, 85, 170)

    side = int(0.62 * max(bw, bh))
    cx = x0 + int(0.48 * bw)
    top = y0 + int(0.05 * bh)
    box = (cx - side // 2, top, cx + side // 2, top + side)
    crop = im.crop(box)

    face = Image.new("RGB", (side, side), tuple(int(v) for v in skin))
    face.paste(crop, mask=crop.split()[3])
    face = face.resize((1024, 1024), Image.LANCZOS)

    # Soft feathered alpha mask so photo-projected face blends smoothly into skin shader
    mask = Image.new("L", (1024, 1024), 0)
    from PIL import ImageDraw
    ImageDraw.Draw(mask).ellipse((110, 70, 914, 960), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(radius=56))

    params = dict(DEFAULT_PARAMS)
    params.update({
        "skin": hexc(skin),
        "hair": hexc(hair),
        "shirt": hexc(shirt),
    })
    return face, mask, params


def llm_params(path):
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {}
    b64 = base64.b64encode(Path(path).read_bytes()).decode()
    prompt = (
        "Analyze this portrait photo to estimate realistic appearance attributes and return ONLY "
        "a valid JSON object (no prose, no markdown fences) with these exact keys:\n"
        "- skin, hair, eyes, shirt, pants, shoes: 6-digit hex colors like \"#c99678\" matching the photo "
        "(estimate non-visible clothing reasonably).\n"
        "- hair_style: one of \"short\", \"long\", \"bald\".\n"
        "- hair_texture: one of \"straight\", \"wavy\", \"curly\", \"coily\".\n"
        "- glasses: one of \"none\", \"clear\", \"sun\".\n"
        "- beard: boolean (true if facial hair or stubble is present).\n"
        "- beard_style: one of \"none\", \"stubble\", \"full\", \"goatee\", \"moustache\".\n"
        "- face_shape: one of \"oval\", \"round\", \"square\", \"heart\".\n"
        "- jaw_strength: float in [0.8, 1.25] (1.0 is average).\n"
        "- nose_size: float in [0.8, 1.25] (1.0 is average).\n"
        "- brow_thickness: float in [0.8, 1.3] (1.0 is average).\n"
        "- eye_spacing: float in [0.85, 1.15] (1.0 is average).\n"
        "- age_group: one of \"young_adult\", \"adult\", \"middle_aged\", \"senior\".\n"
        "- clothing_style: one of \"casual\", \"formal\", \"sporty\".\n"
        "- expression: one of \"neutral\", \"subtle_smile\".\n"
        "- height: float in [0.9, 1.1].\n"
        "- build: float in [0.9, 1.15].\n"
        "- head_scale: float in [0.92, 1.08] (realistic adult head proportion is ~1.0)."
    )
    body = {
        "model": MODEL,
        "max_tokens": 500,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt},
            ],
        }],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        json.dumps(body).encode(),
        {
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            text = "".join(b.get("text", "") for b in json.load(r).get("content", []))
        return json.loads(text[text.index("{"): text.rindex("}") + 1])
    except Exception as e:
        print("LLM failed, using heuristic:", e)
        return {}


def _clamp_float(val, lo, hi, fallback):
    try:
        f = float(val)
        if f != f:  # NaN guard
            return fallback
        return min(hi, max(lo, f))
    except (TypeError, ValueError):
        return fallback


def apply_params(params, src):
    if not isinstance(src, dict):
        return
    for k in ("skin", "hair", "eyes", "shirt", "pants", "shoes"):
        if HEX.match(str(src.get(k, ""))):
            params[k] = src[k]

    choices = {
        "hair_style": ("short", "long", "bald"),
        "hair_texture": ("straight", "wavy", "curly", "coily"),
        "glasses": ("none", "clear", "sun"),
        "beard_style": ("none", "stubble", "full", "goatee", "moustache"),
        "face_shape": ("oval", "round", "square", "heart"),
        "age_group": ("young_adult", "adult", "middle_aged", "senior"),
        "clothing_style": ("casual", "formal", "sporty"),
        "expression": ("neutral", "subtle_smile"),
    }
    for k, allowed in choices.items():
        if src.get(k) in allowed:
            params[k] = src[k]

    if "beard" in src:
        params["beard"] = src["beard"] in (True, "true", "True", 1)
    if params["beard"] and params["beard_style"] == "none":
        params["beard_style"] = "full"
    if not params["beard"]:
        params["beard_style"] = "none"

    bounds = {
        "jaw_strength": (0.8, 1.25),
        "nose_size": (0.8, 1.25),
        "brow_thickness": (0.8, 1.3),
        "eye_spacing": (0.85, 1.15),
        "height": (0.85, 1.15),
        "build": (0.85, 1.2),
        "head_scale": (0.9, 1.12),
    }
    for k, (lo, hi) in bounds.items():
        if k in src:
            params[k] = _clamp_float(src[k], lo, hi, params[k])


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze():
    data = request.get_json(silent=True) or {}
    if not data.get("image"):
        return jsonify(error="No image provided"), 400
    raw = base64.b64decode(data["image"].split(",", 1)[-1])
    _, _, params = prepare(raw)
    note = "Initial appearance estimated from photo (basic)."
    if data.get("use_llm"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            note = "LLM off: ANTHROPIC_API_KEY is not set. Using basic estimate - adjust traits by hand."
        else:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            im.thumbnail((768, 768))
            tmp = OUT / "tmp_analyze.png"
            im.save(tmp)
            llm = llm_params(tmp)
            if llm:
                apply_params(params, llm)
                note = "Appearance traits extracted by the LLM."
            else:
                note = "LLM call failed (see server console). Using basic estimate."
    return jsonify(params=params, note=note)


@app.route("/api/health")
def health():
    return jsonify(ok=True, blender=BLENDER, llm=bool(os.environ.get("ANTHROPIC_API_KEY")))


@app.errorhandler(Exception)
def on_error(e):
    import traceback
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return jsonify(error=e.description), e.code
    traceback.print_exc()
    return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.route("/out/<path:name>")
def out(name):
    return send_from_directory(OUT, name)


@app.route("/api/avatar", methods=["POST"])
def avatar():
    data = request.get_json(silent=True) or {}
    if not data.get("image"):
        return jsonify(error="No image"), 400
    uid = uuid.uuid4().hex[:8]
    img, mask, params = prepare(base64.b64decode(data["image"].split(",", 1)[-1]))
    face = OUT / f"{uid}_face.png"
    face_mask = OUT / f"{uid}_face_mask.png"
    img.save(face)
    mask.save(face_mask)

    apply_params(params, data.get("params") or {})
    if data.get("use_photo"):
        params["face_image"] = str(face.resolve())
        params["face_mask"] = str(face_mask.resolve())
    else:
        painted = OUT / f"{uid}_painted.png"
        paint_face(params).save(painted)
        params["face_image"] = str(painted.resolve())
        params["face_mask"] = ""

    pj, glb = OUT / f"{uid}.json", OUT / f"{uid}.glb"
    pj.write_text(json.dumps(params))
    log = OUT / f"{uid}.log"
    cmd = [BLENDER, "-b", "--factory-startup", "-P", str(ROOT / "blender_avatar.py"), "--", str(pj), str(glb)]
    try:
        with open(log, "w", encoding="utf-8") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            t0 = time.time()
            while time.time() - t0 < 120:
                if p.poll() is not None:
                    break
                if glb.exists() and "EXPORTED" in log.read_text(encoding="utf-8", errors="ignore"):
                    time.sleep(0.5)
                    break
                time.sleep(0.5)
            if p.poll() is None:
                p.kill()
    except FileNotFoundError:
        return jsonify(error=f"Blender not found at '{BLENDER}'. Set BLENDER_PATH."), 500
    if not glb.exists():
        return jsonify(error="Blender failed", log=log.read_text(encoding="utf-8", errors="ignore")[-1500:]), 500
    return jsonify(glb=f"/out/{uid}.glb", params=params)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5057"))
    print(f"\n>>> Open http://127.0.0.1:{port}\n")
    app.run(host="127.0.0.1", port=port, debug=False)

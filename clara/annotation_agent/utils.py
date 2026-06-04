import base64
import io
from PIL import Image


def decode_png_b64(b64_or_data_url: str) -> bytes:
    s = b64_or_data_url.strip()
    if s.startswith("data:"):
        comma = s.find(",")
        if comma != -1:
            s = s[comma + 1 :]
    s = s.replace("\n", "").replace("\r", "").replace(" ", "")
    missing = (-len(s)) % 4
    if missing:
        s += "=" * missing
    return base64.b64decode(s, validate=False)


def encode_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def pil_enlarge_region(
    img: Image.Image,
    tlx: int,
    tly: int,
    brx: int,
    bry: int,
    zoom: int,
) -> Image.Image:
    w, h = img.size
    x0 = max(0, min(w, int(w * (tlx / 100.0))))
    y0 = max(0, min(h, int(h * (tly / 100.0))))
    x1 = max(0, min(w, int(w * (brx / 100.0))))
    y1 = max(0, min(h, int(h * (bry / 100.0))))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("Invalid bbox after normalization.")
    crop = img.crop((x0, y0, x1, y1))
    if zoom < 1:
        zoom = 1
    return crop.resize((crop.width * zoom, crop.height * zoom), Image.BICUBIC)


def apply_rotation(img: Image.Image, rotate: int | None) -> Image.Image:
    if rotate is None:
        return img
    if rotate not in (-90, 90, 180):
        raise ValueError("rotate must be one of -90, 90, 180 or None.")
    pil_angle = -rotate
    return img.rotate(pil_angle, expand=True)

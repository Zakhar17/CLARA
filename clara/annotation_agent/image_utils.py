import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from clara.vpair import paths as vpair_paths

DRONE_IMAGES_DIR = vpair_paths.queries_dir()
SATELLITE_IMAGES_DIR = vpair_paths.reference_dir()
DRONE_BUILDING_META_PATH = vpair_paths.drone_building_metadata_path()
SATELLITE_BUILDING_META_PATH = vpair_paths.satellite_building_metadata_path()


def index_to_filename(image_id: int) -> str:
    return f"{image_id:05d}.png"


def pil_to_base64_data_url(im: Image.Image) -> str:
    buffer = io.BytesIO()
    im.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def draw_boxes_on_image(
    image_path: Path, instances_info: list[dict], color: str | None = None
) -> Image.Image:
    """Draw bounding boxes and labels on an image."""
    im = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default()
    try:
        font.size = 24
    except Exception:
        pass

    label_queue = []
    for info in instances_info:
        x0, y0, x1, y1 = info["box"]
        label_val = info.get("label_val", 0)
        instance_color = info.get("color")
        box_color = instance_color or color or ("#fc0303" if label_val == -1 else "blue")
        draw.rectangle([(x0, y0), (x1, y1)], outline=box_color, width=4)

        text_val = info.get("text")
        if text_val is None and "instance_id" in info:
            text_val = f"ID {info['instance_id']}"
        if text_val:
            label_queue.append((x0, y0, text_val))

    for x0, y0, text_val in label_queue:
        try:
            bbox = draw.textbbox((x0, y0), text_val, font=font)
            pad = 3
            bg_box = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
            draw.rectangle(bg_box, fill="white")
            draw.text((bbox[0], bbox[1]), text_val, fill="black", font=font)
        except Exception:
            draw.text((x0 + 5, y0 + 5), text_val, fill="black", font=font)
    return im


@lru_cache(maxsize=1)
def load_building_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    drone_meta = pd.read_csv(DRONE_BUILDING_META_PATH)
    satellite_meta = pd.read_csv(SATELLITE_BUILDING_META_PATH)
    for df in (drone_meta, satellite_meta):
        df["image_id"] = df["image"].str.replace(".png", "", regex=False)
    return drone_meta, satellite_meta


def _image_id_to_key(image_id: int | str) -> str:
    image_id_str = str(image_id)
    if image_id_str.endswith(".png"):
        image_id_str = image_id_str.replace(".png", "")
    return image_id_str.zfill(5)


def _build_instances(rows: Iterable[object]) -> list[dict]:
    instances = []
    for i, row in enumerate(rows):
        building_id = getattr(row, "building_id", None)
        label_text = f"ID {int(building_id)}" if building_id is not None and pd.notna(building_id) else f"ID {i}"
        instances.append(
            {
                "box": [row.box_0, row.box_1, row.box_2, row.box_3],
                "instance_id": i,
                "label_val": 0,
                "text": label_text,
            }
        )
    return instances


def load_annotated_images(image_id: int | str) -> tuple[Image.Image, Image.Image]:
    drone_meta, satellite_meta = load_building_metadata()
    image_key = _image_id_to_key(image_id)
    filename = f"{image_key}.png"

    drone_path = DRONE_IMAGES_DIR / filename
    satellite_path = SATELLITE_IMAGES_DIR / filename

    drone_rows = drone_meta[drone_meta["image_id"] == image_key].itertuples()
    drone_instances = _build_instances(drone_rows)
    if drone_instances:
        drone_img = draw_boxes_on_image(drone_path, drone_instances, color="red")
    else:
        drone_img = Image.open(drone_path).convert("RGB")

    satellite_rows = satellite_meta[satellite_meta["image_id"] == image_key].itertuples()
    satellite_instances = _build_instances(satellite_rows)
    if satellite_instances:
        satellite_img = draw_boxes_on_image(satellite_path, satellite_instances, color="red")
    else:
        satellite_img = Image.open(satellite_path).convert("RGB")

    return drone_img, satellite_img


def load_annotated_images_b64(image_id: int | str) -> tuple[str, str]:
    drone_img, satellite_img = load_annotated_images(image_id)
    return pil_to_base64_data_url(drone_img), pil_to_base64_data_url(satellite_img)


def get_image_paths(image_id: int | str) -> tuple[Path, Path]:
    image_key = _image_id_to_key(image_id)
    filename = f"{image_key}.png"
    return DRONE_IMAGES_DIR / filename, SATELLITE_IMAGES_DIR / filename

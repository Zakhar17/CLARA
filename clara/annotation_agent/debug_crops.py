import argparse
from pathlib import Path

from clara.annotation_agent.image_utils import (
    index_to_filename,
    load_annotated_images,
)
from clara.annotation_agent.utils import pil_enlarge_region, apply_rotation


def main() -> None:
    parser = argparse.ArgumentParser(description="Debug crop/rotate outputs for annotation images.")
    parser.add_argument("image_id", help="Image id, e.g. 1 or 00001")
    parser.add_argument(
        "--image-source",
        choices=["drone", "satellite"],
        required=True,
        help="Which image to crop",
    )
    parser.add_argument("--top-left-x", type=int, required=True, help="Top-left X (0..100)")
    parser.add_argument("--top-left-y", type=int, required=True, help="Top-left Y (0..100)")
    parser.add_argument("--bottom-right-x", type=int, required=True, help="Bottom-right X (0..100)")
    parser.add_argument("--bottom-right-y", type=int, required=True, help="Bottom-right Y (0..100)")
    parser.add_argument("--zoom-factor", type=int, default=3, help="Zoom factor")
    parser.add_argument("--rotate", type=int, default=None, help="Rotation: -90, 90, or 180")
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "debug_outputs"),
        help="Output directory",
    )
    parser.add_argument(
        "--save-annotated",
        action="store_true",
        help="Also save the annotated full images",
    )
    args = parser.parse_args()

    drone_img, satellite_img = load_annotated_images(args.image_id)
    base_img = drone_img if args.image_source == "drone" else satellite_img

    cropped = pil_enlarge_region(
        base_img,
        args.top_left_x,
        args.top_left_y,
        args.bottom_right_x,
        args.bottom_right_y,
        args.zoom_factor,
    )
    cropped = apply_rotation(cropped, args.rotate)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    image_key = str(args.image_id).zfill(5)

    crop_filename = f"crop_{args.image_source}_{image_key}_z{args.zoom_factor}_r{args.rotate or 0}.png"
    crop_path = out_dir / crop_filename
    cropped.save(crop_path)
    print(f"Saved crop: {crop_path}")

    if args.save_annotated:
        drone_out = out_dir / f"annotated_drone_{index_to_filename(int(image_key))}"
        satellite_out = out_dir / f"annotated_satellite_{index_to_filename(int(image_key))}"
        drone_img.save(drone_out)
        satellite_img.save(satellite_out)
        print(f"Saved annotated images: {drone_out}, {satellite_out}")


if __name__ == "__main__":
    main()

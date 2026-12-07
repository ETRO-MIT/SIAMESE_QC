"""Run QC on both knees of one externally downloaded radiograph.

Download case 34_0 from https://data.mendeley.com/datasets/bpvj6xczm2/3 and supply its actual path with --image.
Do not resize, crop, mirror or rotate it: the annotations below refer to the original 2860 x 6951 pixel image.
No radiograph is distributed with this repository.
See README.md for model asset installation. Run: python demo.py --help
"""

import argparse
import csv
from datetime import datetime, timezone
from itertools import count
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATASET_URL = "https://data.mendeley.com/datasets/bpvj6xczm2/3"

# These are ground truth image PIXEL (x, y) coordinates, not millimeters. Labels 1/2 are femoral
# condyle endpoints, 3/4 tibial plateau endpoints, and 5 the trochlear notch.
GROUND_TRUTH = {
    "right": {
        1: (640.406, 3751.700),
        2: (1020.406, 3745.033),
        3: (652.406, 3806.367),
        4: (1021.739, 3785.033),
        5: (844.406, 3694.367),
    },
    "left": {
        1: (2035.766, 3771.887),
        2: (2349.266, 3777.387),
        3: (2031.266, 3805.887),
        4: (2375.266, 3823.887),
        5: (2195.266, 3725.887),
    },
}

# Fixed knee regions in the original image; upper bounds are exclusive.
KNEE_BOXES = [(375, 3224, 1290, 4190), (1758, 3202, 2618, 4196)]


def overlay_path(output):
    return output.with_name(f"{output.stem}_overlay.png")


def open_results_csv(output, method, plot):
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        return output, output.open("w", newline="")

    directory = ROOT / "outputs"
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    stem = f"demo_{method}_{timestamp}"
    for run in count(1):
        suffix = "" if run == 1 else f"_{run}"
        output = directory / f"{stem}{suffix}.csv"
        if plot and overlay_path(output).exists():
            continue
        try:
            return output, output.open("x", newline="")
        except FileExistsError:
            continue


def save_overlay(image, records, stream):
    import SimpleITK as sitk
    from PIL import Image, ImageDraw

    source = sitk.GetArrayViewFromImage(image)
    panel_width, panel_height = 360, 390
    gap, header, footer = 16, 54, 46
    canvas = Image.new("RGB", (2 * panel_width + 3 * gap, header + panel_height + footer), "#101820")
    draw = ImageDraw.Draw(canvas)

    for index, (row, box) in enumerate(zip(records, KNEE_BOXES)):
        x1, y1, x2, y2 = box
        pixels = source[y1:y2, x1:x2].clip(0, 255).astype("uint8")
        crop = Image.fromarray(pixels)
        crop.thumbnail((panel_width, panel_height))
        panel_x = gap + index * (panel_width + gap)
        crop_x = panel_x + (panel_width - crop.width) // 2
        crop_y = header + (panel_height - crop.height) // 2
        canvas.paste(crop, (crop_x, crop_y))

        x = crop_x + (row["x"] - x1 + 0.5) * crop.width / (x2 - x1) - 0.5
        y = crop_y + (row["y"] - y1 + 0.5) * crop.height / (y2 - y1) - 0.5
        draw.line((x - 8, y, x + 8, y), fill="#60f5e1", width=2)
        draw.line((x, y - 8, x, y + 8), fill="#60f5e1", width=2)

        method = row["method"]
        score = (f"Probability = {row['score']:.4f}" if method == "classification"
                 else f"Estimated distance = {row['score']:.4f} mm")
        draw.text((panel_x, 12), f"{row['side'].title()} knee  |  {row['id']}  |  {method}", fill="white")
        draw.text((panel_x, 31), f"{score}  |  inaccurate={row['inaccurate']}", fill="white")
        if "distance_std_mm" in row:
            distance = row["distance_mm"]
            spread = row["distance_std_mm"]
            draw.text((panel_x, header + panel_height + 6),
                      f"Calibrated distance = {distance:.3f} mm  |  SD = {spread:.3f} mm", fill="white")
        elif "neighbor_distance_std_mm" in row:
            spread = row["neighbor_distance_std_mm"]
            draw.text((panel_x, header + panel_height + 6),
                      f"Neighbor distance SD = {spread:.3f} mm", fill="white")

    draw.text((gap, canvas.height - 18), "+  Supplied trochlear notch", fill="#60f5e1")
    canvas.save(stream, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / "examples/34_0.png")
    parser.add_argument("--method", choices=("loe", "regression", "classification"), default="loe")
    parser.add_argument("--weights", type=Path, help="Override the method's default checkpoint")
    parser.add_argument("--reference", type=Path, default=ROOT / "weights/Siamese/Library/loe_euclidean.parquet")
    parser.add_argument("--calibration", type=Path, help="Optional classification calibration JSON")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path,
                        help="Exact CSV path (default: outputs/demo_<method>_<UTC timestamp>.csv)")
    parser.add_argument("--plot", action="store_true", help="Save a knee overlay PNG beside the CSV")
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Download the original case 34_0 from {DATASET_URL} and place it at "
                     f"{args.image}, or pass --image /path/to/the/original/image")
    if args.calibration and args.method != "classification":
        parser.error("--calibration applies only to classification")
    checkpoints = {
        "loe": ROOT / "weights/Siamese/Weights/siamese_euclidean_2p5mm.pth",
        "regression": ROOT / "weights/Regression/Weights/regression.pth",
        "classification": ROOT / "weights/Classification/Weights/classification.pth",
    }
    weights = args.weights or checkpoints[args.method]
    required = [weights]
    if args.method == "loe":
        required.append(args.reference)
    if args.calibration:
        required.append(args.calibration)
    for path in required:
        if not path.is_file():
            parser.error(f"Missing model asset: {path}. See README.md for asset installation.")

    from siamese_qc import Predictor, estimate_spacing_from_condyles, predict_radiograph
    from siamese_qc.pipeline import read_radiograph

    sides = ["right", "left"]
    # The public image lacks calibrated spacing. Estimate it using both knees;
    # never interpret placeholder spacing (1,1) as millimeters per pixel.
    spacing = estimate_spacing_from_condyles(
        [[GROUND_TRUTH[side][1], GROUND_TRUTH[side][2]] for side in sides]
    )
    image = read_radiograph(args.image, spacing_mm=spacing)
    if image.GetSize() != (2860, 6951):
        parser.error(f"Expected the original 2860 x 6951 image; got {image.GetSize()}. "
                     "Use unmodified case 34_0; these coordinates do not apply to other images.")
    predictor = Predictor(
        args.method, weights, device=args.device,
        reference=args.reference if args.method == "loe" else None,
        calibration=args.calibration,
    )
    points = [GROUND_TRUTH[side][5] for side in sides]
    result = predict_radiograph(
        predictor, image, points=points, knee_boxes=KNEE_BOXES, sides=sides,
        intensity_divisor=255, spacing_mm=spacing,
    )
    predictions = result["predictions"]
    records = []
    for i, side in enumerate(sides):
        row = dict(id=f"34_0_{'k5' if side == 'right' else 'k6'}", side=side,
                   x=points[i][0], y=points[i][1], method=args.method,
                   spacing_source="condyle_estimate", spacing_x_mm=spacing[0],
                   spacing_y_mm=spacing[1])
        for key, values in predictions.items():
            if values.ndim == 1:
                row[key] = values[i].item()
        records.append(row)
        print(f"{row['id']} ({side}): score={row['score']:.4f}, "
              f"inaccurate={row['inaccurate']}")
    output, stream = open_results_csv(args.output, args.method, args.plot)
    with stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Estimated spacing: {spacing[0]:.6f} mm/pixel; results: {output}")
    if args.plot:
        plot_path = overlay_path(output)
        with plot_path.open("wb" if args.output is not None else "xb") as stream:
            save_overlay(image, records, stream)
        print(f"Knee overlay: {plot_path}")
    print("Ground-truth candidates demonstrate inference; QC estimates need not be zero.")


if __name__ == "__main__":
    main()

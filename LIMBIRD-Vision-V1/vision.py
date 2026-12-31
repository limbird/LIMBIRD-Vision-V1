"""LIMBIRD Vision V1 | Single-image object detection and threshold comparisons."""
from collections import Counter
from io import BytesIO
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import os

import time
import zipfile
from PIL import Image, ImageOps, UnidentifiedImageError

MODEL = "facebook/detr-resnet-50"
REVISION = "1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b"
WEIGHTS_SHA = "830f5e2eeaada8c8c8281779dcc8ab12833972eb8514ed0a35be6c1d4420ad81"
MAX_BYTES = 15 * 1024**2
MAX_PIXELS = 24_000_000
DEFAULT = 0.90
LEVELS = (0.30, 0.50, 0.70, 0.90)

def read_image(data):
    """Apply the camera's orientation before computing pixel coordinates."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Use one non-empty JPG or PNG of at most 15 MiB.")
    try:
        with Image.open(BytesIO(data)) as src:
            if src.format not in ("JPEG", "PNG") or getattr(src, "is_animated", False):
                raise ValueError("Use a still JPG or PNG image.")
            if src.width * src.height > MAX_PIXELS or min(src.size) < 16:
                raise ValueError("Use a photo up to 24 megapixels, at least 16 px on each side.")
            img = ImageOps.exif_transpose(src).convert("RGB")
            img.info.clear()
            return img
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as err:
        raise ValueError("Image unreadable. Save it as a new JPG or PNG.") from err

def fetch_model():
    """Download only the pinned config, processor and Safetensors weights."""
    import requests
    folder = Path.home() / ".cache" / "limbird-vision" / REVISION
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        path = folder / name
        if path.is_file() and (name != "model.safetensors" or
                               hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA):
            continue
        print("Downloading", name, flush=True)
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        tmp = path.with_suffix(".part")
        with requests.get(url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            digest = hashlib.sha256()
            with tmp.open("wb") as dest:
                for block in response.iter_content(1024**2):
                    dest.write(block)
                    digest.update(block)
            if name == "model.safetensors" and digest.hexdigest() != WEIGHTS_SHA:
                tmp.unlink(missing_ok=True)
                raise ValueError("Incomplete weights. Retry the model cell.")
            if name.endswith(".json"):
                json.loads(tmp.read_text(encoding="utf-8"))
            tmp.replace(path)
    return folder

def load_detector(folder=None):
    import torch
    from transformers import DetrImageProcessor, DetrForObjectDetection
    folder = Path(folder) if folder else fetch_model()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    processor = DetrImageProcessor.from_pretrained(folder, use_fast=False, local_files_only=True)
    model = DetrForObjectDetection.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, use_pretrained_backbone=False
    ).cpu().eval()
    return processor, model

def select(rows, threshold):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    return [r for r in rows if r["score"] >= threshold]

def counts(rows):
    return dict(sorted(Counter(row["label"] for row in rows).items()))

def detect(detector, image):
    """Run one forward pass. Keep candidates for later threshold comparisons."""
    import torch
    processor, model = detector
    width, height = image.size
    start = time.perf_counter()
    with torch.inference_mode():
        inputs = processor(images=image, return_tensors="pt")
        output = model(**inputs)
        result = processor.post_process_object_detection(
            output, threshold=0.0, target_sizes=[(height, width)]
        )[0]
    elapsed = time.perf_counter() - start
    rows = []
    for score, label, box in zip(result["scores"].tolist(), result["labels"].tolist(),
                                 result["boxes"].tolist()):
        if not all(math.isfinite(x) for x in [score, *box]):
            continue
        x1, y1, x2, y2 = [max(0, min(round(v), bound))
                          for v, bound in zip(box, (width, height, width, height))]
        if x2 > x1 and y2 > y1:
            rows.append(dict(label=model.config.id2label[label], score=score,
                             x1=x1, y1=y1, x2=x2, y2=y2))
    return sorted(rows, key=lambda r: -r["score"]), elapsed

def plot_boxes(image, rows, destination):
    """Render a figure rather than altering the input photograph."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    w, h = image.size
    scale = min(1, 1600 / max(w, h))
    fig = Figure(figsize=(w * scale / 100, h * scale / 100), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(image, extent=(0, w, h, 0), interpolation="bilinear")
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    colors = {"laptop": "#007F72", "cup": "#A33827", "mouse": "#2053A0"}
    for row in reversed(rows):
        x, y, x2, y2 = [row[k] for k in ("x1", "y1", "x2", "y2")]
        color = colors.get(row["label"], "#523683")
        ax.add_patch(Rectangle((x, y), x2-x, y2-y, facecolor="none",
                               edgecolor=color, linewidth=2.4))
        label = f'{row["label"]}  {row["score"]:.2%}'
        size = max(6, min(15, w * scale / 80, h * scale / 35))
        anchor_x = min(x + 4 / scale, max(0, w - len(label)*size/scale))
        above = y > (size * 2.5 / scale)
        ax.text(anchor_x, y + (-5 if above else 5) / scale, label,
                va="bottom" if above else "top", color="white", fontsize=size,
                weight="bold", bbox=dict(facecolor=color, edgecolor="none", pad=3))
    fig.savefig(destination, format="png", dpi=100)
    fig.clear()

def export(image, rows, elapsed, threshold, outdir, source="user image"):
    """One run = one new output directory, with no original photo in the archive."""
    import transformers
    import torch
    chosen = select(rows, threshold)
    outdir = Path(outdir)
    outdir.mkdir(exist_ok=False, parents=True)
    plot_boxes(image, chosen, outdir / "detections.png")
    summary = {f"{t:.0%}": {"total": len(select(rows, t)), "counts": counts(select(rows, t))}
               for t in LEVELS}
    info = dict(source=source, model=MODEL, revision=REVISION, device="cpu",
                torch=torch.__version__, transformers=transformers.__version__,
                width=image.width, height=image.height, threshold=threshold,
                seconds=round(elapsed, 4), total=len(chosen), counts=counts(chosen),
                detections=chosen, comparison=summary)
    (outdir / "results.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    with (outdir / "detections.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label","score","x1","y1","x2","y2"])
        writer.writeheader()
        writer.writerows(chosen)
    with (outdir / "thresholds.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["threshold", "total", "counts_by_label"])
        for threshold_text, values in summary.items():
            writer.writerow([threshold_text, values["total"], json.dumps(values["counts"])])
    notes = [
        "# LIMBIRD Vision V1 | Inference report", "", f"Input: {source}",
        f"Model: {MODEL} ({REVISION})", f"Image: {image.width} x {image.height} pixels",
        f"Score cutoff: {threshold:.1%} (inclusive)", f"Detections: {len(chosen)}",
        f"Counts: {counts(chosen)}", f"Preprocess + inference + postprocess: {elapsed:.3f} s on CPU",
        "", "| Cutoff | Detections | Counts |", "| --- | ---: | --- |"
    ]
    for cutoff, result in summary.items():
        labels = ", ".join(f"{key}: {value}" for key, value in result["counts"].items())
        notes.append(f'| {cutoff} | {result["total"]} | {labels or "None"} |')
    notes += ["", "These are predictions, not measured accuracy. A zero count does not prove absence.",
              "Boxes use upright input pixels: left, top, right, bottom. Scores range from 0 to 1.",
              "Review the annotated photo for private content before sharing."]
    (outdir / "report.md").write_text("\n".join(notes)+"\n", encoding="utf-8")
    archive = outdir.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(outdir.iterdir()):
            z.write(p, arcname=p.name)
    return info, archive

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--threshold", default=DEFAULT, type=float)
    parser.add_argument("--model-dir", type=Path, help="Optional local DETR files")
    parser.add_argument("--out", type=Path, default=Path("runs") / time.strftime("%Y%m%d-%H%M%S"))
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0,1]")
    path = args.image or Path(__file__).parent / "assets" / "desk.jpg"
    image = read_image(path.read_bytes())
    rows, elapsed = detect(load_detector(args.model_dir), image)
    result, archive = export(image, rows, elapsed, args.threshold, args.out,
                             "user image" if args.image else "AI-generated desk sample")
    print("Detections:", result["total"], result["counts"])
    print("Report ZIP:", archive)

if __name__ == "__main__":
    main()

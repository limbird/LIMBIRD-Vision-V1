"""Optional Gradio demo. Run locally, not as a Colab background service."""
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import gradio as gr
from PIL import Image
import vision

SAMPLE = Path(__file__).parent / "assets" / "desk.jpg"

@lru_cache(maxsize=1)
def get_detector():
    return vision.load_detector()

def analyze(upload, cutoff):
    path = Path(upload) if upload else SAMPLE
    if path.stat().st_size > vision.MAX_BYTES:
        raise gr.Error("Use a JPG or PNG up to 15 MiB.")
    try:
        image = vision.read_image(path.read_bytes())
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    candidates, elapsed = vision.detect(get_detector(), image)
    matches = vision.select(candidates, cutoff / 100)
    with TemporaryDirectory() as folder:
        file = Path(folder) / "boxes.png"
        vision.plot_boxes(image, matches, file)
        with Image.open(file) as annotated:
            preview = annotated.copy()
    summary = ", ".join(f"{k}: {v}" for k, v in vision.counts(matches).items())
    title = f"**{len(matches)} detections** · {cutoff:.0f}% cutoff · {elapsed:.2f} s on CPU"
    return preview, title + "\n\n" + (summary or "No detections. Try lowering the cutoff."), [
        [r["label"], round(r["score"]*100,2), r["x1"], r["y1"], r["x2"], r["y2"]] for r in matches
    ]

def make_app():
    with gr.Blocks(title="LIMBIRD Vision V1", analytics_enabled=False) as app:
        gr.Markdown("# LIMBIRD Vision V1\nDetect and count objects in a still image.")
        with gr.Row():
            with gr.Column():
                upload = gr.File(label="Photo · JPG or PNG", type="filepath",
                                 file_types=[".jpg",".jpeg",".png"])
                gr.Markdown("Leave the upload empty to use the included AI-generated desk. "
                            "Do not upload sensitive photos to a public Space.")
                cutoff = gr.Slider(10,100,value=90,step=5,label="Minimum confidence (%)")
                go = gr.Button("Detect objects",variant="primary")
                stats = gr.Markdown()
            with gr.Column():
                preview = gr.Image(label="Detections",type="pil",format="png",interactive=False)
        table = gr.Dataframe(headers=["Object","Score (%)","Left","Top","Right","Bottom"],
                             datatype=["str","number","number","number","number","number"],
                             interactive=False,label="Bounding boxes · source pixels")
        go.click(analyze, [upload,cutoff], [preview,stats,table], concurrency_limit=1)
    return app

if __name__ == "__main__":
    make_app().launch(share=False, max_file_size="15mb")

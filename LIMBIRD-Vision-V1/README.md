# LIMBIRD Vision V1

**How does a confidence threshold change what an object detector counts?**

LIMBIRD Vision V1 detects objects, draws bounding boxes and counts items by category. It uses the pretrained DETR model on a CPU. The project focuses on inference and evaluation, not training a new model.

**Try it:** [Colab notebook](LIMBIRD_Vision_V1.ipynb) · [বাংলায় শুরু করুন](START_HERE_BN.md) · [Technical report](LIMBIRD_Vision_V1_Report.pdf) · [Sample output](assets/demo/results.json)

![A laptop, a mouse and two cups detected at a 90% cutoff](assets/demo/detections.png)

*At 90%, all four target objects are retained. At 70%, the detector also labels the desk as a dining table. This is a single AI-generated test scene, not an accuracy benchmark.*

## Start in Google Colab

1. Open [the notebook](LIMBIRD_Vision_V1.ipynb) and use **Download raw file** to save it locally. At [Google Colab](https://colab.research.google.com/), choose **File → Upload notebook**.
2. Select **Runtime → Run all**. Leave the optional checkboxes off for the first run. The runtime downloads the model files once into a temporary cache. No paid GPU, account token, or Drive mount is required.
3. **Cell 3** displays the annotated scene and counts. Move the slider from 90 to 70 and rerun that cell to reuse cached predictions.
4. **Cell 4**: enable the checkbox and run the cell to choose one JPG or PNG. **Cell 5**: enable the checkbox and run to save the last result as a ZIP. This output contains the annotated photo, not a separate original. Review it before sharing.

## Observed result

The sample contains one laptop, one mouse and two mugs. The following rows come from **one CPU forward pass** on an AI-generated image. Counts include all predicted classes meeting the cutoff.

| Minimum score | Total | Detections |
|---:|---:|---|
| 30% | 6 | laptop, mouse, 2 cups, dining table, keyboard |
| 50% | 5 | laptop, mouse, 2 cups, dining table |
| 70% | 5 | laptop, mouse, 2 cups, dining table |
| 90% | 4 | laptop, mouse, 2 cups |

The desk was called *dining table* (88.85%). A keyboard was detected at 30% as a part of the laptop. Neither is a separate target item in this task. The 90% cutoff suits this sample, not necessarily your photos. This is not a benchmark or an accuracy percentage. A real scene may lose legitimate objects at a higher cutoff.

## Run locally

Use Python 3.11 or 3.12 in a fresh virtual environment. From the extracted project folder on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe vision.py
.\.venv\Scripts\python.exe vision.py "my_desk.jpg" --threshold 0.70
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On Linux/macOS, use `python3 -m venv .venv`, then `.venv/bin/python` instead of the Windows executable. For a local interactive interface, install `gradio==5.49.1` in the same virtual environment and run `python app.py` using that environment’s Python. Open the local URL. No public sharing link is generated. The optional app performs a new inference when you click Detect objects; the notebook reuses predictions when varying the cutoff.

## Output and interpretation

Each CLI run creates an output folder and a ZIP under `runs/`. `detections.png` shows predicted boxes. `detections.csv` lists labels, scores as fractions and box corners in original upright image pixels. `results.json` includes versions and run metadata. `thresholds.csv` and `report.md` describe the comparison. Run time covers preprocessing, inference and postprocessing, not the initial download or rendering. No detection is not proof of absence.

## Method and provenance

* Model: [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50), revision `1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b`. The checkpoint is fetched as Safetensors and verified before use. Weights are not bundled.
* Environment used for the example: Python 3.12, PyTorch 2.8.0 CPU, Transformers 4.57.3, timm 1.0.22. A clean run may show small numeric differences.
* Input: a synthetic desk image generated for this project, not a photograph of a real workplace. Labels come from the model's vocabulary. The model may confuse similar items and miss objects that are small or partly hidden.
* Reference: Carion et al. [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872), ECCV 2020.

## Explore the results

- [Original sample](assets/desk.jpg) and [annotated result](assets/demo/detections.png)
- [Box coordinates and scores](assets/demo/detections.csv) and [threshold comparison](assets/demo/thresholds.csv)
- [Run report](assets/demo/report.md) and [reproducible example](assets/demo/results.json)

The notebook does not require your own photo. To compare a second scene, use Cell 4 and rerun Cell 3 at a different threshold. Check the boxes visually: a high score can still be a wrong label, and raising the cutoff can hide real objects.

**Project:** LIMBIRD Vision V1 · Md. Selim Azad, CMA · Applied AI experiment

The implementation and documentation were prepared with AI assistance. The project uses a pretrained model, which is credited above.

# LIMBIRD Vision V1 | Inference report

Input: AI-generated desk sample
Model: facebook/detr-resnet-50 (1d5f47bd3bdd2c4bbfa585418ffe6da5028b4c0b)
Image: 1536 x 1024 pixels
Score cutoff: 90.0% (inclusive)
Detections: 4
Counts: {'cup': 2, 'laptop': 1, 'mouse': 1}
Preprocess + inference + postprocess: 4.581 s on CPU

| Cutoff | Detections | Counts |
| --- | ---: | --- |
| 30% | 6 | cup: 2, dining table: 1, keyboard: 1, laptop: 1, mouse: 1 |
| 50% | 5 | cup: 2, dining table: 1, laptop: 1, mouse: 1 |
| 70% | 5 | cup: 2, dining table: 1, laptop: 1, mouse: 1 |
| 90% | 4 | cup: 2, laptop: 1, mouse: 1 |

These are predictions, not measured accuracy. A zero count does not prove absence.
Boxes use upright input pixels: left, top, right, bottom. Scores range from 0 to 1.
Review the annotated photo for private content before sharing.

# Would a newer backbone help our detector? (2026-12-23)

Research only: nothing trained, no code changed. Question from the user after
det-v4: is ResNet-34 (2015) holding the detector (D10) back?

## Short answer

Worth one fair test, but not first. ConvNeXt-Tiny, the obvious newer choice,
does **not** load in `cv2.dnn` (OpenCV 4.10), which our export requires, and is 2-3 times slower on
CPU. **RegNetX-3.2GF** is the best first candidate: it runs in `cv2.dnn`
unchanged, is smaller than ResNet-34 and about 1.5 times slower.

## Measured here

Backbone only (four feature levels), random weights, one 1184 x 832 page, CPU
with 8 threads, best of 3-4 runs. Rough numbers: timings moved by about 30 %
between runs. The full detector adds its own parts on top.

| Backbone | Parameters | onnxruntime | `cv2.dnn` 4.10 |
|---|---|---|---|
| ResNet-34 (now) | 21.3 M | 0.35-0.45 s | 0.33 s |
| RegNetX-3.2GF | 14.3 M | 0.46 s | 0.52 s |
| RegNetY-3.2GF | 17.9 M | 0.53 s | 0.63 s |
| ResNet-50 | 23.5 M | 0.51 s | 0.72 s |
| EfficientNetV2-S | 19.8 M | 0.91 s | 1.04 s |
| ConvNeXt-Tiny | 27.8 M | 0.99-1.06 s | **fails to load** (an `Add` with shapes it can't match) |

- Every backbone that loaded gave the same output as PyTorch (max difference
  under 0.001).
- Reshaping ConvNeXt's layer-scale weights did not fix the load. It does run in
  onnxruntime (MIT), so using it means switching engine, or trying a newer OpenCV.
- Swin was not measured (its export did not finish in time).

## What others found

- [Battle of the Backbones](https://arxiv.org/abs/2310.19909) (NeurIPS 2023,
  over 1,500 training runs): convolutional networks pretrained with labels on
  large datasets still win most tasks; much of the gain comes from the
  pretraining data, not only the design.
- On COCO object detection ConvNeXt-T and Swin-T tie (50.4 box AP,
  [WTConv paper](https://arxiv.org/pdf/2407.05848)). Photos, not manga.
- [Unconstrained Text Detection in Manga](https://arxiv.org/pdf/2009.04042) also
  uses a pretrained ResNet-34 (U-Net).
- **No published backbone comparison for manga text was found**, so only our own
  test can answer this.

## Licences

- torchvision code is BSD, like the ResNet-34 we use. Check the terms of
  the chosen pretrained weights before training.
- Checked 2026-12-26: torchvision's RegNetX-3.2GF weights carry no licence of
  their own, and neither do the ResNet-34 weights Inksight 4 started from. The
  code is BSD; whether ImageNet's research-only terms reach the weights is
  [not settled](https://discuss.pytorch.org/t/license-clarification-for-torchvision-resnet50-weights-and-fine-tuned-checkpoints/225542).
  So RegNetX adds no new licence problem compared with ResNet-34.
- DINOv3 ConvNeXt weights: [custom licence](https://ai.meta.com/resources/models-and-libraries/dinov3-license)
  (pass the licence on, show "Built with DINOv3", use limits). Avoid for an MIT app.
- YOLO backbones from Ultralytics: AGPL, ruled out (D3, D10).

## Suggested test

1. First fix the evaluation (`docs/PROGRESS.md`); otherwise a small gain can't
   be told from chance: det-v4's own rounds differ by up to 8 points on the hard set.
2. Train ResNet-34 and RegNetX-3.2GF from ImageNet weights with the same data,
   crops and number of rounds. det-v4 is not a fair baseline: it started from det-v3.
3. If possible repeat each with a second seed. Keep every round.
4. Adopt the new one only if hard-set text left drops by more than the difference
   between seeds, ordinary pages don't get worse, and CPU time is acceptable.
5. Only if RegNetX clearly helps, consider ConvNeXt-Tiny with onnxruntime.

Old checkpoints can't be the starting point: their weights fit ResNet-34 only.

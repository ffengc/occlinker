# Deflickering Vision-Based Occupancy Networks through Lightweight Spatio-Temporal Correlation

Fengcheng Yu<sup>1*</sup>, Haoran Xu<sup>1,2*</sup>, Canming Xia<sup>1,2</sup>, Ziyang Zong<sup>1</sup>, Guang Tan<sup>1†</sup>

<sup>1</sup>Sun Yat-sen University &nbsp;&nbsp;&middot;&nbsp;&nbsp; <sup>2</sup>Peng Cheng Laboratory

\* Equal contribution. &nbsp;&nbsp; † Corresponding author.

Vision-based occupancy networks (VONs) provide an end-to-end solution for reconstructing 3D
environments in autonomous driving. However, existing methods often suffer from temporal
inconsistencies, manifesting as flickering effects that compromise visual experience and
adversely affect decision-making. While recent approaches have incorporated historical data to
mitigate the issue, they often incur high computational costs and may introduce noisy
information that interferes with object detection. We propose OccLinker, a novel plugin
framework designed to seamlessly integrate with existing VONs for boosting performance. Our
method efficiently consolidates historical static and motion cues, learns sparse latent
correlations with current features through a dual cross-attention mechanism, and produces
correction occupancy components to refine the base network’s predictions. We propose a new
temporal consistency metric to quantitatively identify flickering effects. Extensive
experiments on two benchmark datasets demonstrate that our method delivers superior performance
with negligible computational overhead, while effectively eliminating flickering artifacts.

**Paper:** [Pattern Recognition](https://doi.org/10.1016/j.patcog.2026.114988) &nbsp;&nbsp; **arXiv:** [2502.15438](https://arxiv.org/abs/2502.15438) &nbsp;&nbsp; **Project page:** [ffengc.github.io/occlinker](https://ffengc.github.io/occlinker/)

## News & Updates

- [2026-12-25] Code released.
- [2026-09-27] Published online in [Pattern Recognition](https://doi.org/10.1016/j.patcog.2026.114988).
- [2026-09-12] Accepted by Pattern Recognition.
- [2025-02-21] Paper released on [arXiv](https://arxiv.org/abs/2502.15438).

## Code structure

OccLinker is a plug-in: the base network is kept frozen and only OccLinker is trained.
This repository provides OccLinker on two base networks.

| Directory | Base network | Benchmark |
|---|---|---|
| [`surroundocc/`](surroundocc) | SurroundOcc (R101-DCN) | SurroundOcc (nuScenes) |
| [`viewformer/`](viewformer) | ViewFormer (R50) | Occ3D-nuScenes |

The OccLinker module itself is [`occlinker.py`](surroundocc/projects/mmdet3d_plugin/occlinker/occlinker.py)
(the same file is used in both code bases).

## Getting started

1. [Installation](docs/install.md)
2. [Data preparation](docs/data.md)
3. [Training and evaluation](docs/getting_started.md)

## Acknowledgements

This project is built upon [SurroundOcc](https://github.com/weiyithu/SurroundOcc),
[ViewFormer](https://github.com/ViewFormerOcc/ViewFormer-Occ),
[BEVFormer](https://github.com/fundamentalvision/BEVFormer) and
[MMDetection3D](https://github.com/open-mmlab/mmdetection3d). We use the
[nuScenes](https://www.nuscenes.org/), [SurroundOcc](https://github.com/weiyithu/SurroundOcc) and
[Occ3D](https://github.com/Tsinghua-MARS-Lab/Occ3D) datasets. We thank the authors for their excellent work.

## Citation

```bibtex
@article{yu2027occlinker,
  title   = {Deflickering Vision-Based Occupancy Networks through Lightweight
             Spatio-Temporal Correlation},
  author  = {Yu, Fengcheng and Xu, Haoran and Xia, Canming
             and Zong, Ziyang and Tan, Guang},
  journal = {Pattern Recognition},
  volume  = {183},
  pages   = {114988},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.114988}
}
```

# OccLinker on SurroundOcc

This directory contains [SurroundOcc](https://github.com/weiyithu/SurroundOcc) (commit `419bf5b`)
with OccLinker, for the SurroundOcc benchmark. See the [main README](../README.md) for
installation, data preparation and usage.

Files added or modified for OccLinker:

| File | Change |
|---|---|
| `projects/mmdet3d_plugin/occlinker/` | OccLinker module (new) |
| `projects/mmdet3d_plugin/surroundocc/dense_heads/occ_head.py` | adds the OccLinker correction to the occupancy logits |
| `projects/mmdet3d_plugin/surroundocc/detectors/surroundocc.py` | features of the previous keyframes, frozen base network, prediction saving |
| `projects/mmdet3d_plugin/datasets/nuscenes_occupancy_4d_dataset.py` | previous keyframes and intermediate frames (new) |
| `projects/mmdet3d_plugin/datasets/nuscenes_occupancy_dataset.py` | sample token in the meta information; picklable for multi-process data loading |
| `projects/mmdet3d_plugin/datasets/pipelines/temporal.py` | pipelines of the temporal inputs (new) |
| `projects/mmdet3d_plugin/datasets/__init__.py`, `projects/mmdet3d_plugin/datasets/pipelines/__init__.py` | registration of the new modules |
| `projects/configs/occlinker/surroundocc_occlinker_r101.py` | OccLinker config (new) |
| `tools/test.py` | `--dump-dir` option |

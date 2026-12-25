# OccLinker on ViewFormer

This directory contains [ViewFormer](https://github.com/ViewFormerOcc/ViewFormer-Occ) (commit `bba3111`)
with OccLinker, for the Occ3D benchmark. See the [main README](../README.md) for
installation, data preparation and usage.

Files added or modified for OccLinker:

| File | Change |
|---|---|
| `projects/mmdet3d_plugin/occlinker/` | OccLinker module (new) |
| `projects/mmdet3d_plugin/models/dense_heads/viewformer_head.py` | adds the OccLinker correction to the occupancy logits |
| `projects/mmdet3d_plugin/models/detectors/viewformer.py` | features of the previous keyframes, frozen base network, prediction saving |
| `projects/mmdet3d_plugin/datasets/nuscenes_occ_4d.py` | previous keyframes and intermediate frames (new) |
| `projects/mmdet3d_plugin/datasets/nuscenes_occ.py` | picklable for multi-process data loading |
| `projects/mmdet3d_plugin/datasets/pipelines/temporal.py` | pipelines of the temporal inputs (new) |
| `projects/mmdet3d_plugin/datasets/__init__.py`, `projects/mmdet3d_plugin/datasets/pipelines/__init__.py` | registration of the new modules |
| `projects/configs/occlinker/viewformer_occlinker_r50_704x256.py` | OccLinker config (new) |
| `tools/occ_test.py` | `--dump-dir` option |
| `tools/dist_train.sh`, `tools/dist_test.sh` | launch `occ_train.py` / `occ_test.py` |
| `tools/create_occ_data.py` | imports the optional LiDAR-box converter only when it is used |

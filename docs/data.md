# Data preparation

Both benchmarks are built on nuScenes. Besides the keyframes, OccLinker uses the
intermediate camera frames between consecutive keyframes (the `sweeps` folder of nuScenes)
to compute its motion cues, so the **full nuScenes dataset including `sweeps`** is required.

## nuScenes

Download the full nuScenes v1.0 dataset (`samples`, `sweeps`, `maps`, `v1.0-trainval`, `v1.0-test`)
and the CAN bus expansion from the [nuScenes website](https://www.nuscenes.org/download).

## SurroundOcc benchmark (`surroundocc/`)

1. Download the 200x200x16 occupancy labels (train and val) provided by
   [SurroundOcc](https://github.com/weiyithu/SurroundOcc/blob/main/docs/data.md) and unzip them to `data/nuscenes_occ`.
2. Download the info files `nuscenes_infos_train.pkl` and `nuscenes_infos_val.pkl` provided by
   [SurroundOcc](https://github.com/weiyithu/SurroundOcc/blob/main/docs/data.md), or generate them:
   ```shell
   cd surroundocc
   python tools/create_data.py nuscenes --root-path ./data/nuscenes --out-dir ./data \
       --extra-tag nuscenes --version v1.0 --canbus ./data
   mv data/nuscenes_infos_temporal_train.pkl data/nuscenes_infos_train.pkl
   mv data/nuscenes_infos_temporal_val.pkl data/nuscenes_infos_val.pkl
   ```

```
surroundocc
├── ckpts/
│   └── surroundocc.pth
└── data/
    ├── can_bus/
    ├── nuscenes/
    │   ├── maps/
    │   ├── samples/
    │   ├── sweeps/
    │   ├── v1.0-test/
    │   └── v1.0-trainval/
    ├── nuscenes_occ/
    │   └── samples/
    ├── nuscenes_infos_train.pkl
    └── nuscenes_infos_val.pkl
```

## Occ3D benchmark (`viewformer/`)

1. Download the Occ3D-nuScenes labels (`gts/` and `annotations.json`) from the
   [CVPR 2023 3D Occupancy Prediction Challenge](https://github.com/CVPR2023-3D-Occupancy-Prediction/CVPR2023-3D-Occupancy-Prediction)
   and place them in `data/nuscenes`.
2. Generate the info files `occ_infos_temporal_train.pkl` and `occ_infos_temporal_val.pkl`:
   ```shell
   cd viewformer
   python tools/create_occ_data.py occ --root-path ./data/nuscenes --occ-path ./data/nuscenes \
       --canbus ./data --version v1.0-trainval --max-sweeps 10 --extra-tag occ --out-dir ./data/nuscenes
   ```

```
viewformer
├── ckpts/
│   └── viewformer_res50_704x256_depthpretrain_90e.pth
├── mmdetection3d/
└── data/
    ├── can_bus/
    └── nuscenes/
        ├── gts/
        ├── maps/
        ├── samples/
        ├── sweeps/
        ├── v1.0-test/
        ├── v1.0-trainval/
        ├── annotations.json
        ├── occ_infos_temporal_train.pkl
        └── occ_infos_temporal_val.pkl
```

## Pretrained base models

OccLinker is trained on top of the official models of the base networks, which are kept frozen.

| Base network | Download | Save as |
|---|---|---|
| SurroundOcc (R101-DCN) | [3D semantic occupancy model](https://pan.baidu.com/s/1179t83Z5wFNNnxnPeo6n1A?pwd=dmcq) of SurroundOcc (see its [Getting Started](https://github.com/weiyithu/SurroundOcc#getting-started)) | `surroundocc/ckpts/surroundocc.pth` |
| ViewFormer (R50) | [R50 model](https://drive.google.com/file/d/1_8ZD0IvtO7_T5l4TxRflQ3q07Oa7pcKB/view?usp=sharing) of ViewFormer | `viewformer/ckpts/viewformer_res50_704x256_depthpretrain_90e.pth` |

# Installation

Both code bases (`surroundocc/` and `viewformer/`) run in the same environment.

## Tested environment

| Package | Version |
|---|---|
| Python | 3.8 |
| CUDA | 11.3 |
| PyTorch / torchvision | 1.10.0 / 0.11.0 |
| mmcv-full | 1.6.0 |
| mmdet | 2.28.2 |
| mmsegmentation | 0.30.0 |
| mmdet3d | 1.0.0rc6 |
| nuscenes-devkit | 1.1.11 |
| numpy | 1.19.5 |
| timm | 1.0.9 |
| yapf | 0.40.0 |

## Step-by-step

**1. Create a conda environment.**
```shell
conda create -n occlinker python=3.8 -y
conda activate occlinker
```

**2. Install PyTorch.**
```shell
pip install torch==1.10.0+cu113 torchvision==0.11.0+cu113 -f https://download.pytorch.org/whl/torch_stable.html
```

**3. Install MMCV, MMDetection and MMSegmentation.**
```shell
pip install mmcv-full==1.6.0 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10/index.html
pip install mmdet==2.28.2 mmsegmentation==0.30.0
```

**4. Install MMDetection3D v1.0.0rc6 inside `viewformer/`** (the ViewFormer configs inherit from its base configs).
```shell
cd viewformer
git clone https://github.com/open-mmlab/mmdetection3d.git
cd mmdetection3d
git checkout v1.0.0rc6
pip install -e .
cd ../..
```

**5. Install the other dependencies.**
```shell
pip install nuscenes-devkit==1.1.11 timm==1.0.9 yapf==0.40.0 numpy==1.19.5 scikit-learn einops
```

**6. Compile the CUDA operators.**
```shell
# DCNv3, imported by the ViewFormer plug-in
cd viewformer/ops_dcnv3
sh ./make.sh
cd ../..

# Chamfer distance, imported by the SurroundOcc evaluation code
cd surroundocc/extensions/chamfer_dist
python setup.py install
cd ../../..
```

**7. Pretrained base models.** OccLinker is trained on top of the official base networks
(see [data preparation](data.md#pretrained-base-models)).

# Training and evaluation

OccLinker is trained as a plug-in: the base network is initialized from its official
checkpoint and kept frozen, and only OccLinker (including the motion encoder) is optimized.
All commands below use 4 GPUs with one sample per GPU.

## SurroundOcc benchmark

```shell
cd surroundocc

# train: CONFIG GPUS WORK_DIR
bash tools/dist_train.sh projects/configs/occlinker/surroundocc_occlinker_r101.py 4 work_dirs/surroundocc_occlinker

# evaluate: CONFIG CHECKPOINT GPUS
bash tools/dist_test.sh projects/configs/occlinker/surroundocc_occlinker_r101.py \
    work_dirs/surroundocc_occlinker/epoch_3.pth 4
```

## Occ3D benchmark

```shell
cd viewformer

# train: CONFIG GPUS
bash tools/dist_train.sh projects/configs/occlinker/viewformer_occlinker_r50_704x256.py 4 \
    --work-dir work_dirs/viewformer_occlinker

# evaluate: CONFIG CHECKPOINT GPUS
bash tools/dist_test.sh projects/configs/occlinker/viewformer_occlinker_r50_704x256.py \
    work_dirs/viewformer_occlinker/iter_21096.pth 4 --eval occ
```

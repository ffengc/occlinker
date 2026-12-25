# OccLinker on top of SurroundOcc (R101-DCN) on the SurroundOcc benchmark.
# The base network is initialized from the official SurroundOcc checkpoint and
# kept frozen; only OccLinker (including the motion encoder) is trained.
_base_ = ['../surroundocc/surroundocc.py']

num_prev_frames = 1  # number of previous keyframes L
use_semantic = True
img_norm_cfg = dict(
    mean=[103.530, 116.280, 123.675], std=[1.0, 1.0, 1.0], to_rgb=False)
class_names = ['barrier', 'bicycle', 'bus', 'car', 'construction_vehicle', 'motorcycle',
               'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface',
               'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation']

model = dict(
    freeze_base=True,
    pts_bbox_head=dict(
        occlinker=dict(
            in_channels=512,
            num_classes=17,
            token_dim=32,
            patch_size=6,
            num_heads=1,
            motion_in_channels=2,
            motion_channels=(4, 16, 32),
            motion_strides=(1, 1, 2),
            feat_size=(116, 200),
            occ_size=(200, 200, 16))))

dataset_type = 'CustomNuScenesOcc4DDataset'

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPrevMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMotionCues', downsample=5),
    dict(type='PhotoMetricDistortionMultiViewImage4D'),
    dict(type='LoadOccupancy', use_semantic=use_semantic),
    dict(type='NormalizeMultiviewImage4D', **img_norm_cfg),
    dict(type='PadMultiViewImage4D', size_divisor=32),
    dict(type='DefaultFormatBundle3D4D', class_names=class_names, with_label=False),
    dict(type='CustomCollect3D', keys=['img', 'img_prev', 'motion_cues', 'gt_occ'])
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPrevMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMotionCues', downsample=5),
    dict(type='LoadOccupancy', use_semantic=use_semantic),
    dict(type='NormalizeMultiviewImage4D', **img_norm_cfg),
    dict(type='PadMultiViewImage4D', size_divisor=32),
    dict(type='DefaultFormatBundle3D4D', class_names=class_names, with_label=False),
    dict(type='CustomCollect3D', keys=['img', 'img_prev', 'motion_cues', 'gt_occ'])
]

data = dict(
    train=dict(type=dataset_type, pipeline=train_pipeline, num_prev_frames=num_prev_frames),
    val=dict(type=dataset_type, pipeline=test_pipeline, num_prev_frames=num_prev_frames),
    test=dict(type=dataset_type, pipeline=test_pipeline, num_prev_frames=num_prev_frames))

find_unused_parameters = False

optimizer = dict(
    _delete_=True, type='AdamW', lr=2e-4, betas=(0.9, 0.999), weight_decay=0.01)
total_epochs = 3
runner = dict(type='EpochBasedRunner', max_epochs=total_epochs)
evaluation = dict(interval=1, pipeline=test_pipeline)
load_from = 'ckpts/surroundocc.pth'

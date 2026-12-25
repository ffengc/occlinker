# OccLinker on top of ViewFormer (R50, 704x256) on the Occ3D benchmark.
# The base network is initialized from the official ViewFormer checkpoint and
# kept frozen; only OccLinker (including the motion encoder) is trained.
_base_ = ['../viewformer/viewformer_r50_704x256_seq_90e.py']

num_prev_frames = 1  # number of previous keyframes L
num_gpus = 4
batch_size = 1
num_iters_per_epoch = 28130 // (num_gpus * batch_size)
num_epochs = 3

point_cloud_range = [-40, -40, -1.0, 40, 40, 5.4]
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
class_names = [
    'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
    'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
]
final_dim = (256, 704)
ida_aug_conf = {
    "resize_lim": (0.386, 0.55),
    "final_dim": final_dim,
    "bot_pct_lim": (0.0, 0.0),
    "rot_lim": (0.0, 0.0),
    "H": 900,
    "W": 1600,
    "rand_flip": True,
}

model = dict(
    freeze_base=True,
    depth_supvise=False,
    pts_bbox_head=dict(
        occlinker=dict(
            in_channels=256,
            num_classes=18,
            token_dim=32,
            patch_size=6,
            num_heads=1,
            motion_in_channels=2,
            motion_channels=(4, 16, 32),
            motion_strides=(1, 2, 2),
            feat_size=(32, 88),
            occ_size=(200, 200, 16))))

dataset_type = 'NuSceneOcc4D'
data_root = 'data/nuscenes/'

meta_keys = ('filename', 'ori_shape', 'img_shape', 'lidar2img',
             'depth2img', 'cam2img', 'pad_shape',
             'scale_factor', 'flip', 'pcd_horizontal_flip',
             'pcd_vertical_flip', 'box_mode_3d', 'box_type_3d',
             'img_norm_cfg', 'pcd_trans', 'sample_idx',
             'pcd_scale_factor', 'pcd_rotation', 'pts_filename',
             'transformation_3d_flow',
             'scene_token', 'can_bus', 'ego2lidar', 'prev_idx', 'next_idx',
             'ego2global', 'timestamp', 'img_trans_dict', 'ego_trans_dict')

train_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPrevMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMotionCues', downsample=5),
    dict(type='LoadOccGTFromFile', data_root=data_root, pc_range=point_cloud_range),
    dict(type='CustomResizeCropFlipImage4D', data_aug_conf=ida_aug_conf, training=True),
    dict(type='NormalizeMultiviewImage4D', **img_norm_cfg),
    dict(type='PadMultiViewImage4D', size_divisor=32),
    dict(type='DefaultFormatBundle3D4D', class_names=class_names, with_label=False),
    dict(type='Collect3D',
         keys=['img', 'img_prev', 'motion_cues', 'voxel_semantics', 'mask_lidar',
               'mask_camera', 'prev_exists'],
         meta_keys=meta_keys)
]

test_pipeline = [
    dict(type='LoadMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadPrevMultiViewImageFromFiles', to_float32=True),
    dict(type='LoadMotionCues', downsample=5),
    dict(type='LoadOccGTFromFile', data_root=data_root),
    dict(type='CustomResizeCropFlipImage4D', data_aug_conf=ida_aug_conf, training=False),
    dict(type='NormalizeMultiviewImage4D', **img_norm_cfg),
    dict(type='PadMultiViewImage4D', size_divisor=32),
    dict(
        type='MultiScaleFlipAug3D',
        img_scale=(1333, 800),
        pts_scale_ratio=1,
        flip=False,
        transforms=[
            dict(type='DefaultFormatBundle3D4D', class_names=class_names, with_label=False),
            dict(type='Collect3D', keys=['img', 'img_prev', 'motion_cues'], meta_keys=meta_keys)
        ])
]

data = dict(
    samples_per_gpu=batch_size,
    train=dict(type=dataset_type, pipeline=train_pipeline, num_prev_frames=num_prev_frames),
    val=dict(type=dataset_type, pipeline=test_pipeline, num_prev_frames=num_prev_frames),
    test=dict(type=dataset_type, pipeline=test_pipeline, num_prev_frames=num_prev_frames))

optimizer = dict(
    _delete_=True, type='AdamW', lr=2e-4, betas=(0.9, 0.999), weight_decay=0.01)
evaluation = dict(interval=num_iters_per_epoch * num_epochs, pipeline=test_pipeline)
checkpoint_config = dict(interval=num_iters_per_epoch, max_keep_ckpts=-1)
runner = dict(type='IterBasedRunner', max_iters=num_epochs * num_iters_per_epoch)
load_from = 'ckpts/viewformer_res50_704x256_depthpretrain_90e.pth'

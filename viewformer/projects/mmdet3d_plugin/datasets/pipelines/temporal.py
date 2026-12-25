"""Pipelines for the temporal inputs of OccLinker: the images of the previous
keyframes and the frame-difference motion cues of the intermediate frames."""
import cv2
import mmcv
import numpy as np
from mmcv.parallel import DataContainer as DC
from mmdet.datasets.builder import PIPELINES
from mmdet.datasets.pipelines import to_tensor
from mmdet3d.datasets.pipelines import DefaultFormatBundle3D

from .transform_3d import (CustomResizeCropFlipImage, NormalizeMultiviewImage,
                           PadMultiViewImage)


def _apply_to_prev(transform, results):
    """Apply a multi-view image transform to every previous keyframe."""
    for i, imgs in enumerate(results['img_prev']):
        results['img_prev'][i] = transform({'img': imgs})['img']
    return results


@PIPELINES.register_module()
class LoadPrevMultiViewImageFromFiles(object):
    """Load the multi-view images of the previous keyframes.

    Expects results['img_filename_prev'] to be a list (one entry per previous
    keyframe) of image filenames and adds results['img_prev'].
    """

    def __init__(self, to_float32=False, color_type='unchanged'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def __call__(self, results):
        results['img_prev'] = []
        for filenames in results['img_filename_prev']:
            imgs = [mmcv.imread(name, self.color_type) for name in filenames]
            if self.to_float32:
                imgs = [img.astype(np.float32) for img in imgs]
            results['img_prev'].append(imgs)
        return results

    def __repr__(self):
        return (f'{self.__class__.__name__}(to_float32={self.to_float32}, '
                f"color_type='{self.color_type}')")


@PIPELINES.register_module()
class LoadMotionCues(object):
    """Compute the frame-difference motion cues of OccLinker.

    For every interval between two consecutive keyframes and every camera,
    the first, middle and last intermediate frames are downsampled by
    ``downsample`` and converted to grayscale; the absolute differences of
    the first/middle and middle/last frames form a two-channel motion cue.
    An interval without intermediate frames yields zero motion.

    Expects results['motion_filenames'] (intervals x cameras x filenames) and
    the loaded keyframe images, and adds results['motion_cues'] of shape
    (num_intervals, num_cams, 2, H / downsample, W / downsample).
    This transform must be placed before any image resizing.
    """

    def __init__(self, downsample=5):
        self.downsample = downsample

    def frame_differences(self, filenames, size):
        h, w = size
        if len(filenames) == 0:
            return np.zeros((2, h, w), dtype=np.float32)
        frames = []
        for name in (filenames[0], filenames[len(filenames) // 2], filenames[-1]):
            img = cv2.resize(cv2.imread(name), (w, h))
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        diffs = np.stack([cv2.absdiff(frames[0], frames[1]), cv2.absdiff(frames[1], frames[2])])
        return (diffs / 255.).astype(np.float32)

    def __call__(self, results):
        sizes = [(int(img.shape[0] / self.downsample), int(img.shape[1] / self.downsample))
                 for img in results['img']]
        results['motion_cues'] = np.stack([
            np.stack([self.frame_differences(filenames, size)
                      for filenames, size in zip(interval, sizes)])
            for interval in results['motion_filenames']
        ])
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(downsample={self.downsample})'


@PIPELINES.register_module()
class CustomResizeCropFlipImage4D(CustomResizeCropFlipImage):
    """Resize, crop and flip the current keyframe, and apply the same
    transformation to the previous keyframes."""

    def __call__(self, results):
        results = super().__call__(results)
        for i, imgs in enumerate(results['img_prev']):
            prev = dict(
                img=imgs,
                img_trans_dict=results['img_trans_dict'],
                cam_intrinsic=[np.eye(4) for _ in imgs],
                lidar2cam=[np.eye(4) for _ in imgs])
            results['img_prev'][i] = super().__call__(prev)['img']
        return results


@PIPELINES.register_module()
class NormalizeMultiviewImage4D(NormalizeMultiviewImage):
    """Normalize the current and the previous keyframes."""

    def __call__(self, results):
        results = super().__call__(results)
        return _apply_to_prev(super().__call__, results)


@PIPELINES.register_module()
class PadMultiViewImage4D(PadMultiViewImage):
    """Pad the current and the previous keyframes."""

    def __call__(self, results):
        results = super().__call__(results)
        return _apply_to_prev(super().__call__, results)


@PIPELINES.register_module()
class DefaultFormatBundle3D4D(DefaultFormatBundle3D):
    """DefaultFormatBundle3D that also formats the temporal inputs:

    - img_prev: (L, N, C, H, W) tensor, DataContainer(stack=True)
    - motion_cues: (L, N, 2, h, w) tensor, DataContainer(stack=True)
    """

    def __call__(self, results):
        results = super().__call__(results)
        if 'img_prev' in results:
            imgs = np.stack([np.stack([img.transpose(2, 0, 1) for img in frame])
                             for frame in results['img_prev']])
            results['img_prev'] = DC(to_tensor(np.ascontiguousarray(imgs)), stack=True)
        if 'motion_cues' in results:
            results['motion_cues'] = DC(to_tensor(results['motion_cues']), stack=True)
        return results

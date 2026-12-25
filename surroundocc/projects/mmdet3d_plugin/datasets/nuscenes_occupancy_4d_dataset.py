import os

from mmdet.datasets import DATASETS
from nuscenes.nuscenes import NuScenes

from .nuscenes_occupancy_dataset import CustomNuScenesOccDataset


def collect_intermediate_frames(data_infos, data_root, version):
    """For every keyframe and camera, collect the filenames of the camera
    frames (nuScenes sweeps) between this keyframe and the next one."""
    nusc = NuScenes(version=version, dataroot=data_root, verbose=False)
    frames = []
    for info in data_infos:
        per_cam = []
        for cam_info in info['cams'].values():
            filenames = []
            sample_data = nusc.get('sample_data', cam_info['sample_data_token'])
            while sample_data['next']:
                sample_data = nusc.get('sample_data', sample_data['next'])
                if sample_data['is_key_frame']:
                    break
                filenames.append(os.path.join(data_root, sample_data['filename']))
            per_cam.append(filenames)
        frames.append(per_cam)
    return frames


@DATASETS.register_module()
class CustomNuScenesOcc4DDataset(CustomNuScenesOccDataset):
    """SurroundOcc occupancy dataset with the temporal inputs of OccLinker.

    Besides the current keyframe, every sample provides the images of the
    previous ``num_prev_frames`` keyframes of the same scene and, for each
    interval between two consecutive keyframes, the intermediate camera
    frames (nuScenes sweeps) from which the motion cues are computed.
    At the beginning of a scene the earliest available keyframe is repeated,
    so the first keyframe of a scene uses itself as history.
    """

    def __init__(self, *args, num_prev_frames=1, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_prev_frames = num_prev_frames
        self.intermediate_frames = collect_intermediate_frames(
            self.data_infos, self.data_root, self.version)

    def get_history_indices(self, index):
        """Indices of the previous keyframes followed by the current one,
        ordered from the oldest to the current keyframe."""
        scene_token = self.data_infos[index]['scene_token']
        indices = [index]
        for _ in range(self.num_prev_frames):
            prev = indices[0] - 1
            if prev >= 0 and self.data_infos[prev]['scene_token'] == scene_token:
                indices.insert(0, prev)
            else:
                indices.insert(0, indices[0])
        return indices

    def get_intermediate_frames(self, start, end):
        """Per-camera filenames of the camera frames strictly between the
        consecutive keyframes ``start`` and ``end``."""
        if start == end:
            return [[] for _ in self.data_infos[start]['cams']]
        return self.intermediate_frames[start]

    def get_data_info(self, index):
        input_dict = super().get_data_info(index)
        info = self.data_infos[index]
        input_dict['scene_token'] = info['scene_token']

        indices = self.get_history_indices(index)
        input_dict['img_filename_prev'] = [
            [cam_info['data_path'] for cam_info in self.data_infos[i]['cams'].values()]
            for i in indices[:-1]
        ]
        input_dict['motion_filenames'] = [
            self.get_intermediate_frames(indices[k], indices[k + 1])
            for k in range(len(indices) - 1)
        ]
        return input_dict

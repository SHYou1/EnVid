"""cd-fvd 0.1.1 folder sampling with a newly built, in-memory clip index."""

from cdfvd.utils.data_utils import VideoDataset as CdFvdVideos, preprocess
from torch.utils.data import DataLoader
from torchvision.datasets.video_utils import VideoClips

from .fvd import RESOLUTION, SEQUENCE_LENGTH


class _PaperVideos(CdFvdVideos):
    def __init__(self, paths):
        # Bypass the package constructor's loading/saving of metadata_16.pkl
        # beside the user's media. Build the same torchvision index from paths.
        self._clips = VideoClips([str(path) for path in paths], SEQUENCE_LENGTH, num_workers=4)
        for path, windows in zip(paths, self._clips.clips):
            if not len(windows):
                raise ValueError(f"No complete {SEQUENCE_LENGTH}-frame window in {path}")
        self._clips.get_clip_location = self.get_random_clip_from_video

    def __getitem__(self, index):
        # Preserve the upstream random selection. Report decode errors on their
        # source file instead of substituting another file on failure.
        video, _, _, _ = self._clips.get_clip(index)
        return preprocess(video, resolution=RESOLUTION)


def paper_loader(paths):
    return DataLoader(_PaperVideos(paths), batch_size=16, num_workers=4,
                      pin_memory=True, shuffle=True)

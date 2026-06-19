import json
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def sample_frames(path, num_frames, image_size):
    """Uniformly sample `num_frames` RGB frames from a video clip."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 1
    indices = np.linspace(0, total - 1, num_frames).astype(int)

    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            frame = np.zeros((image_size[1], image_size[0], 3), dtype=np.uint8)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (image_size[0], image_size[1]))
        frames.append(frame)
    cap.release()
    return np.stack(frames)


class RWFClipDataset(Dataset):
    def __init__(self, items, root, num_frames, image_size, mean, std):
        self.items = items
        self.root = root
        self.num_frames = num_frames
        self.image_size = image_size
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        frames = sample_frames(
            os.path.join(self.root, item["path"]), self.num_frames, self.image_size
        )
        frames = frames.astype(np.float32) / 255.0
        frames = (frames - self.mean) / self.std
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()
        return frames, item["label"]


def load_split(split_path, name):
    with open(split_path) as f:
        split = json.load(f)
    return split[name]

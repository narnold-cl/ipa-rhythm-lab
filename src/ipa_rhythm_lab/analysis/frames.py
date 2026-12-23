"""Analysis frame grid computation."""

from dataclasses import dataclass

import numpy as np


@dataclass
class FrameGrid:
    starts: np.ndarray
    frame_length: int
    hop: int
    n_samples: int

    @property
    def n_frames(self) -> int:
        return int(self.starts.shape[0])

    def center_times(self, sample_rate: int) -> np.ndarray:
        return (self.starts + self.frame_length / 2.0) / sample_rate

    def start_times(self, sample_rate: int) -> np.ndarray:
        return self.starts / sample_rate


def compute_frame_grid(n_samples: int, frame_length: int, hop: int) -> FrameGrid:
    """Return frame start indices covering the whole signal, zero-padded at the end."""
    if n_samples <= 0:
        return FrameGrid(starts=np.zeros(0, dtype=int), frame_length=frame_length, hop=hop, n_samples=0)
    if frame_length <= 0 or hop <= 0:
        raise ValueError("frame_length and hop must be positive")
    if n_samples <= frame_length:
        n_frames = 1
    else:
        n_frames = int(np.ceil((n_samples - frame_length) / hop)) + 1
    starts = np.arange(n_frames) * hop
    return FrameGrid(starts=starts, frame_length=frame_length, hop=hop, n_samples=n_samples)


def extract_frames(audio: np.ndarray, grid: FrameGrid) -> np.ndarray:
    """Extract frames as a (n_frames, frame_length) array with zero padding."""
    if grid.n_frames == 0:
        return np.zeros((0, grid.frame_length))
    padded = np.pad(audio, (0, max(0, grid.starts[-1] + grid.frame_length - audio.size)))
    return np.stack([padded[start : start + grid.frame_length] for start in grid.starts])

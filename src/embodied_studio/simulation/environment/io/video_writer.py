import os
import subprocess

import numpy as np


def format_video_saved_message(
    path: str,
    n_frames: int,
    width: int,
    height: int,
    fps: float,
) -> str:
    return f"Video saved to {path}: {n_frames} frames at {width}x{height} and {fps} FPS."


class VideoStreamWriter:
    """Stream frames to an mp4 through a persistent ffmpeg pipe.

    Keeps a single ffmpeg process alive and flushes each frame to disk as soon
    as it arrives, so an episode's frames are never all held in memory at once.
    Use ``append`` per frame, then ``close`` to finalize the file. Closing
    never discards output: the fragments already written stay readable.
    """

    def __init__(
        self,
        out_path: str,
        height: int,
        width: int,
        channels: int,
        fps: float = 30.0,
    ) -> None:
        if channels != 3:
            raise ValueError(f"Video frames must have 3 RGB channels, not {channels}")
        self.out_path = out_path
        self.height = height
        self.width = width
        self.channels = channels
        self.fps = fps
        self.n_frames = 0
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{width}x{height}",
                "-framerate",
                str(fps),
                "-i",
                "-",
                "-pix_fmt",
                "yuv420p",
                "-vcodec",
                "libx264",
                "-crf",
                "23",
                # Write independently readable fragments, including before a clean close.
                "-tune",
                "zerolatency",
                "-movflags",
                "+frag_keyframe+empty_moov+default_base_moof",
                "-frag_duration",
                "1000000",
                "-flush_packets",
                "1",
                out_path,
            ],
            stdin=subprocess.PIPE,
        )

    def append(self, frame: np.ndarray) -> None:
        if self.proc is None:
            raise RuntimeError("Cannot append to a closed VideoStreamWriter.")
        if frame.ndim != 3 or frame.shape[0] != self.height or frame.shape[1] != self.width:
            raise ValueError(
                f"Frame shape {tuple(frame.shape)} does not match writer ({self.height}x{self.width}x{self.channels})."
            )
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        self.proc.stdin.write(frame.tobytes())
        self.n_frames += 1

    def close(self) -> None:
        if self.proc is None:
            return
        try:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise OSError(f"ffmpeg failed while finalizing `{self.out_path}`.")
        finally:
            self.proc = None

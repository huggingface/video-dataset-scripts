import os
import ffmpeg

def get_key_frames(video_path: str, output_dir: str, fps: int = 1, overwrite: bool = True):
    """
    Minimal fallback implementation: extract frames at a fixed fps using ffmpeg.
    Not true I-frame/keyframe detection, but good enough to unblock usage.
    """
    os.makedirs(output_dir, exist_ok=True)
    out_pattern = os.path.join(output_dir, "%06d.jpg")
    (
        ffmpeg
        .input(video_path)
        .filter("fps", fps=fps)
        .output(out_pattern, **{"qscale:v": 2, "vsync": "vfr"},
                **({"y": None} if overwrite else {}))
        .global_args("-hide_banner", "-loglevel", "error")
        .run()
    )
    return output_dir

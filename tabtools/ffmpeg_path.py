"""Locate an ffmpeg binary: system ffmpeg if on PATH, else the one bundled with imageio-ffmpeg."""
import shutil


def get_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:  # pragma: no cover
        raise RuntimeError("ffmpeg not found: `pip install imageio-ffmpeg` or `brew install ffmpeg`") from e

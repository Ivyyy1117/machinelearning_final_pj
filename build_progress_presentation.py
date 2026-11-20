"""Build the offline single-file progress deck by embedding selected MP4s."""

import base64
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
TEMPLATE = ROOT / "PJ7_PROGRESS_PRESENTATION.template.html"
OUTPUT = ROOT / "PJ7_PROGRESS_PRESENTATION.html"
VIDEOS = {
    "__VIDEO_BASELINE__": ROOT / "outputs/act-push-t-50/eval-final-rerun/episode-002.mp4",
    "__VIDEO_SHAPEMIX__": ROOT / "outputs/act-shape-mix-90/eval-final/episode-008.mp4",
    "__VIDEO_RANDOM_SUCCESS__": ROOT / "outputs/act-push-t-random-120/eval/episode-022.mp4",
    "__VIDEO_RANDOM_UNSTABLE__": ROOT / "outputs/act-push-t-random-120/eval/episode-017.mp4",
}


def main():
    document = TEMPLATE.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="pj7-deck-") as directory:
        temporary = Path(directory)
        for index, (token, video) in enumerate(VIDEOS.items()):
            if not video.is_file():
                raise FileNotFoundError(video)
            webm = temporary / f"video-{index}.webm"
            subprocess.run([
                "ffmpeg", "-loglevel", "error", "-y", "-i", str(video),
                "-an", "-c:v", "libvpx-vp9", "-crf", "38", "-b:v", "0",
                "-deadline", "good", "-cpu-used", "4", str(webm),
            ], check=True)
            document = document.replace(token, base64.b64encode(webm.read_bytes()).decode("ascii"))
    remaining = [token for token in VIDEOS if token in document]
    if remaining:
        raise RuntimeError(f"Unreplaced tokens: {remaining}")
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"Built {OUTPUT} ({OUTPUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

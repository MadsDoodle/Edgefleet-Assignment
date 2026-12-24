"""The executed FFmpeg preparation path, using local temporary storage."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

FPS = 5

def run(args):
    p = subprocess.run([str(a) for a in args], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-700:] or 'Command failed')
    return p.stdout

def duration(path):
    value = run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=duration', '-of', 'default=nw=1:nk=1', path]).strip()
    try:
        return float(value)
    except ValueError:
        # Some MKV/WebM inputs report duration at container level only.
        return float(run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
             '-of', 'default=nw=1:nk=1', path]).strip())

def prepare_clip(r, data):

    cid = r["clip_id"]
    label = r["label"]
    src = Path(r["source_file"])

    start = float(r["start_time"])
    end = float(r["end_time"])

    dest = data / "clips" / label / f"{cid}.mp4"
    frame_dir = data / "frames" / cid
    stamp = data / "cache" / f"{cid}.json"

    dest.parent.mkdir(parents=True, exist_ok=True)
    frame_dir.mkdir(parents=True, exist_ok=True)
    stamp.parent.mkdir(parents=True, exist_ok=True)

    # Preserve the original cache signature.
    signature = dict(
        source=str(src),
        size=src.stat().st_size,
        mtime=src.stat().st_mtime_ns,
        start=start,
        end=end,
        label=label,
        fps=FPS,
        encoding="h264_crf20_25fps"
    )

    old = json.loads(stamp.read_text()) if stamp.exists() else {}
    n_frames = len(list(frame_dir.glob("*.jpg")))

    cached = (
        old == signature
        and dest.is_file()
        and n_frames > 0
        and abs(n_frames - (end - start) * FPS) <= 2
    )

    if cached:
        try:
            cached = abs(duration(dest) - (end - start)) <= 0.20
        except Exception:
            cached = False

    if not cached:

        # Work entirely on the faster local Colab disk.
        with tempfile.TemporaryDirectory(
            prefix=f"edgefleet_{cid}_",
            dir=None
        ) as temp_dir:

            temp_dir = Path(temp_dir)

            local_src = temp_dir / ("source" + src.suffix)
            local_clip = temp_dir / "clip.mp4"
            local_frames = temp_dir / "frames"

            local_frames.mkdir()

            shutil.copyfile(src, local_src)

            source_duration = duration(local_src)

            if not 0 <= start < end <= source_duration + 0.15:
                raise ValueError("Invalid source interval")

            # Standardize the video exactly as before.
            run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-threads", "1",
                "-ss", f"{start:.3f}",
                "-i", local_src,
                "-t", f"{end - start:.3f}",
                "-vf", "scale='min(1280,iw)':-2,fps=25",
                "-filter_threads", "1",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "20",
                "-threads", "1",
                "-an",
                local_clip
            ])

            if abs(duration(local_clip) - (end - start)) > 0.20:
                raise ValueError("Output duration mismatch")

            # Extract frames locally.
            run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-threads", "1",
                "-i", local_clip,
                "-vf", f"fps={FPS}",
                "-filter_threads", "1",
                "-q:v", "2",
                "-threads", "1",
                local_frames / "%05d.jpg"
            ])

            frames = sorted(local_frames.glob("*.jpg"))
            n_frames = len(frames)

            if not n_frames:
                raise ValueError("No frames extracted")

            # Save only completed outputs to Google Drive.
            stamp.unlink(missing_ok=True)

            temporary_dest = dest.with_suffix(".tmp.mp4")
            shutil.copyfile(local_clip, temporary_dest)
            temporary_dest.replace(dest)

            for old_frame in frame_dir.glob("*.jpg"):
                old_frame.unlink()

            for frame in frames:
                shutil.copyfile(frame, frame_dir / frame.name)

            # Write cache only after successful preparation.
            stamp.write_text(json.dumps(signature))

    return dict(
        clip_id=cid,
        path=str(dest.relative_to(data)),
        label=label,
        match_id=r["match_id"],
        duration_s=round(end - start, 2),
        is_replay=int("replay" in r["notes"].lower()),
        n_frames=n_frames,
        force_test=int(r["force_test"]),
        provenance=r["source"],
        source_file=str(src),
        actual_start_s=start,
        actual_end_s=end,
        group_quality=r["group_quality"],
        source_ref=r["source_ref"]
    )

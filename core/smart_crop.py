import cv2
import numpy as np
from pathlib import Path
from typing import Optional

CASCADE_PATH = Path(__file__).resolve().parent / "haarcascade_frontalface_default.xml"

def analyze_faces_in_video(
    video_path: Path,
    sample_fps: float = 2.0,
    start_sec: float = 0.0,
    duration_sec: Optional[float] = None
) -> dict:
    """
    Samples frames from video clip to detect face positions and layout mode.
    Uses OpenCV Haar Cascade with cap.grab() fast frame skipping and direct window seeking.
    Returns:
        {
            "mode": "single" | "split" | "center",
            "primary_x": float,  # Normalized 0.0 to 1.0
            "secondary_x": float | None,
            "face_count": int,
            "face_box": tuple | None # (norm_x, norm_y, norm_w, norm_h)
        }
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"mode": "center", "primary_x": 0.5, "secondary_x": None, "face_count": 0, "face_box": None}

    try:
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = max(1, int(video_fps / sample_fps))
        if start_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)
        max_frames = int(duration_sec * video_fps) if duration_sec else None

        face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
        face_x_coords = []
        face_boxes = []

        frame_idx = 0
        while cap.isOpened():
            if max_frames is not None and frame_idx >= max_frames:
                break
            if frame_idx % frame_interval != 0:
                if not cap.grab():  # Fast skip without full decode
                    break
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            h, w = frame.shape[:2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # Full-res detection with minSize=(24, 24) locks small 35-55px streamer webcams cleanly
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(24, 24))

            if len(faces) > 0:
                frame_faces = []
                for (fx, fy, fw, fh) in faces:
                    norm_cx = (fx + fw / 2.0) / float(w)
                    norm_w = fw / float(w)
                    norm_h = fh / float(h)
                    frame_faces.append(norm_cx)
                    # Weight corner webcam regions (x < 0.35 or x > 0.65) where gamer webcams sit
                    weight = 2 if (norm_cx < 0.35 or norm_cx > 0.65) else 1
                    for _ in range(weight):
                        face_boxes.append((fx / float(w), fy / float(h), norm_w, norm_h))
                face_x_coords.append(frame_faces)

            frame_idx += 1
    finally:
        cap.release()

    if not face_x_coords:
        return {"mode": "center", "primary_x": 0.5, "secondary_x": None, "face_count": 0, "face_box": None}

    # Aggregate face positions
    all_faces = [x for frame in face_x_coords for x in frame]
    if not all_faces:
        return {"mode": "center", "primary_x": 0.5, "secondary_x": None, "face_count": 0, "face_box": None}

    # Compute median face box with spatial outlier rejection
    median_box = None
    if face_boxes:
        arr = np.array(face_boxes)
        # Dominant spatial cluster (IQR around median x, y to discard stray in-game NPC faces)
        mx = float(np.median(arr[:, 0]))
        my = float(np.median(arr[:, 1]))
        dist = np.sqrt((arr[:, 0] - mx) ** 2 + (arr[:, 1] - my) ** 2)
        q75 = float(np.percentile(dist, 75))
        valid_cluster = arr[dist <= max(0.15, q75 * 1.5)]
        use_arr = valid_cluster if valid_cluster.size > 0 else arr
        median_box = (
            float(np.median(use_arr[:, 0])),
            float(np.median(use_arr[:, 1])),
            float(np.median(use_arr[:, 2])),
            float(np.median(use_arr[:, 3]))
        )

    # Check for split screen (two clusters of faces: e.g. Left < 0.45 and Right > 0.55)
    left_cluster = [x for x in all_faces if x < 0.45]
    right_cluster = [x for x in all_faces if x > 0.55]

    total_detections = len(all_faces)
    if len(left_cluster) > total_detections * 0.25 and len(right_cluster) > total_detections * 0.25:
        # Split-screen podcast layout detected!
        return {
            "mode": "split",
            "primary_x": float(np.median(left_cluster)),
            "secondary_x": float(np.median(right_cluster)),
            "face_count": 2,
            "face_box": median_box
        }

    # Single dominant speaker
    primary_x = float(np.median(all_faces))
    return {
        "mode": "single",
        "primary_x": primary_x,
        "secondary_x": None,
        "face_count": 1,
        "face_box": median_box
    }

def build_reframing_filter(
    analysis: dict,
    ass_subtitle_path: Optional[Path] = None,
    style: str = "blur"
) -> str:
    """
    Constructs the high-speed FFmpeg video filter chain to produce vertical 9:16 (or 16:9 landscape) video.
    
    Aspect Ratio & Framing Styles:
      - 'blur': 16:9 video centered with blurred top & bottom canvas (Optimized 1/4 res CPU blur)
      - 'fit': 16:9 video centered with clean cinematic black bars (Letterbox)
      - 'split_game': Dynamic top facecam + bottom 16:9 widescreen gameplay
      - 'smart': Face-centered 9:16 vertical crop (auto-delegates to split if 2 faces)
      - 'split': Top/bottom podcast split-screen
      - 'center': Direct 9:16 center crop
      - 'landscape': Original 16:9 widescreen (1920x1080) with subtitles
    """
    ass_filter = ""
    if ass_subtitle_path and ass_subtitle_path.exists():
        ass_escaped = str(ass_subtitle_path.name).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
        ass_filter = f",ass='{ass_escaped}'"

    # Auto-delegate smart to split if 2 podcast speakers are detected
    if style == "smart" and analysis.get("mode") == "split":
        style = "split"

    # 1. Blurred Canvas: Optimized downscale-blur-upscale (10x faster than full 1080p CPU boxblur)
    if style == "blur":
        return (
            f"[0:v]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            f"boxblur=6:2,scale=1080:1920:flags=bilinear[bg]; "
            f"[0:v]scale=1080:-2:force_original_aspect_ratio=decrease[fg]; "
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2{ass_filter}[v]"
        )

    # 1b. Smart Square Frame Mode (1:1 crop dynamically centered on detected speaker)
    if style == "square":
        norm_x = analysis.get("primary_x", 0.5)
        return (
            f"[0:v]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            f"boxblur=8:2,scale=1080:1920:flags=bilinear[bg]; "
            f"[0:v]scale=1080:1080:force_original_aspect_ratio=increase,"
            f"crop=w=1080:h=1080:x='max(0, min(iw-1080, iw*{norm_x:.3f} - 540))':y='(ih-1080)/2'[fg]; "
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2{ass_filter}[v]"
        )

    # 2. Cinematic Fit: 16:9 in vertical 9:16 with black bars (Letterbox)
    if style == "fit":
        return (
            f"[0:v]scale=1080:-2:force_original_aspect_ratio=decrease,"
            f"pad=1080:1920:(ow-iw)/2:(oh-ih)/2:color=black{ass_filter}[v]"
        )

    # 3. Dynamic Gaming Split: Centered facecam crop + Full Gameplay 16:9
    if style == "split_game":
        fb = analysis.get("face_box")  # (norm_x, norm_y, norm_w, norm_h)
        if fb:
            cx = fb[0] + fb[2] / 2.0
            cy = fb[1] + fb[3] / 2.0
            cw = max(0.22, min(0.42, fb[2] * 2.8))
            ch = max(0.22, min(0.42, fb[3] * 2.6))
            x0 = max(0.0, min(1.0 - cw, cx - cw / 2.0))
            y0 = max(0.0, min(1.0 - ch, cy - ch / 2.0))
            cam_crop = f"crop=w='in_w*{cw:.3f}':h='in_h*{ch:.3f}':x='in_w*{x0:.3f}':y='in_h*{y0:.3f}'"
        else:
            cam_crop = "crop=w='in_w*0.35':h='in_h*0.35':x='in_w*0.65':y='in_h*0.10'"
        return (
            f"[0:v]split=2[cam][game]; "
            f"[cam]{cam_crop},scale=1080:720:force_original_aspect_ratio=increase,crop=1080:720[top]; "
            f"[game]scale=1080:-2:force_original_aspect_ratio=decrease,pad=1080:1200:(ow-iw)/2:(oh-ih)/2:color=black[bot]; "
            f"[top][bot]vstack=inputs=2{ass_filter}[v]"
        )

    # 4. Podcast Split Screen: Top speaker and bottom speaker
    if style == "split":
        x1_norm = analysis.get("primary_x", 0.25)
        x2_norm = analysis.get("secondary_x", 0.75) if analysis.get("secondary_x") is not None else 0.75
        return (
            f"[0:v]split=2[sp1][sp2]; "
            f"[sp1]crop=w='min(in_w, in_h*1.0)':h='in_h':x='max(0, min(max(0, in_w-in_h), in_w*{x1_norm} - in_h/2))':y=0,scale=1080:960[top]; "
            f"[sp2]crop=w='min(in_w, in_h*1.0)':h='in_h':x='max(0, min(max(0, in_w-in_h), in_w*{x2_norm} - in_h/2))':y=0,scale=1080:960[bot]; "
            f"[top][bot]vstack=inputs=2{ass_filter}[v]"
        )

    # 5. Smart Face Tracking: 9:16 vertical crop following active face
    if style == "smart":
        norm_x = analysis.get("primary_x", 0.5)
        return (
            f"[0:v]crop=w='in_h*(9/16)':h='in_h':x='max(0, min(in_w - in_h*(9/16), in_w*{norm_x} - (in_h*(9/16))/2))':y=0,"
            f"scale=1080:1920{ass_filter}[v]"
        )

    # 6. Original 16:9 Landscape Mode (Widescreen 1920x1080)
    if style in ["landscape", "16:9"]:
        return f"[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2{ass_filter}[v]"

    # 7. Standard 9:16 Center Crop fallback
    return f"[0:v]crop=w='in_h*(9/16)':h='in_h':x='(in_w - in_h*(9/16))/2':y=0,scale=1080:1920{ass_filter}[v]"

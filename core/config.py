import os
import shutil
import subprocess
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

TEMP_DIR = BASE_DIR / "temp"
EXPORTS_DIR = BASE_DIR / "exports"
DOWNLOADS_DIR = BASE_DIR / "downloads"

TEMP_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""

def setup_system_paths():
    """Ensure ffmpeg, ffprobe, and deno are prepended to PATH."""
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    winget_packages = local_appdata / "Microsoft" / "WinGet" / "Packages"
    
    # 1. Add FFmpeg
    ffmpeg_candidates = [
        winget_packages / "Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe",
        Path("C:/Program Files/FFmpeg/bin"),
        Path("C:/ffmpeg/bin")
    ]
    for p in ffmpeg_candidates:
        if p.is_dir():
            bins = list(p.glob("**/ffmpeg.exe"))
            if bins:
                bin_dir = str(bins[0].parent)
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                break

    # 2. Add Deno (for yt-dlp fast YouTube extraction)
    deno_dir = winget_packages / "DenoLand.Deno_Microsoft.Winget.Source_8wekyb3d8bbwe"
    if deno_dir.is_dir():
        deno_str = str(deno_dir)
        if deno_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = deno_str + os.pathsep + os.environ.get("PATH", "")

setup_system_paths()

def get_ffmpeg_binary() -> str:
    which_ffmpeg = shutil.which("ffmpeg")
    if which_ffmpeg:
        return which_ffmpeg
    return "ffmpeg"

def get_ffprobe_binary() -> str:
    ffmpeg_bin = get_ffmpeg_binary()
    ffprobe_candidate = Path(ffmpeg_bin).parent / "ffprobe.exe"
    if ffprobe_candidate.exists():
        return str(ffprobe_candidate)
    which_ffprobe = shutil.which("ffprobe")
    if which_ffprobe:
        return which_ffprobe
    return "ffprobe"

def check_nvenc_support() -> bool:
    ffmpeg_bin = get_ffmpeg_binary()
    try:
        res = subprocess.run(
            [
                ffmpeg_bin, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=black:s=256x256:d=0.1",
                "-c:v", "h264_nvenc", "-f", "null", "-"
            ],
            capture_output=True, text=True, timeout=8
        )
        return res.returncode == 0
    except Exception:
        return False

HAS_NVENC = check_nvenc_support()

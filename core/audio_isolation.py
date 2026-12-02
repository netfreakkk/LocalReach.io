import threading
from pathlib import Path
from .subtitles import _WHISPER_LOCK

_DEMUCS_MODEL = None

def isolate_vocals_for_asr(clip_wav: Path) -> Path:
    """
    Separates clean vocals for Whisper/Gemini ASR.
    Shares _WHISPER_LOCK and offloads Demucs back to CPU after inference so 6 GB RTX 4050 VRAM never OOMs.
    """
    global _DEMUCS_MODEL
    try:
        import torch
        import torchaudio
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        with _WHISPER_LOCK:
            if _DEMUCS_MODEL is None:
                _DEMUCS_MODEL = get_model("htdemucs")
                _DEMUCS_MODEL.eval()

            use_cuda = torch.cuda.is_available()
            wav = sources = None
            try:
                if use_cuda:
                    _DEMUCS_MODEL.cuda()

                wav, sr = torchaudio.load(str(clip_wav))
                if wav.shape[0] == 1:
                    wav = wav.repeat(2, 1)
                if sr != 44100:
                    wav = torchaudio.functional.resample(wav, sr, 44100)
                if use_cuda:
                    wav = wav.cuda()

                with torch.no_grad():
                    sources = apply_model(_DEMUCS_MODEL, wav.unsqueeze(0), split=True, overlap=0.1)[0]
                vocals = sources[3].mean(dim=0, keepdim=True).cpu()
                vocals_16k = torchaudio.functional.resample(vocals, 44100, 16000)
            finally:
                if use_cuda:
                    del wav, sources
                    _DEMUCS_MODEL.cpu()
                    torch.cuda.empty_cache()

        out_wav = clip_wav.with_name(f"{clip_wav.stem}_vocals.wav")
        torchaudio.save(str(out_wav), vocals_16k, 16000)
        return out_wav
    except Exception:
        return clip_wav

"""
==============================================================================
AGSoft_Video_Speed_Ramp.py
==============================================================================
Нода: 🎬⏱️AGSoft Video Speed Ramp
Описание / Description:
Плавно меняет скорость внутри клипа: от speed_start до speed_end за время
рампы, дальше скорость остаётся постоянной. Профиль скорости задаётся
кривой (linear / ease_in / ease_out / smoothstep), рампа может отсчитываться
в секундах исходника или результата.
---
Smoothly changes the speed inside a clip: from speed_start to speed_end over
the ramp time, then the speed stays constant. The speed profile follows a
curve (linear / ease_in / ease_out / smoothstep); the ramp can be measured in
source seconds or in result seconds.

Возможности / Features:
⚡ Кривые разгона и постоянная фаза hold_start перед рампой.
   Ramp curves and a constant hold_start phase before the ramp.
⚡ Рампа на весь клип или только на отрезок start_time..end_time.
   Ramp over the whole clip or only over a start_time..end_time segment.
⚡ Приведение к постоянной частоте кадров (убирает VFR-дрожание).
   Constant frame rate output (removes VFR jitter).
⚡ Звук: растяжение по средней скорости, оригинал или отключение.
   Audio: average-speed stretch, original track, or mute.
⚡ Асинхронный ffmpeg: прогресс в интерфейсе и работающая отмена.
   Async ffmpeg: UI progress and a working cancel.
⚡ NVENC/CPU, выходы VIDEO и IMAGE, безопасные имена файлов.
   NVENC/CPU, VIDEO and IMAGE outputs, safe file naming.

Автор / Author: AGSoft
Дата / Date: 06.12.2026
==============================================================================
"""

import os
import re
import json
import math
import time
import shutil
import asyncio
import logging
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import folder_paths
import comfy.utils
import comfy.model_management

try:
    import imageio_ffmpeg
    FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_PATH = "ffmpeg"

try:
    from comfy_api.input_impl import VideoFromFile
    from comfy.comfy_types import IO
except Exception:
    VideoFromFile = None

    class IO:
        VIDEO = "VIDEO"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# print("[AGSoft Video Speed Ramp] v12.06.2 loaded (native async ffmpeg, link-aware validation, ramp curves, CFR)")

NODE_TAG = "[AGSoft Video Speed Ramp]"
FFMPEG_TIMEOUT = 3600.0
PROBE_TIMEOUT = 30.0
FRAME_TIMEOUT = 60.0
AUDIO_RATE = 48000
RAMP_STEPS = 8


def _find_ffprobe() -> str:
    """ffprobe next to ffmpeg, then PATH / ffprobe рядом с ffmpeg, затем PATH."""
    folder = os.path.dirname(os.path.abspath(FFMPEG_PATH))
    candidate = os.path.join(folder, "ffprobe.exe" if os.name == "nt" else "ffprobe")
    if os.path.isfile(candidate):
        return candidate
    return shutil.which("ffprobe") or ""


FFPROBE_PATH = _find_ffprobe()
_ENCODER_CACHE: Dict[str, bool] = {}


def _to_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _timecode(seconds: float) -> str:
    total = max(0.0, _to_float(seconds))
    whole = int(total)
    millis = int(round((total - whole) * 1000))
    if millis >= 1000:
        whole += 1
        millis = 0
    return f"{whole // 3600:02d}:{(whole % 3600) // 60:02d}:{whole % 60:02d}.{millis:03d}"


async def _collect(cmd: List[str], timeout: float) -> Tuple[int, str, str]:
    """Run a tool and always reap the process / Запуск с обязательной уборкой процесса."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode, out.decode("utf-8", "ignore"), err.decode("utf-8", "ignore")
    finally:
        try:
            proc.kill()
        except ProcessLookupError:
            logger.debug(f"{NODE_TAG} process already finished")
        await proc.wait()


def _parse_rate(value: Any) -> float:
    text = str(value or "0/0")
    if "/" in text:
        left, right = text.split("/", 1)
        denominator = _to_float(right)
        return _to_float(left) / denominator if denominator > 0 else 0.0
    return _to_float(text)


async def probe_media(path: str) -> Dict[str, Any]:
    """Media metadata via ffprobe with ffmpeg fallback / Метаданные через ffprobe и ffmpeg."""
    info: Dict[str, Any] = {
        "duration": 0.0, "width": 0, "height": 0,
        "fps": 0.0, "frames": 0, "has_audio": False,
    }
    if FFPROBE_PATH:
        try:
            code, out, _ = await _collect([
                FFPROBE_PATH, "-v", "error", "-show_entries",
                "format=duration:stream=codec_type,width,height,avg_frame_rate,nb_frames",
                "-of", "json", path,
            ], PROBE_TIMEOUT)
            if code == 0:
                data = json.loads(out or "{}")
                video = None
                for stream in data.get("streams") or []:
                    kind = stream.get("codec_type")
                    if kind == "video" and video is None:
                        video = stream
                    elif kind == "audio":
                        info["has_audio"] = True
                info["duration"] = _to_float((data.get("format") or {}).get("duration"))
                if video:
                    info["width"] = int(_to_float(video.get("width")))
                    info["height"] = int(_to_float(video.get("height")))
                    info["fps"] = _parse_rate(video.get("avg_frame_rate"))
                    info["frames"] = int(_to_float(video.get("nb_frames")))
                if info["width"] > 0 and info["duration"] > 0:
                    if info["frames"] <= 0 and info["fps"] > 0:
                        info["frames"] = int(round(info["duration"] * info["fps"]))
                    return info
        except Exception as e:
            logger.warning(f"{NODE_TAG} ffprobe failed: {e}")
    try:
        _, _, err = await _collect(
            [FFMPEG_PATH, "-nostdin", "-hide_banner", "-i", path], PROBE_TIMEOUT
        )
    except Exception as e:
        logger.error(f"{NODE_TAG} media probe failed: {e}")
        return info
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    if match:
        info["duration"] = (
            int(match.group(1)) * 3600 + int(match.group(2)) * 60 + float(match.group(3))
        )
    info["has_audio"] = re.search(r"Stream.*Audio:", err) is not None
    for line in err.splitlines():
        if "Video:" not in line:
            continue
        size = re.search(r"(\d{2,5})x(\d{2,5})", line)
        if size:
            info["width"] = int(size.group(1))
            info["height"] = int(size.group(2))
        rate = re.search(r"([\d.]+)\s*fps", line)
        if rate:
            info["fps"] = _to_float(rate.group(1))
        break
    if info["duration"] > 0 and info["fps"] > 0:
        info["frames"] = int(round(info["duration"] * info["fps"]))
    return info


def _base_dirs() -> List[str]:
    dirs = []
    for getter in (
        folder_paths.get_input_directory,
        folder_paths.get_output_directory,
        folder_paths.get_temp_directory,
    ):
        try:
            value = getter()
        except Exception as e:
            logger.warning(f"{NODE_TAG} folder lookup failed: {e}")
            continue
        if value:
            dirs.append(os.path.realpath(value))
    return dirs


def _allowed_path(path: str) -> bool:
    """Only ComfyUI folders are readable / Чтение только из папок ComfyUI."""
    real = os.path.realpath(path)
    for base in _base_dirs():
        try:
            if os.path.commonpath([real, base]) == base:
                return True
        except ValueError:
            continue
    return False


def _clean_subfolder(value: str) -> str:
    parts = []
    for chunk in str(value or "").replace("\\", "/").split("/"):
        chunk = chunk.strip()
        if chunk and chunk not in (".", ".."):
            parts.append(chunk)
    return os.path.join(*parts) if parts else ""


def _output_target(name: str, subfolder: str, overwrite: bool) -> str:
    base = os.path.realpath(folder_paths.get_output_directory())
    folder = os.path.join(base, _clean_subfolder(subfolder))
    os.makedirs(folder, exist_ok=True)
    safe = os.path.basename(str(name or "speed_ramp.mp4").strip()) or "speed_ramp.mp4"
    stem, ext = os.path.splitext(safe)
    stem = stem or "speed_ramp"
    ext = ext or ".mp4"
    target = os.path.join(folder, stem + ext)
    index = 1
    while not overwrite and os.path.exists(target):
        target = os.path.join(folder, f"{stem}_{index:05d}{ext}")
        index += 1
    return target


def _resolve_source(video: Any, video_path: str, temp_dir: str) -> str:
    """VIDEO input has priority over the path widget / Вход VIDEO важнее поля пути."""
    if video is not None:
        if hasattr(video, "get_stream_source"):
            try:
                source = video.get_stream_source()
                if isinstance(source, str) and os.path.isfile(source):
                    return os.path.realpath(source)
            except Exception as e:
                logger.warning(f"{NODE_TAG} stream source failed: {e}")
        for name in ("path", "_path", "video_path", "file_path", "source_path"):
            value = getattr(video, name, None)
            if isinstance(value, str) and os.path.isfile(value):
                return os.path.realpath(value)
        if hasattr(video, "save_to"):
            try:
                handle, target = tempfile.mkstemp(prefix="src_", suffix=".mp4", dir=temp_dir)
                os.close(handle)
                video.save_to(target)
                if os.path.isfile(target):
                    return target
            except Exception as e:
                logger.warning(f"{NODE_TAG} save_to failed: {e}")
        raise ValueError(f"{NODE_TAG} Cannot read VIDEO input / Не удалось прочитать вход VIDEO.")
    raw = str(video_path or "").strip()
    if not raw:
        raise ValueError(f"{NODE_TAG} No source given / Не задан источник видео.")
    real = os.path.realpath(raw)
    if not os.path.isfile(real):
        raise ValueError(f"{NODE_TAG} File not found / Файл не найден: {real}")
    if not _allowed_path(real):
        raise ValueError(f"{NODE_TAG} Path outside ComfyUI folders / Путь вне папок ComfyUI.")
    return real


def _atempo_chain(factor: float) -> str:
    """Each atempo instance is limited to 0.5..2.0 / Каждый atempo ограничен 0.5..2.0."""
    value = _clamp(_to_float(factor, 1.0), 0.05, 20.0)
    parts = []
    while value > 2.0:
        parts.append("atempo=2.0")
        value /= 2.0
    while value < 0.5:
        parts.append("atempo=0.5")
        value /= 0.5
    parts.append(f"atempo={value:.6f}")
    return ",".join(parts)


async def _encoder_available(name: str) -> bool:
    if name in _ENCODER_CACHE:
        return _ENCODER_CACHE[name]
    ok = False
    try:
        code, out, _ = await _collect(
            [FFMPEG_PATH, "-nostdin", "-hide_banner", "-encoders"], PROBE_TIMEOUT
        )
        ok = code == 0 and re.search(rf"\s{re.escape(name)}\s", out) is not None
    except Exception as e:
        logger.warning(f"{NODE_TAG} encoder probe failed: {e}")
    _ENCODER_CACHE[name] = ok
    return ok


async def _encoder_args(encoder_mode: str, quality: str, pixel_format: str) -> List[str]:
    """Constant-quality settings for both encoders / Постоянное качество для обоих кодировщиков."""
    mode = str(encoder_mode or "auto").strip().lower()
    preset = str(quality or "balanced").strip().lower()
    nvenc = await _encoder_available("h264_nvenc")
    if mode == "nvenc" and not nvenc:
        raise ValueError(f"{NODE_TAG} NVENC unavailable / NVENC недоступен, выберите cpu или auto.")
    use_nvenc = mode == "nvenc" or (mode == "auto" and nvenc)
    if use_nvenc and pixel_format == "yuv420p10le":
        logger.warning(f"{NODE_TAG} 10-bit needs CPU encoding / 10 бит требует CPU-кодирования.")
        use_nvenc = False
    if use_nvenc:
        cq, speed = "23", "p4"
        if preset == "fast":
            cq, speed = "26", "p1"
        elif preset == "quality":
            cq, speed = "20", "p7"
        return [
            "-c:v", "h264_nvenc", "-rc", "vbr", "-cq", cq, "-b:v", "0",
            "-preset", speed, "-pix_fmt", pixel_format,
        ]
    crf, speed = "23", "medium"
    if preset == "fast":
        crf, speed = "26", "veryfast"
    elif preset == "quality":
        crf, speed = "20", "slow"
    return ["-c:v", "libx264", "-preset", speed, "-crf", crf, "-pix_fmt", pixel_format]


async def _encode(cmd: List[str], total: float) -> None:
    """Progress goes to the UI, cancel stops ffmpeg / Прогресс в UI, отмена останавливает ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    errors = asyncio.create_task(proc.stderr.read())
    bar = comfy.utils.ProgressBar(100)
    started = time.monotonic()
    sent = 0
    try:
        while True:
            line = await proc.stdout.readline()
            if not line:
                break
            text = line.decode("utf-8", "ignore").strip()
            if text.startswith("out_time_us=") or text.startswith("out_time_ms="):
                micro = _to_float(text.split("=", 1)[1], -1.0)
                if micro >= 0 and total > 0:
                    percent = int(_clamp(micro / 1000000.0 / total * 100.0, 0, 100))
                    if percent != sent:
                        if hasattr(bar, "update_absolute"):
                            bar.update_absolute(percent, 100)
                        else:
                            bar.update(percent - sent)
                        sent = percent
            comfy.model_management.throw_exception_if_processing_interrupted()
            if time.monotonic() - started > FFMPEG_TIMEOUT:
                raise RuntimeError(f"{NODE_TAG} Encoding timeout / Превышен таймаут кодирования.")
        await proc.wait()
        detail = (await errors).decode("utf-8", "ignore").strip()
        if proc.returncode != 0:
            tail = detail.splitlines()[-1] if detail else "unknown error"
            logger.error(f"{NODE_TAG} ffmpeg log:\n{detail[-4000:]}")
            raise RuntimeError(f"{NODE_TAG} ffmpeg failed / ffmpeg завершился с ошибкой: {tail}")
        if hasattr(bar, "update_absolute"):
            bar.update_absolute(100, 100)
    finally:
        try:
            proc.kill()
        except ProcessLookupError:
            logger.debug(f"{NODE_TAG} encoder already finished")
        await proc.wait()
        if not errors.done():
            errors.cancel()


async def grab_frame(path: str, at: float, width: int, height: int) -> torch.Tensor:
    """Single frame as an IMAGE tensor / Один кадр как IMAGE-тензор."""
    need = width * height * 3
    if need > 0:
        cmd = [
            FFMPEG_PATH, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-ss", f"{max(0.0, at):.6f}", "-i", path,
            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            raw = await asyncio.wait_for(proc.stdout.read(), FRAME_TIMEOUT)
            if len(raw) >= need:
                arr = np.frombuffer(raw[:need], dtype=np.uint8).reshape(height, width, 3).copy()
                return torch.from_numpy(arr).float().div_(255.0).unsqueeze(0)
        except Exception as e:
            logger.warning(f"{NODE_TAG} frame grab failed: {e}")
        finally:
            if proc is not None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    logger.debug(f"{NODE_TAG} frame reader already finished")
                await proc.wait()
    return torch.zeros((1, 64, 64, 3), dtype=torch.float32)


def _curve_value(curve: str, u: float) -> float:
    """Normalized speed profile / Нормированный профиль скорости."""
    if curve == "ease_in":
        return u * u
    if curve == "ease_out":
        return 1.0 - (1.0 - u) * (1.0 - u)
    if curve == "smoothstep":
        return u * u * (3.0 - 2.0 * u)
    return u


def _output_basis_marks(s0: float, s1: float, curve: str, steps: int, ramp_out: float) -> List[float]:
    """Source-time marks for a ramp measured in result seconds / Отметки исходного времени."""
    fine = 32
    marks = [0.0]
    total = 0.0
    prev_u = 0.0
    prev_s = s0
    for step in range(1, steps + 1):
        target_u = step / steps
        span = (target_u - prev_u) / fine
        for index in range(1, fine + 1):
            u = prev_u + span * index
            current = s0 + (s1 - s0) * _curve_value(curve, u)
            total += (prev_s + current) * 0.5 * span * ramp_out
            prev_s = current
        marks.append(total)
        prev_u = target_u
    return marks


def ramp_phases(
    seg: float, s0: float, s1: float, ramp: float,
    curve: str, basis: str, hold: float,
) -> Tuple[List[Tuple[float, float, float, float, float]], float]:
    """Piecewise linear speed phases with exact time integrals / Кусочные фазы скорости."""
    hold = _clamp(hold, 0.0, seg)
    room = max(0.0, seg - hold)
    steps = 1 if curve == "linear" else RAMP_STEPS
    marks = [index / steps for index in range(steps + 1)]
    length = ramp if ramp > 0.0 else room
    if basis == "output" and ramp > 0.0:
        raw = _output_basis_marks(s0, s1, curve, steps, ramp)
        length = raw[-1]
        if length > 1e-6:
            marks = [value / length for value in raw]
    length = _clamp(length, 0.0, room)
    phases: List[Tuple[float, float, float, float, float]] = []
    out = 0.0
    if hold > 1e-6:
        phases.append((0.0, hold, s0, s0, 0.0))
        out = hold / s0
    cursor = hold
    for step in range(steps):
        start = hold + length * marks[step]
        stop = hold + length * marks[step + 1]
        span = stop - start
        if span <= 1e-9:
            continue
        sa = s0 + (s1 - s0) * _curve_value(curve, step / steps)
        sb = s0 + (s1 - s0) * _curve_value(curve, (step + 1) / steps)
        phases.append((start, stop, sa, sb, out))
        if abs(sb - sa) < 1e-6:
            out += span / sa
        else:
            out += (span / (sb - sa)) * math.log(sb / sa)
        cursor = stop
    if seg - cursor > 1e-6:
        phases.append((cursor, seg, s1, s1, out))
        out += (seg - cursor) / s1
    return phases, out


def phases_expression(phases: List[Tuple[float, float, float, float, float]]) -> str:
    """setpts expression in seconds divided by TB / Выражение setpts в секундах, делённых на TB."""
    if not phases:
        return ""
    flat = all(abs(p[2] - 1.0) < 1e-6 and abs(p[3] - 1.0) < 1e-6 for p in phases)
    if flat:
        return ""
    expr = ""
    for start, stop, sa, sb, base in reversed(phases):
        span = stop - start
        if abs(sb - sa) < 1e-6:
            part = f"({base:.6f})+(T-{start:.6f})/{sa:.6f}"
        else:
            coeff = span / (sb - sa)
            part = (
                f"({base:.6f})+({coeff:.6f})*log(({sa:.6f}+({sb - sa:.6f})"
                f"*(T-{start:.6f})/{span:.6f})/{sa:.6f})"
            )
        expr = part if not expr else f"if(lt(T,{stop:.6f}),{part},{expr})"
    return expr


def _plain_audio(slot: int, length: float, label: str) -> str:
    return (
        f"[{slot}:a]atrim=duration={length:.6f},asetpts=PTS-STARTPTS,"
        f"aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo[{label}]"
    )


def build_ramp_graph(
    duration: float, out_fps: float, start: float, end: float,
    phases: List[Tuple[float, float, float, float, float]], seg_out: float,
    has_audio: bool, audio_mode: str,
) -> Tuple[List[Tuple[Optional[float], Optional[float]]], str]:
    """Untouched edges plus the ramped middle / Нетронутые края и рампа в середине."""
    inputs: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    chains: List[str] = []
    video: List[str] = []
    audio: List[str] = []
    use_audio = has_audio and audio_mode == "stretch_avg"
    seg = end - start
    if start > 0.02:
        inputs.append((0.0, start))
        slot = len(inputs) - 1
        chains.append(
            f"[{slot}:v]trim=duration={start:.6f},setpts=PTS-STARTPTS,"
            f"fps={out_fps:.6f},settb=AVTB[vpre]"
        )
        video.append("[vpre]")
        if use_audio:
            chains.append(_plain_audio(slot, start, "apre"))
            audio.append("[apre]")
    inputs.append((start, seg))
    slot = len(inputs) - 1
    chain = f"[{slot}:v]trim=duration={seg:.6f},setpts=PTS-STARTPTS"
    expr = phases_expression(phases)
    if expr:
        chain += f",setpts='({expr})/TB'"
    chains.append(chain + f",fps={out_fps:.6f},settb=AVTB[vmid]")
    video.append("[vmid]")
    if use_audio:
        mid = (
            f"[{slot}:a]atrim=duration={seg:.6f},asetpts=PTS-STARTPTS,"
            f"aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo"
        )
        if seg_out > 0.01:
            mid += "," + _atempo_chain(seg / seg_out)
        chains.append(mid + "[amid]")
        audio.append("[amid]")
    if end < duration - 0.02:
        tail = duration - end
        inputs.append((end, tail))
        slot = len(inputs) - 1
        chains.append(
            f"[{slot}:v]trim=duration={tail:.6f},setpts=PTS-STARTPTS,"
            f"fps={out_fps:.6f},settb=AVTB[vpost]"
        )
        video.append("[vpost]")
        if use_audio:
            chains.append(_plain_audio(slot, tail, "apost"))
            audio.append("[apost]")
    if len(video) == 1:
        chains.append(f"{video[0]}null[outv]")
    else:
        chains.append("".join(video) + f"concat=n={len(video)}:v=1:a=0[outv]")
    if use_audio:
        if len(audio) == 1:
            chains.append(f"{audio[0]}anull[outa]")
        else:
            chains.append("".join(audio) + f"concat=n={len(audio)}:v=0:a=1[outa]")
    return inputs, ";".join(chains)


class AGSoftVideoSpeedRamp:
    """Smooth speed ramp node / Нода плавного изменения скорости."""

    OUTPUT_NODE = True
    RETURN_TYPES = (IO.VIDEO, "STRING", "IMAGE", "FLOAT", "STRING", "INT", "INT", "FLOAT", "INT")
    RETURN_NAMES = (
        "video", "video_path", "first_frame", "duration_seconds",
        "duration_timecode", "width", "height", "fps", "frames",
    )
    OUTPUT_TOOLTIPS = (
        "Result as a VIDEO object.\n---\nРезультат как объект VIDEO.",
        "Absolute path of the saved file.\n---\nАбсолютный путь сохранённого файла.",
        "First frame of the result as IMAGE.\n---\nПервый кадр результата как IMAGE.",
        "Result duration in seconds.\n---\nДлительность результата в секундах.",
        "Result duration as HH:MM:SS.mmm.\n---\nДлительность как HH:MM:SS.mmm.",
        "Frame width.\n---\nШирина кадра.",
        "Frame height.\n---\nВысота кадра.",
        "Frame rate.\n---\nЧастота кадров.",
        "Frame count.\n---\nКоличество кадров.",
    )
    FUNCTION = "apply_speed_ramp"
    CATEGORY = "AGSoft/Video"
    DESCRIPTION = (
        "🎬⏱️AGSoft Video Speed Ramp.\n"
        "Speed changes smoothly from speed_start to speed_end and then stays constant. The curve "
        "shapes the profile: linear, ease_in, ease_out or smoothstep. ramp_time is measured in source "
        "seconds or in result seconds depending on ramp_basis; 0 ramps across the whole segment. "
        "hold_start keeps speed_start before the ramp. start_time/end_time limit the effect to a "
        "fragment. Output is constant frame rate. Audio can be stretched by the average speed.\n"
        "---\n"
        "🎬⏱️AGSoft Video Speed Ramp.\n"
        "Скорость плавно меняется от speed_start до speed_end и затем остаётся постоянной. Кривая "
        "задаёт профиль: linear, ease_in, ease_out или smoothstep. ramp_time отсчитывается в секундах "
        "исходника или результата (ramp_basis); 0 — рампа на весь отрезок. hold_start держит "
        "speed_start до рампы. start_time/end_time ограничивают эффект фрагментом. Выход — постоянная "
        "частота кадров. Звук можно растянуть по средней скорости."
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "video_path": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "Source file inside ComfyUI input/output/temp. Used when video is not linked.\n"
                        "---\n"
                        "Исходный файл внутри input/output/temp ComfyUI. Если вход video не подключён."
                    ),
                }),
                "start_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Segment start in seconds. 0/0 with end_time applies the ramp to the whole clip.\n"
                        "---\n"
                        "Начало отрезка в секундах. 0/0 с end_time — рампа на весь клип."
                    ),
                }),
                "end_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Segment end in seconds. 0 means the end of the clip.\n"
                        "---\n"
                        "Конец отрезка в секундах. 0 — до конца клипа."
                    ),
                }),
                "speed_start": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05,
                    "tooltip": (
                        "Speed at the beginning. Below 1 = slow motion, above 1 = timelapse.\n"
                        "---\n"
                        "Скорость в начале. Меньше 1 — замедление, больше 1 — ускорение."
                    ),
                }),
                "speed_end": ("FLOAT", {
                    "default": 2.0, "min": 0.1, "max": 10.0, "step": 0.05,
                    "tooltip": (
                        "Speed reached at the end of the ramp and kept afterwards.\n"
                        "---\n"
                        "Скорость в конце рампы, сохраняется и дальше."
                    ),
                }),
                "ramp_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Ramp length. 0 = the whole segment. Units follow ramp_basis.\n"
                        "---\n"
                        "Длина рампы. 0 — весь отрезок. Единицы задаёт ramp_basis."
                    ),
                }),
                "ramp_curve": (["linear", "ease_in", "ease_out", "smoothstep"], {
                    "default": "linear",
                    "tooltip": (
                        "Shape of the speed profile between the two speeds.\n"
                        "---\n"
                        "Форма профиля скорости между двумя значениями."
                    ),
                }),
                "ramp_basis": (["source", "output"], {
                    "default": "source",
                    "tooltip": (
                        "source counts ramp_time in the original clip, output in the result.\n"
                        "---\n"
                        "source считает ramp_time по исходнику, output — по результату."
                    ),
                }),
                "hold_start": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1,
                    "tooltip": (
                        "Seconds played at speed_start before the ramp begins.\n"
                        "---\n"
                        "Секунды со скоростью speed_start до начала рампы."
                    ),
                }),
                "output_fps": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 240.0, "step": 1.0,
                    "tooltip": (
                        "Constant output frame rate. 0 keeps the source frame rate.\n"
                        "---\n"
                        "Постоянная частота кадров результата. 0 — как в исходнике."
                    ),
                }),
                "audio_mode": (["stretch_avg", "keep_original", "mute"], {
                    "default": "stretch_avg",
                    "tooltip": (
                        "stretch_avg matches the average speed approximately, keep_original copies the track.\n"
                        "---\n"
                        "stretch_avg примерно подгоняет звук по средней скорости, keep_original — копия."
                    ),
                }),
                "encoder_mode": (["auto", "nvenc", "cpu"], {
                    "default": "auto",
                    "tooltip": (
                        "auto = NVENC when available, otherwise CPU.\n"
                        "---\n"
                        "auto = NVENC при наличии, иначе CPU."
                    ),
                }),
                "quality_preset": (["fast", "balanced", "quality"], {
                    "default": "balanced",
                    "tooltip": (
                        "Encoding quality preset.\n---\nПресет качества кодирования."
                    ),
                }),
                "pixel_format": (["yuv420p", "yuv420p10le"], {
                    "default": "yuv420p",
                    "tooltip": (
                        "10-bit keeps gradients smooth and forces CPU encoding.\n"
                        "---\n"
                        "10 бит сохраняет градиенты и требует CPU-кодирования."
                    ),
                }),
                "output_name": ("STRING", {
                    "default": "speed_ramp.mp4",
                    "tooltip": (
                        "File name inside the output folder.\n---\nИмя файла в папке output."
                    ),
                }),
                "subfolder": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "Subfolder inside output. Unsafe segments are removed.\n"
                        "---\n"
                        "Подпапка внутри output. Небезопасные сегменты удаляются."
                    ),
                }),
                "overwrite": ("BOOLEAN", {
                    "default": False,
                    "tooltip": (
                        "False adds a numeric suffix instead of overwriting.\n"
                        "---\n"
                        "False добавляет числовой суффикс вместо перезаписи."
                    ),
                }),
            },
            "optional": {
                "video": (IO.VIDEO, {
                    "tooltip": (
                        "Source VIDEO object, has priority over video_path.\n"
                        "---\n"
                        "Исходный объект VIDEO, приоритетнее video_path."
                    ),
                }),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs) -> float:
        path = str(kwargs.get("video_path") or "")
        if kwargs.get("overwrite") and path and os.path.exists(path):
            return os.path.getmtime(path)
        return float("nan")

    @classmethod
    def VALIDATE_INPUTS(
        cls, input_types: Any = None, video_path: str = "",
        start_time: float = 0.0, end_time: float = 0.0,
    ) -> Any:
        """Linked inputs arrive as types only / Связанные входы приходят только как типы."""
        types = input_types or {}
        if "video" in types:
            if types["video"] != IO.VIDEO:
                return f"video must be VIDEO / вход video должен быть VIDEO: {types['video']}"
        else:
            raw = str(video_path or "").strip()
            if not raw:
                return "Connect video or set video_path / Подключите video или укажите video_path"
            real = os.path.realpath(raw)
            if not os.path.isfile(real):
                return f"File not found / Файл не найден: {real}"
            if not _allowed_path(real):
                return f"Path must be inside ComfyUI folders / Путь вне папок ComfyUI: {real}"
        if end_time > 0 and start_time >= end_time:
            return "end_time must be greater than start_time / end_time должен быть больше start_time"
        return True

    async def apply_speed_ramp(
        self, video_path: str, start_time: float, end_time: float, speed_start: float,
        speed_end: float, ramp_time: float, ramp_curve: str, ramp_basis: str,
        hold_start: float, output_fps: float, audio_mode: str, encoder_mode: str,
        quality_preset: str, pixel_format: str, output_name: str, subfolder: str,
        overwrite: bool, video: Any = None,
    ) -> Tuple[Any, str, torch.Tensor, float, str, int, int, float, int]:
        if not (os.path.isfile(FFMPEG_PATH) or shutil.which(FFMPEG_PATH)):
            raise RuntimeError(f"{NODE_TAG} ffmpeg not found / ffmpeg не найден.")
        temp_dir = tempfile.mkdtemp(prefix="agsoft_ramp_", dir=folder_paths.get_temp_directory())
        try:
            source = _resolve_source(video, video_path, temp_dir)
            info = await probe_media(source)
            duration = _to_float(info["duration"])
            width, height = int(info["width"]), int(info["height"])
            if width <= 0 or height <= 0 or duration <= 0:
                raise ValueError(f"{NODE_TAG} No video stream / В источнике нет видеопотока.")
            source_fps = _to_float(info["fps"]) or 30.0
            out_fps = _to_float(output_fps) or source_fps
            start = _clamp(_to_float(start_time), 0.0, max(0.0, duration - 0.05))
            end = _to_float(end_time)
            end = duration if end <= 0 else min(end, duration)
            if end - start < 0.05:
                raise ValueError(f"{NODE_TAG} Empty segment / Пустой отрезок.")
            s0 = _clamp(_to_float(speed_start, 1.0), 0.1, 10.0)
            s1 = _clamp(_to_float(speed_end, 2.0), 0.1, 10.0)
            phases, seg_out = ramp_phases(
                end - start, s0, s1, _to_float(ramp_time),
                str(ramp_curve), str(ramp_basis), _to_float(hold_start),
            )
            inputs, graph = build_ramp_graph(
                duration, out_fps, start, end, phases, seg_out,
                bool(info["has_audio"]), str(audio_mode),
            )
            estimate = start + seg_out + max(0.0, duration - end)
            target = _output_target(output_name, subfolder, bool(overwrite))
            if os.path.realpath(target) == os.path.realpath(source):
                raise ValueError(f"{NODE_TAG} Output equals source / Результат совпадает с источником.")
            cmd = [
                FFMPEG_PATH, "-nostdin", "-hide_banner", "-y",
                "-loglevel", "error", "-nostats", "-progress", "pipe:1",
            ]
            for begin, length in inputs:
                if begin is not None:
                    cmd += ["-ss", f"{begin:.6f}"]
                if length is not None:
                    cmd += ["-t", f"{length:.6f}"]
                cmd += ["-i", source]
            cmd += ["-filter_complex", graph, "-map", "[outv]"]
            if bool(info["has_audio"]) and str(audio_mode) == "stretch_avg":
                cmd += [
                    "-map", "[outa]", "-c:a", "aac", "-b:a", "192k",
                    "-ar", str(AUDIO_RATE), "-ac", "2",
                ]
            elif bool(info["has_audio"]) and str(audio_mode) == "keep_original":
                cmd += ["-map", "0:a:0", "-c:a", "aac", "-b:a", "192k"]
            else:
                cmd += ["-an"]
            cmd += await _encoder_args(encoder_mode, quality_preset, str(pixel_format))
            if target.lower().endswith((".mp4", ".mov")):
                cmd += ["-movflags", "+faststart"]
            cmd.append(target)
            await _encode(cmd, estimate)
            if not os.path.isfile(target):
                raise RuntimeError(f"{NODE_TAG} File was not created / Файл не создан.")
            result = await probe_media(target)
            seconds = _to_float(result["duration"])
            frame = await grab_frame(target, 0.0, width, height)
            holder = VideoFromFile(target) if VideoFromFile is not None else None
            logger.info(f"{NODE_TAG} saved {target} | {s0}->{s1} | {_timecode(seconds)}")
            return (
                holder, target, frame, seconds, _timecode(seconds),
                int(result["width"]), int(result["height"]),
                _to_float(result["fps"]), int(result["frames"]),
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "AGSoftVideoSpeedRamp": AGSoftVideoSpeedRamp
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftVideoSpeedRamp": "🎬⏱️AGSoft Video Speed Ramp"
}
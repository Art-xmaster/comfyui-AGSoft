"""
==============================================================================
AGSoft_Video_Time_Effects.py
==============================================================================
Нода: 🎬🔄AGSoft Video Time Effects
Описание / Description:
Эффекты времени для видео: постоянная скорость, реверс и boomerang с
синхронизацией звука. Эффект применяется ко всему клипу или к отрезку,
границы задаются в секундах или кадрах. Реверс собирается кусками, поэтому
весь клип не загружается в память.
---
Time effects for video: constant speed, reverse and boomerang with audio kept
in sync. The effect covers the whole clip or a segment, with boundaries in
seconds or frames. Reverse is assembled from chunks, so the whole clip is
never loaded into memory.

Возможности / Features:
⚡ Скорость 0.1–10, звук следует за ней цепочкой atempo.
   Speed 0.1–10, audio follows it through an atempo chain.
⚡ Реверс кусками и boomerang с повторами без дубля стыкового кадра.
   Chunked reverse and boomerang cycles without a duplicated join frame.
⚡ Интерполяция minterpolate (mci/blend/dup) или быстрый framerate.
   Interpolation via minterpolate (mci/blend/dup) or the faster framerate.
⚡ Отрезок в секундах или кадрах, края остаются без изменений.
   Segment in seconds or frames, the edges stay untouched.
⚡ Асинхронный ffmpeg: прогресс в интерфейсе и работающая отмена.
   Async ffmpeg: UI progress and a working cancel.
⚡ Микро-фейды звука на стыках, выходы VIDEO и IMAGE.
   Micro audio fades at the joins, VIDEO and IMAGE outputs.

Автор / Author: AGSoft
Дата / Date: 06.12.2026
==============================================================================
"""

import os
import re
import json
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

# print("[AGSoft Video Time Effects] v12.06.2 loaded (native async ffmpeg, link-aware validation, chunked reverse)")

NODE_TAG = "[AGSoft Video Time Effects]"
FFMPEG_TIMEOUT = 3600.0
PROBE_TIMEOUT = 30.0
FRAME_TIMEOUT = 60.0
MAX_INPUTS = 32
AUDIO_RATE = 48000
REVERSE_CHUNK_SECONDS = 10.0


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
    safe = os.path.basename(str(name or "time_effects.mp4").strip()) or "time_effects.mp4"
    stem, ext = os.path.splitext(safe)
    stem = stem or "time_effects"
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


def build_effects_graph(
    duration: float, fps: float, out_fps: float, start: float, end: float,
    speed: float, interpolation: str, mi_mode: str, reverse_on: bool,
    boomerang_on: bool, cycles: int, has_audio: bool, audio_mode: str, fade: float,
) -> Tuple[List[Tuple[Optional[float], Optional[float]]], str]:
    """Every part is a seeked input, reverse works chunk by chunk / Кусочный реверс без пика RAM."""
    inputs: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    chains: List[str] = []
    video: List[str] = []
    audio: List[str] = []
    use_audio = has_audio and audio_mode == "with_video"
    frame_step = 1.0 / fps

    def add_part(begin: float, length: float, rev: bool, drop: bool, plain: bool) -> None:
        inputs.append((begin, length))
        slot = len(inputs) - 1
        tag = f"p{slot}"
        chain = f"[{slot}:v]trim=duration={length:.6f},setpts=PTS-STARTPTS"
        sound = f"[{slot}:a]atrim=duration={length:.6f},asetpts=PTS-STARTPTS"
        if rev:
            chain += ",reverse,setpts=PTS-STARTPTS"
            sound += ",areverse,asetpts=PTS-STARTPTS"
        if drop:
            chain += ",trim=start_frame=1,setpts=PTS-STARTPTS"
            sound += f",atrim=start={frame_step:.6f},asetpts=PTS-STARTPTS"
        source_len = max(0.0, length - (frame_step if drop else 0.0))
        out_len = source_len
        if not plain:
            if abs(speed - 1.0) > 1e-6:
                chain += f",setpts=PTS/{speed:.6f}"
            if interpolation == "minterpolate":
                chain += f",minterpolate=fps={out_fps:.6f}:mi_mode={mi_mode}"
            elif interpolation == "framerate":
                chain += f",framerate=fps={out_fps:.6f}"
            out_len = source_len / speed
        chains.append(chain + f",fps={out_fps:.6f},settb=AVTB[v{tag}]")
        video.append(f"[v{tag}]")
        if use_audio:
            sound += f",aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo"
            if not plain and abs(speed - 1.0) > 1e-6:
                sound += "," + _atempo_chain(speed)
            if fade > 0.0 and out_len > 4.0 * fade:
                sound += (
                    f",afade=t=in:st=0:d={fade:.6f},"
                    f"afade=t=out:st={out_len - fade:.6f}:d={fade:.6f}"
                )
            chains.append(sound + f"[a{tag}]")
            audio.append(f"[a{tag}]")

    if start > 0.02:
        add_part(0.0, start, False, False, True)
    seg = end - start
    if reverse_on or boomerang_on:
        passes = cycles if boomerang_on else 1
        room = max(1, (MAX_INPUTS - 4) // max(1, passes))
        chunk = max(REVERSE_CHUNK_SECONDS, seg / room)
        if chunk > REVERSE_CHUNK_SECONDS:
            logger.warning(f"{NODE_TAG} reverse chunk grew to {chunk:.1f}s / кусок реверса увеличен.")
        first = int(round(start * fps))
        last = int(round(end * fps))
        step = max(1, int(round(chunk * fps)))
        bounds: List[Tuple[float, float]] = []
        cursor = first
        while cursor < last:
            nxt = min(last, cursor + step)
            bounds.append((cursor / fps, (nxt - cursor) / fps))
            cursor = nxt
        for cycle in range(passes):
            if boomerang_on:
                add_part(start, seg, False, cycle > 0, False)
            for index, (begin, length) in enumerate(reversed(bounds)):
                add_part(begin, length, True, index == 0, False)
    else:
        add_part(start, seg, False, False, False)
    if end < duration - 0.02:
        add_part(end, duration - end, False, False, True)
    if len(inputs) > MAX_INPUTS:
        raise ValueError(f"{NODE_TAG} Too many parts, narrow the segment / Слишком много частей.")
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


class AGSoftVideoTimeEffects:
    """Speed, reverse and boomerang node / Нода скорости, реверса и boomerang."""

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
    FUNCTION = "apply_time_effects"
    CATEGORY = "AGSoft/Video"
    DESCRIPTION = (
        "🎬🔄AGSoft Video Time Effects.\n"
        "Constant speed change, reverse and boomerang with audio kept in sync. The effect covers the "
        "whole clip or a segment set by start_time/end_time in seconds or frames; the edges stay "
        "untouched. Reverse is assembled from short chunks, so memory stays bounded. Boomerang plays "
        "forward then backward and can repeat, without duplicating the join frame. Interpolation adds "
        "intermediate frames for smooth slow motion. Short audio fades remove clicks at the joins.\n"
        "---\n"
        "🎬🔄AGSoft Video Time Effects.\n"
        "Постоянное изменение скорости, реверс и boomerang с синхронизацией звука. Эффект применяется "
        "ко всему клипу или к отрезку start_time/end_time в секундах или кадрах; края не меняются. "
        "Реверс собирается короткими кусками, поэтому память не переполняется. Boomerang играет вперёд "
        "и назад, может повторяться и не дублирует стыковой кадр. Интерполяция досоздаёт кадры для "
        "плавного замедления. Короткие фейды звука убирают щелчки на стыках."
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
                "time_unit": (["seconds", "frames"], {
                    "default": "seconds",
                    "tooltip": (
                        "Units of start_time and end_time.\n---\nЕдиницы start_time и end_time."
                    ),
                }),
                "start_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Segment start. 0/0 with end_time applies the effect to the whole clip.\n"
                        "---\n"
                        "Начало отрезка. 0/0 с end_time — эффект на весь клип."
                    ),
                }),
                "end_time": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Segment end. 0 means the end of the clip.\n"
                        "---\n"
                        "Конец отрезка. 0 — до конца клипа."
                    ),
                }),
                "speed": ("FLOAT", {
                    "default": 1.0, "min": 0.1, "max": 10.0, "step": 0.05,
                    "tooltip": (
                        "Speed multiplier. Below 1 = slow motion, above 1 = timelapse, 1 = unchanged.\n"
                        "---\n"
                        "Множитель скорости. Меньше 1 — замедление, больше 1 — ускорение, 1 — без изменений."
                    ),
                }),
                "interpolation": (["none", "minterpolate", "framerate"], {
                    "default": "none",
                    "tooltip": (
                        "minterpolate is accurate but slow, framerate is faster and softer.\n"
                        "---\n"
                        "minterpolate точнее, но медленнее; framerate быстрее и мягче."
                    ),
                }),
                "mi_mode": (["mci", "blend", "dup"], {
                    "default": "mci",
                    "tooltip": (
                        "minterpolate mode: motion compensation, blending or duplication.\n"
                        "---\n"
                        "Режим minterpolate: компенсация движения, смешивание или дублирование."
                    ),
                }),
                "target_fps": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 240.0, "step": 1.0,
                    "tooltip": (
                        "Output frame rate. 0 keeps the source frame rate.\n"
                        "---\n"
                        "Частота кадров результата. 0 — как в исходнике."
                    ),
                }),
                "reverse": (["off", "on"], {
                    "default": "off",
                    "tooltip": (
                        "Play backwards. Ignored when boomerang is on.\n"
                        "---\n"
                        "Воспроизведение задом наперёд. Игнорируется при включённом boomerang."
                    ),
                }),
                "boomerang": (["off", "on"], {
                    "default": "off",
                    "tooltip": (
                        "Forward then backward. Has priority over reverse.\n"
                        "---\n"
                        "Вперёд, затем назад. Приоритетнее reverse."
                    ),
                }),
                "boomerang_cycles": ("INT", {
                    "default": 1, "min": 1, "max": 10, "step": 1,
                    "tooltip": (
                        "How many forward+backward passes to play.\n"
                        "---\n"
                        "Сколько проходов вперёд+назад проиграть."
                    ),
                }),
                "audio_mode": (["with_video", "keep_original", "mute"], {
                    "default": "with_video",
                    "tooltip": (
                        "with_video follows the effects, keep_original copies the track, mute drops audio.\n"
                        "---\n"
                        "with_video следует эффектам, keep_original — копия дорожки, mute — без звука."
                    ),
                }),
                "audio_fade": ("FLOAT", {
                    "default": 8.0, "min": 0.0, "max": 100.0, "step": 1.0,
                    "tooltip": (
                        "Fade length in milliseconds at every join. 0 = off.\n"
                        "---\n"
                        "Длина фейда в миллисекундах на каждом стыке. 0 = выключено."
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
                    "default": "time_effects.mp4",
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

    async def apply_time_effects(
        self, video_path: str, time_unit: str, start_time: float, end_time: float,
        speed: float, interpolation: str, mi_mode: str, target_fps: float,
        reverse: str, boomerang: str, boomerang_cycles: int, audio_mode: str,
        audio_fade: float, encoder_mode: str, quality_preset: str, pixel_format: str,
        output_name: str, subfolder: str, overwrite: bool, video: Any = None,
    ) -> Tuple[Any, str, torch.Tensor, float, str, int, int, float, int]:
        if not (os.path.isfile(FFMPEG_PATH) or shutil.which(FFMPEG_PATH)):
            raise RuntimeError(f"{NODE_TAG} ffmpeg not found / ffmpeg не найден.")
        temp_dir = tempfile.mkdtemp(prefix="agsoft_time_", dir=folder_paths.get_temp_directory())
        try:
            source = _resolve_source(video, video_path, temp_dir)
            info = await probe_media(source)
            duration = _to_float(info["duration"])
            width, height = int(info["width"]), int(info["height"])
            if width <= 0 or height <= 0 or duration <= 0:
                raise ValueError(f"{NODE_TAG} No video stream / В источнике нет видеопотока.")
            fps = _to_float(info["fps"]) or 30.0
            out_fps = _to_float(target_fps) or fps
            factor = fps if str(time_unit) == "frames" else 1.0
            start = _clamp(_to_float(start_time) / factor, 0.0, max(0.0, duration - 0.05))
            raw_end = _to_float(end_time)
            end = duration if raw_end <= 0 else min(raw_end / factor, duration)
            if end - start < 0.05:
                raise ValueError(f"{NODE_TAG} Empty segment / Пустой отрезок.")
            rate = _clamp(_to_float(speed, 1.0), 0.1, 10.0)
            reverse_on = str(reverse) == "on"
            boomerang_on = str(boomerang) == "on"
            cycles = int(_clamp(_to_float(boomerang_cycles, 1.0), 1, 10))
            fade = _clamp(_to_float(audio_fade), 0.0, 100.0) / 1000.0
            inputs, graph = build_effects_graph(
                duration, fps, out_fps, start, end, rate, str(interpolation), str(mi_mode),
                reverse_on, boomerang_on, cycles, bool(info["has_audio"]), str(audio_mode), fade,
            )
            middle = (end - start) / rate
            if boomerang_on:
                middle *= 2.0 * cycles
            estimate = start + middle + max(0.0, duration - end)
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
            if bool(info["has_audio"]) and str(audio_mode) == "with_video":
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
            logger.info(
                f"{NODE_TAG} saved {target} | speed={rate} | rev={reverse_on} | "
                f"boomerang={boomerang_on} | {_timecode(seconds)}"
            )
            return (
                holder, target, frame, seconds, _timecode(seconds),
                int(result["width"]), int(result["height"]),
                _to_float(result["fps"]), int(result["frames"]),
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "AGSoftVideoTimeEffects": AGSoftVideoTimeEffects
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftVideoTimeEffects": "🎬🔄AGSoft Video Time Effects"
}
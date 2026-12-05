"""
==============================================================================
AGSoft_Video_Freeze_Frame.py
==============================================================================
Нода: 🎬⏸️AGSoft Video Freeze Frame
Описание / Description:
Вставляет один или несколько стоп-кадров в видео: клип играет до точки,
кадр замирает на заданное время, затем воспроизведение продолжается.
На время паузы звук заменяется тишиной, поэтому синхронизация сохраняется.
---
Inserts one or several freeze frames into a video: the clip plays up to the
point, the frame is held for the requested time, then playback resumes.
Audio is replaced with silence during the hold, so sync is preserved.

Возможности / Features:
⚡ Один стоп-кадр или список точек "время:длительность" через запятую.
   A single freeze frame or a list of "time:duration" points.
⚡ Точки в секундах или кадрах, а также первый/последний кадр клипа.
   Points in seconds or frames, plus the first/last frame of the clip.
⚡ Плавный вход в паузу и выход из неё (микро-замедление скорости).
   Smooth ease into the hold and out of it (micro speed ramp).
⚡ Отрезки читаются точечно через -ss/-t: клип не буферизуется в память.
   Ranges are read with -ss/-t: the clip is never buffered in RAM.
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

# print("[AGSoft Video Freeze Frame] v12.06.2 loaded (native async ffmpeg, link-aware validation, multi freeze points)")

NODE_TAG = "[AGSoft Video Freeze Frame]"
FFMPEG_TIMEOUT = 3600.0
PROBE_TIMEOUT = 30.0
FRAME_TIMEOUT = 60.0
MAX_INPUTS = 32
MAX_POINTS = 12
AUDIO_RATE = 48000
EASE_MIN_SPEED = 0.2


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
    safe = os.path.basename(str(name or "freeze_frame.mp4").strip()) or "freeze_frame.mp4"
    stem, ext = os.path.splitext(safe)
    stem = stem or "freeze_frame"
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


def _ease_segment(seg: float, head: bool, tail: bool, ease: float) -> Tuple[str, float]:
    """Speed eases into the hold and back / Скорость плавно входит в паузу и выходит."""
    limit = min(ease, max(0.0, (seg - 0.1) / 2.0))
    if limit < 0.05 or not (head or tail):
        return "", seg
    up_k = limit / (1.0 - EASE_MIN_SPEED)
    up_total = up_k * math.log(1.0 / EASE_MIN_SPEED)
    down_k = limit / (EASE_MIN_SPEED - 1.0)
    down_total = down_k * math.log(EASE_MIN_SPEED)
    t0 = limit if head else 0.0
    t1 = seg - (limit if tail else 0.0)
    f0 = up_total if head else 0.0
    f1 = f0 + (t1 - t0)
    total = f1 + (down_total if tail else 0.0)
    middle = f"({f0:.6f})+(T-{t0:.6f})"
    expr = middle
    if tail:
        down = (
            f"({f1:.6f})+({down_k:.6f})*log(1+({EASE_MIN_SPEED - 1.0:.6f})"
            f"*(T-{t1:.6f})/{limit:.6f})"
        )
        expr = f"if(lt(T,{t1:.6f}),{middle},{down})"
    if head:
        up = (
            f"({up_k:.6f})*log(({EASE_MIN_SPEED:.6f}+({1.0 - EASE_MIN_SPEED:.6f})"
            f"*T/{limit:.6f})/{EASE_MIN_SPEED:.6f})"
        )
        expr = f"if(lt(T,{t0:.6f}),{up},{expr})"
    return f"setpts='({expr})/TB'", total


def _audio_chain(slot: int, src_dur: float, out_dur: float, label: str) -> str:
    chain = (
        f"[{slot}:a]atrim=duration={src_dur:.6f},asetpts=PTS-STARTPTS,"
        f"aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo"
    )
    if out_dur > 0.01 and abs(out_dur - src_dur) > 0.01:
        chain += "," + _atempo_chain(src_dur / out_dur)
    return chain + f"[{label}]"


def _parse_points(
    raw: str, moment: float, hold: float, mode: str,
    unit: str, fps: float, duration: float,
) -> List[Tuple[float, float]]:
    """Freeze points in seconds, sorted and clamped / Точки в секундах, отсортированы."""
    pairs: List[Tuple[float, float]] = []
    text = str(raw or "").strip()
    if text:
        for chunk in text.replace(";", ",").split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            bits = chunk.split(":")
            at = _to_float(bits[0], -1.0)
            length = _to_float(bits[1], hold) if len(bits) > 1 else hold
            if at >= 0 and length > 0:
                pairs.append((at, length))
    else:
        at = moment
        if mode == "first_frame":
            at = 0.0
        elif mode == "last_frame":
            at = max(0.0, duration - 1.0 / fps)
        pairs.append((at, hold))
    result: List[Tuple[float, float]] = []
    for at, length in sorted(pairs, key=lambda item: item[0]):
        seconds = at / fps if unit == "frames" else at
        if seconds < 0 or seconds >= duration:
            logger.warning(f"{NODE_TAG} point skipped / точка пропущена: {at}")
            continue
        result.append((seconds, _clamp(length, 0.04, 60.0)))
        if len(result) >= MAX_POINTS:
            break
    if not result:
        raise ValueError(f"{NODE_TAG} No valid freeze points / Нет корректных точек стоп-кадра.")
    return result


def build_freeze_graph(
    points: List[Tuple[float, float]], duration: float, fps: float,
    has_audio: bool, audio_mode: str, ease: float,
) -> Tuple[List[Tuple[Optional[float], Optional[float]]], str, float]:
    """Each range is a separate seeked input / Каждый отрезок — отдельный вход с поиском."""
    inputs: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    chains: List[str] = []
    video: List[str] = []
    audio: List[str] = []
    use_audio = has_audio and audio_mode == "silence_gap"
    cursor = 0.0
    extra = 0.0

    def add_range(start: float, length: float, head: bool, tail: bool, tag: str) -> None:
        nonlocal extra
        inputs.append((start, length))
        slot = len(inputs) - 1
        expr, out_dur = _ease_segment(length, head, tail, ease)
        extra += out_dur - length
        chain = f"[{slot}:v]trim=duration={length:.6f},setpts=PTS-STARTPTS"
        if expr:
            chain += "," + expr
        chains.append(chain + f",fps={fps:.6f},settb=AVTB[v{tag}]")
        video.append(f"[v{tag}]")
        if use_audio:
            chains.append(_audio_chain(slot, length, out_dur, f"a{tag}"))
            audio.append(f"[a{tag}]")

    for index, (moment, hold) in enumerate(points):
        if moment - cursor > 0.02:
            add_range(cursor, moment - cursor, index > 0, True, f"r{index}")
        inputs.append((moment, 0.5))
        slot = len(inputs) - 1
        count = max(1, int(round(hold * fps)))
        chains.append(
            f"[{slot}:v]trim=end_frame=1,setpts=PTS-STARTPTS,"
            f"loop=loop={count - 1}:size=1:start=0,"
            f"setpts=N/{fps:.6f}/TB,fps={fps:.6f},settb=AVTB[vs{index}]"
        )
        video.append(f"[vs{index}]")
        if use_audio:
            chains.append(
                f"anullsrc=r={AUDIO_RATE}:cl=stereo,atrim=duration={hold:.6f},"
                f"asetpts=PTS-STARTPTS,"
                f"aformat=sample_fmts=fltp:sample_rates={AUDIO_RATE}:channel_layouts=stereo[as{index}]"
            )
            audio.append(f"[as{index}]")
        cursor = moment
    if duration - cursor > 0.02:
        add_range(cursor, duration - cursor, True, False, "post")
    if len(inputs) > MAX_INPUTS:
        raise ValueError(f"{NODE_TAG} Too many freeze points / Слишком много точек стоп-кадра.")
    if len(video) == 1:
        chains.append(f"{video[0]}null[outv]")
    else:
        chains.append("".join(video) + f"concat=n={len(video)}:v=1:a=0[outv]")
    if use_audio:
        if len(audio) == 1:
            chains.append(f"{audio[0]}anull[outa]")
        else:
            chains.append("".join(audio) + f"concat=n={len(audio)}:v=0:a=1[outa]")
    return inputs, ";".join(chains), duration + sum(p[1] for p in points) + extra


class AGSoftVideoFreezeFrame:
    """Freeze frame insertion node / Нода вставки стоп-кадров."""

    OUTPUT_NODE = True
    RETURN_TYPES = (IO.VIDEO, "STRING", "IMAGE", "FLOAT", "STRING", "INT", "INT", "FLOAT", "INT")
    RETURN_NAMES = (
        "video", "video_path", "freeze_frame", "duration_seconds",
        "duration_timecode", "width", "height", "fps", "frames",
    )
    OUTPUT_TOOLTIPS = (
        "Result as a VIDEO object.\n---\nРезультат как объект VIDEO.",
        "Absolute path of the saved file.\n---\nАбсолютный путь сохранённого файла.",
        "The frozen frame as IMAGE.\n---\nЗамороженный кадр как IMAGE.",
        "Result duration in seconds.\n---\nДлительность результата в секундах.",
        "Result duration as HH:MM:SS.mmm.\n---\nДлительность как HH:MM:SS.mmm.",
        "Frame width.\n---\nШирина кадра.",
        "Frame height.\n---\nВысота кадра.",
        "Frame rate.\n---\nЧастота кадров.",
        "Frame count.\n---\nКоличество кадров.",
    )
    FUNCTION = "apply_freeze_frame"
    CATEGORY = "AGSoft/Video"
    DESCRIPTION = (
        "🎬⏸️AGSoft Video Freeze Frame.\n"
        "Holds a frame for the requested time and then resumes playback. One point or a list "
        "'time:duration, time:duration'. Points can be seconds or frames, or the first/last frame. "
        "Ease adds a micro speed ramp into the hold and out of it. Audio during the hold is silence, "
        "so video and audio stay in sync. Ranges are read with input seeking, never buffered in RAM.\n"
        "---\n"
        "🎬⏸️AGSoft Video Freeze Frame.\n"
        "Замирает на кадре на заданное время и продолжает воспроизведение. Одна точка или список "
        "'время:длительность, время:длительность'. Точки задаются в секундах или кадрах, либо это "
        "первый/последний кадр. Ease добавляет микро-замедление на входе и выходе из паузы. Звук на "
        "паузе — тишина, синхронизация сохраняется. Отрезки читаются точечно, без буферизации в RAM."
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
                "freeze_at": (["time", "first_frame", "last_frame"], {
                    "default": "time",
                    "tooltip": (
                        "Which frame to hold when freeze_points is empty.\n"
                        "---\n"
                        "Какой кадр замораживать, если freeze_points пуст."
                    ),
                }),
                "time_unit": (["seconds", "frames"], {
                    "default": "seconds",
                    "tooltip": (
                        "Units of freeze_time and of the point list.\n"
                        "---\n"
                        "Единицы freeze_time и списка точек."
                    ),
                }),
                "freeze_time": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                    "tooltip": (
                        "Moment of the freeze in the selected units.\n"
                        "---\n"
                        "Момент стоп-кадра в выбранных единицах."
                    ),
                }),
                "freeze_duration": ("FLOAT", {
                    "default": 1.0, "min": 0.04, "max": 60.0, "step": 0.1,
                    "tooltip": (
                        "How long the frame is held, in seconds.\n"
                        "---\n"
                        "Сколько секунд держится кадр."
                    ),
                }),
                "freeze_points": ("STRING", {
                    "default": "",
                    "tooltip": (
                        "Optional list 'time:duration, time:duration'. Overrides the single point.\n"
                        "---\n"
                        "Список 'время:длительность, время:длительность'. Заменяет одиночную точку."
                    ),
                }),
                "freeze_ease": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": (
                        "Seconds of smooth deceleration into the hold and acceleration out of it. 0 = off.\n"
                        "---\n"
                        "Секунды плавного замедления перед паузой и разгона после. 0 = выключено."
                    ),
                }),
                "audio_mode": (["silence_gap", "keep_original", "mute"], {
                    "default": "silence_gap",
                    "tooltip": (
                        "silence_gap keeps sync, keep_original copies the track, mute drops audio.\n"
                        "---\n"
                        "silence_gap сохраняет синхронизацию, keep_original — дорожку, mute — без звука."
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
                    "default": "freeze_frame.mp4",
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
        cls, input_types: Any = None, video_path: str = "", freeze_duration: float = 1.0,
    ) -> Any:
        """Linked inputs arrive as types only / Связанные входы приходят только как типы."""
        types = input_types or {}
        if "video" in types:
            if types["video"] != IO.VIDEO:
                return f"video must be VIDEO / вход video должен быть VIDEO: {types['video']}"
            return True
        raw = str(video_path or "").strip()
        if not raw:
            return "Connect video or set video_path / Подключите video или укажите video_path"
        real = os.path.realpath(raw)
        if not os.path.isfile(real):
            return f"File not found / Файл не найден: {real}"
        if not _allowed_path(real):
            return f"Path must be inside ComfyUI folders / Путь вне папок ComfyUI: {real}"
        if _to_float(freeze_duration, 1.0) <= 0:
            return "freeze_duration must be positive / freeze_duration должен быть больше нуля"
        return True

    async def apply_freeze_frame(
        self, video_path: str, freeze_at: str, time_unit: str, freeze_time: float,
        freeze_duration: float, freeze_points: str, freeze_ease: float, audio_mode: str,
        encoder_mode: str, quality_preset: str, pixel_format: str, output_name: str,
        subfolder: str, overwrite: bool, video: Any = None,
    ) -> Tuple[Any, str, torch.Tensor, float, str, int, int, float, int]:
        if not (os.path.isfile(FFMPEG_PATH) or shutil.which(FFMPEG_PATH)):
            raise RuntimeError(f"{NODE_TAG} ffmpeg not found / ffmpeg не найден.")
        temp_dir = tempfile.mkdtemp(prefix="agsoft_freeze_", dir=folder_paths.get_temp_directory())
        try:
            source = _resolve_source(video, video_path, temp_dir)
            info = await probe_media(source)
            duration = _to_float(info["duration"])
            width, height = int(info["width"]), int(info["height"])
            if width <= 0 or height <= 0 or duration <= 0:
                raise ValueError(f"{NODE_TAG} No video stream / В источнике нет видеопотока.")
            fps = _to_float(info["fps"]) or 30.0
            points = _parse_points(
                freeze_points, _to_float(freeze_time), _to_float(freeze_duration, 1.0),
                str(freeze_at), str(time_unit), fps, duration,
            )
            inputs, graph, estimate = build_freeze_graph(
                points, duration, fps, bool(info["has_audio"]),
                str(audio_mode), _clamp(_to_float(freeze_ease), 0.0, 2.0),
            )
            target = _output_target(output_name, subfolder, bool(overwrite))
            if os.path.realpath(target) == os.path.realpath(source):
                raise ValueError(f"{NODE_TAG} Output equals source / Результат совпадает с источником.")
            cmd = [
                FFMPEG_PATH, "-nostdin", "-hide_banner", "-y",
                "-loglevel", "error", "-nostats", "-progress", "pipe:1",
            ]
            for start, length in inputs:
                if start is not None:
                    cmd += ["-ss", f"{start:.6f}"]
                if length is not None:
                    cmd += ["-t", f"{length:.6f}"]
                cmd += ["-i", source]
            cmd += ["-filter_complex", graph, "-map", "[outv]"]
            if bool(info["has_audio"]) and str(audio_mode) == "silence_gap":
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
            frame = await grab_frame(target, points[0][0], width, height)
            holder = VideoFromFile(target) if VideoFromFile is not None else None
            logger.info(f"{NODE_TAG} saved {target} | points={len(points)} | {_timecode(seconds)}")
            return (
                holder, target, frame, seconds, _timecode(seconds),
                int(result["width"]), int(result["height"]),
                _to_float(result["fps"]), int(result["frames"]),
            )
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


NODE_CLASS_MAPPINGS = {
    "AGSoftVideoFreezeFrame": AGSoftVideoFreezeFrame
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftVideoFreezeFrame": "🎬⏸️AGSoft Video Freeze Frame"
}
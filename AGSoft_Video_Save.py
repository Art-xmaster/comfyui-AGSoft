"""
==============================================================================
AGSoft_Video_Save.py
==============================================================================
Нода: 🎬AGSoft Video Save
Версия / Version: v12.06
Описание / Description:
Сохраняет видео из последовательности кадров ИЛИ конвертирует существующее
видео/файл. Сохраняет ТОЛЬКО включённое — любые комбинации, без лишних
файлов. Все опции сохранения выключены = режим NO-OP: в output ничего не
пишется, граф выше выполняется, а превью источника (с подмешанным входом
audio) показывается прямо в ноде и сериализуется в воркфлоу.
---
Saves video from an image sequence OR converts an existing video/file.
Saves ONLY what is enabled — any combination, no extra files. All save
options off = NO-OP mode: nothing is written to output, the upstream graph
still runs, and the source preview (with the audio input muxed) is shown
inside the node and serialized into the workflow.

Возможности / Features:
⚡ Комбинации сохранения: видео без звука, видео со звуком, звук отдельным
   M4A, первый кадр PNG — любое подмножество за один проход.
   Save combinations: video without audio, video with audio, audio as a
   separate M4A, first frame as PNG — any subset in one pass.
⚡ Приоритет источников: video (объект VIDEO) > video_path (строка) > images
   (тензор кадров). Приоритет звука: вход audio > дорожка самого источника.
   Source priority: video (VIDEO object) > video_path (string) > images
   (frame tensor). Audio priority: audio input > source video's own track.
⚡ NO-OP превью со звуком: файл+звук = быстрый ремукс (copy+AAC) в temp;
   только файл = прямой стрим по абсолютному пути; кадры = энкод в temp.
   NO-OP preview with audio: file+audio = fast remux (copy+AAC) to temp;
   file only = direct stream by absolute path; frames = encode to temp.
⚡ Кнопки НАД превью [💾🎬 Save + Meta] / [💾🎬 Save]: сохраняют текущее
   (temp или сохранённое) видео в output обычным копированием или быстрым
   ремуксом -c copy БЕЗ перекодирования; воркфлоу приходит из браузера.
   Buttons OVER the preview [💾🎬 Save + Meta] / [💾🎬 Save]: save the
   current (temp or saved) video into output by plain copy or fast -c copy
   remux, NO re-encode; the workflow comes from the browser.
⚡ Строка информации под превью: реальные W×H, fps, длительность, кодек,
   звуковая дорожка, размер файла (probe реального файла).
   Info footer under the preview: real W×H, fps, duration, codec, audio
   track, file size (probe of the actual file).
⚡ Виджеты настроек сворачиваются кнопкой-стрелкой (▲ = свёрнуто,
   ▼ = развернуто); состояние хранится у каждой ноды в node.properties и
   переживает перезагрузку. НОВАЯ нода создаётся полностью развёрнутой.
   Settings widgets collapse under the arrow button (▲ = collapsed,
   ▼ = expanded); state is stored per node in node.properties and survives
   reloads. A NEW node is created fully expanded.
⚡ Выходы: video_path (STRING), video (VIDEO-объект = кадры+звук+fps из
   готового/временного файла, без энкодинга), audio (сквозной), video_frames
   (IMAGE-тензор готового видео, только декод; тензор источника, если видео
   собрано из images), images (сквозной).
   Outputs: video_path (STRING), video (VIDEO object = frames+audio+fps from
   the finished/temp file, no encoding), audio (passthrough), video_frames
   (IMAGE tensor of the finished video, decode only; source tensor when the
   video was built from images), images (passthrough).
⚡ Метаданные: воркфлоу вшивается ЧИСТЫМ графом (comment ffmetadata для
   MP4/MKV/MOV/WebM, tEXt-чанки для PNG); перетаскивание сохранённого файла
   на канвас восстанавливает воркфлоу (большие/чужие контейнеры безопасно
   передаются дальше).
   Metadata: the workflow is embedded as a PURE graph (ffmetadata comment
   for MP4/MKV/MOV/WebM, tEXt chunks for PNG); dragging the saved file onto
   the canvas restores the workflow (large/foreign containers are safely
   passed through).
⚡ Кодеки: h264/h265 CPU, h264/h265 NVENC, VP9/AV1 WebM, FFV1 MKV, ProRes
   MOV, GIF, WebP + video/copy-mp4 (копирование потока); список combo
   строится динамически по доступным энкодерам ffmpeg.
   Codecs: h264/h265 CPU, h264/h265 NVENC, VP9/AV1 WebM, FFV1 MKV, ProRes
   MOV, GIF, WebP + video/copy-mp4 (stream copy); the combo list is built
   dynamically from available ffmpeg encoders.
⚡ Путь сохранения: output (или temp при save_output=False) + subfolder +
   filename_prefix_<метка времени>; подпапки и префиксы санациируются,
   целевой каталог проверяется на выход за пределы базовой папки.
   Save path: output (or temp when save_output=False) + subfolder +
   filename_prefix_<timestamp>; subfolders and prefixes are sanitized and
   the target directory is checked for escaping the base folder.
⚡ Серверные эндпоинты (асинхронные, валидируемые): /agsoft/stream_path
   (отдача файла с Range), /agsoft/preview_path (живой транскод для no-op),
   /agsoft/embed_workflow, /agsoft/extract_workflow, /agsoft/video_save_now
   (кнопки сохранения без перекодирования). Мутирующие роуты отвечают
   только локальному вызову.
   Server endpoints (async, validated): /agsoft/stream_path (file serving
   with Range), /agsoft/preview_path (live transcode for no-op),
   /agsoft/embed_workflow, /agsoft/extract_workflow, /agsoft/video_save_now
   (save buttons without re-encoding). Mutating routes serve local callers
   only.
⚡ Все процессы ffmpeg — асинхронное ядро с гарантированным завершением
   (kill + wait) и таймаутами; лимиты (таймауты, размер drop, слоты
   превью, кадры и бюджет памяти декода) — константы модуля.
   Every ffmpeg process runs on the async core with guaranteed teardown
   (kill + wait) and timeouts; limits (timeouts, drop size, preview slots,
   decode frame cap and memory budget) are module constants.
⚡ Полная совместимость: имена/порядок виджетов, входы, выходы, значения по
   умолчанию, ключи сериализации превью и состояние спойлера не менялись —
   старые воркфлоу открываются как раньше.
   Full compatibility: widget names/order, inputs, outputs, defaults,
   preview serialization keys and spoiler state are unchanged — old
   workflows open exactly as before.

Автор / Author: AGSoft
Дата / Date: 06.12.2026
==============================================================================
"""
import os
import re
import json
import time
import zlib
import wave
import struct
import shutil
import asyncio
import logging
import tempfile
import threading
import mimetypes
from typing import Any, Optional, Union

import numpy as np
import torch
from PIL import Image
from aiohttp import web

import folder_paths
from server import PromptServer

# print("[AGSoft Video Save] v12.06 loaded (async ffmpeg core, local-only save routes, capped decode)")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _find_ffmpeg() -> str:
    """
    Finds ffmpeg: imageio_ffmpeg first, then PATH.
    ---
    Ищет ffmpeg: сначала imageio_ffmpeg, затем PATH.
    """
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] imageio_ffmpeg unavailable: {e}")
    return shutil.which("ffmpeg") or "ffmpeg"


FFMPEG_PATH = _find_ffmpeg()


def _ffmpeg_available() -> bool:
    """
    True when ffmpeg is really usable.
    ---
    True, если ffmpeg реально доступен.
    """
    p = FFMPEG_PATH or ""
    if not p:
        return False
    if os.path.isabs(p) or os.sep in p:
        return os.path.isfile(p)
    return shutil.which(p) is not None


try:
    from comfy_api.input_impl import VideoFromFile
    from comfy.comfy_types import IO
except ImportError:
    VideoFromFile = None

    class IO:
        VIDEO = "VIDEO"
        AUDIO = "AUDIO"


# ------------------------------------------------------------------------------
# Единые лимиты модуля: предсказуемое поведение без внешних настроек.
# Single module limits: predictable behavior without external settings.
# ------------------------------------------------------------------------------
MAX_FFMPEG_TIMEOUT = 900
PROBE_TIMEOUT = 15
# Максимальный размер файла для drag&drop restore (байты).
# Maximum file size for drag&drop restore (bytes).
DROP_MAX_BYTES = 2048 * 1024 * 1024
# Чтение/превью разрешено ТОЛЬКО из input/output/temp (containment + realpath).
# Reading/preview allowed ONLY from input/output/temp (containment + realpath).
_PREVIEW_ACTIVE = 0
_PREVIEW_MAX = 2
# Лимит кадров для выхода video_frames при декодировании файла (0 = без лимита).
# Frame cap for the video_frames output when decoding a file (0 = unlimited).
MAX_TENSOR_FRAMES = 1200
# Бюджет памяти float32-тензора: защита от переполнения RAM на больших видео.
# Memory budget of the float32 tensor: guards RAM on large videos.
MAX_TENSOR_BYTES = 2 * 1024 * 1024 * 1024

# ------------------------------------------------------------------------------
# Пресеты форматов/кодеков.
# Format/codec presets.
# ------------------------------------------------------------------------------
FORMAT_PRESETS = {
    "video/h264-mp4": {
        "ext": "mp4",
        "vcodec": "libx264",
        "acodec": "aac",
        "pix_fmt": "yuv420p",
        "mime": "video/mp4",
    },
    "video/h265-mp4": {
        "ext": "mp4",
        "vcodec": "libx265",
        "acodec": "aac",
        "pix_fmt": "yuv420p",
        "mime": "video/mp4",
    },
    "video/h264-nvenc-mp4": {
        "ext": "mp4",
        "vcodec": "h264_nvenc",
        "acodec": "aac",
        "pix_fmt": "yuv420p",
        "mime": "video/mp4",
    },
    "video/h265-nvenc-mp4": {
        "ext": "mp4",
        "vcodec": "hevc_nvenc",
        "acodec": "aac",
        "pix_fmt": "yuv420p",
        "mime": "video/mp4",
    },
    "video/webm": {
        "ext": "webm",
        "vcodec": "libvpx-vp9",
        "acodec": "libopus",
        "pix_fmt": "yuv420p",
        "mime": "video/webm",
    },
    "video/av1-webm": {
        "ext": "webm",
        "vcodec": "libsvtav1",
        "acodec": "libopus",
        "pix_fmt": "yuv420p",
        "mime": "video/webm",
    },
    "video/ffv1-mkv": {
        "ext": "mkv",
        "vcodec": "ffv1",
        "acodec": "pcm_s16le",
        "pix_fmt": "yuv420p",
        "mime": "video/x-matroska",
    },
    "video/prores-mov": {
        "ext": "mov",
        "vcodec": "prores_ks",
        "acodec": "pcm_s16le",
        "pix_fmt": "yuv422p10le",
        "mime": "video/quicktime",
    },
    "image/gif": {
        "ext": "gif",
        "vcodec": "gif",
        "acodec": None,
        "pix_fmt": None,
        "mime": "image/gif",
    },
    "image/webp": {
        "ext": "webp",
        "vcodec": "libwebp",
        "acodec": None,
        "pix_fmt": None,
        "mime": "image/webp",
    },
    # Быстрый режим без перекодирования видеопотока.
    # Аудио при необходимости перекодируется в AAC для совместимости с MP4.
    # Fast mode without re-encoding the video stream.
    # Audio is re-encoded to AAC when needed for MP4 compatibility.
    "video/copy-mp4": {
        "ext": "mp4",
        "vcodec": "copy",
        "acodec": "aac",
        "pix_fmt": None,
        "mime": "video/mp4",
    },
}
META_EXTS = {"mp4", "mkv", "mov", "webm"}
_ENCODERS_CACHE = None
_VIDEO_INFO_CACHE = {}


async def _stop_proc(proc) -> None:
    """
    Guaranteed teardown: kill, then immediately wait for the exit.
    ---
    Гарантированное завершение: kill и сразу ожидание выхода процесса.
    """
    if proc is None:
        return
    try:
        proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        await proc.wait()
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] process wait failed: {e}")


def _run_coro_blocking(coro):
    """
    Completes a coroutine in a private loop. On Windows child processes
    require the proactor loop, so it is created explicitly there.
    ---
    Завершает корутину в собственном цикле. На Windows дочерним процессам
    нужен proactor-цикл, поэтому там он создаётся явно.
    """
    if os.name != "nt":
        return asyncio.run(coro)
    loop = asyncio.ProactorEventLoop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        asyncio.set_event_loop(None)
        loop.close()


def _run_coro_sync(coro):
    """
    Runs async code from synchronous helpers. A thread that already owns a
    running loop (HTTP handler) gets a private worker thread instead.
    ---
    Запускает async-код из синхронных хелперов. Поток с уже активным циклом
    (HTTP-хендлер) получает отдельный рабочий поток со своим циклом.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_coro_blocking(coro)
    box = {}

    def _worker():
        try:
            box["value"] = _run_coro_blocking(coro)
        except Exception as e:
            box["error"] = e

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    th.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


async def _ffmpeg_capture_async(cmd, timeout):
    """
    Runs ffmpeg and returns (returncode, stdout text, stderr text).
    ---
    Запускает ffmpeg и возвращает (код возврата, stdout, stderr) текстом.
    """
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(f"ffmpeg timeout after {timeout}s")
        return (
            proc.returncode,
            (out_b or b"").decode("utf-8", "ignore"),
            (err_b or b"").decode("utf-8", "ignore"),
        )
    finally:
        await _stop_proc(proc)


def _run_ffmpeg(cmd, timeout=None) -> None:
    """
    Synchronous ffmpeg run with -nostdin and a hard timeout.
    ---
    Синхронный запуск ffmpeg с -nostdin и жёстким таймаутом.
    """
    if timeout is None:
        timeout = MAX_FFMPEG_TIMEOUT
    cmd = list(cmd)
    if cmd and cmd[0] == FFMPEG_PATH:
        cmd = [FFMPEG_PATH, "-nostdin"] + cmd[1:]
    rc, _out, err = _run_coro_sync(_ffmpeg_capture_async(cmd, timeout))
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")


def _get_encoders():
    """
    Set of available ffmpeg video encoders (cached once per process).
    ---
    Множество доступных видеоэнкодеров ffmpeg (кэш на весь процесс).
    """
    global _ENCODERS_CACHE
    if _ENCODERS_CACHE is not None:
        return _ENCODERS_CACHE
    if not _ffmpeg_available():
        _ENCODERS_CACHE = set()
        return _ENCODERS_CACHE
    enc = set()
    try:
        rc, out, _err = _run_coro_sync(
            _ffmpeg_capture_async(
                [FFMPEG_PATH, "-nostdin", "-hide_banner", "-encoders"], 10
            )
        )
        if rc == 0:
            for m in re.finditer(r"^\s*V[\w.]{5}\s+([\w-]+)", out, re.M):
                enc.add(m.group(1))
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] encoder probe failed: {e}")
    _ENCODERS_CACHE = enc
    return enc


def _available_formats():
    """
    Combo list built from the encoders actually present in ffmpeg.
    ---
    Список форматов для combo по реально доступным энкодерам.
    """
    enc = _get_encoders()
    all_keys = list(FORMAT_PRESETS.keys())
    if not enc:
        return all_keys
    avail = []
    for k, f in FORMAT_PRESETS.items():
        if f["vcodec"] == "copy" or f["vcodec"] in enc:
            avail.append(k)
    if "video/h264-mp4" not in avail:
        avail.insert(0, "video/h264-mp4")
    if "video/copy-mp4" not in avail:
        avail.append("video/copy-mp4")
    return avail or all_keys


def _unwrap_workflow(obj):
    """
    Unwraps {"workflow": <graph>} into the pure graph.
    ---
    Разворачивает обёртку {"workflow": <graph>} в чистый граф.
    """
    if isinstance(obj, dict) and "workflow" in obj and "nodes" not in obj:
        return obj["workflow"]
    return obj


def _norm_subfolder(s) -> str:
    """
    Sanitizes a nested subfolder: no '..', no drive roots, no NUL.
    ---
    Санация вложенной подпапки: без '..', без корней дисков, без NUL.
    """
    if not s:
        return ""
    parts = []
    for p in str(s).replace("\\", "/").split("/"):
        p = p.strip()
        if not p or p in (".", "..") or ":" in p or "\x00" in p:
            continue
        parts.append(p)
    return "/".join(parts)


def _safe_prefix(name) -> str:
    """
    Filename prefix without directories: basename, no '..', no NUL.
    ---
    Префикс имени файла без каталогов: basename, без '..' и NUL.
    """
    base = os.path.basename(str(name or "").replace("\\", "/"))
    base = base.replace("..", "").replace("\x00", "").strip()
    return base or "AGSoft_Video"


def _contained_in(path, base) -> bool:
    """
    Realpath containment check inside a base directory.
    ---
    Проверка вхождения пути в базовую папку через realpath.
    """
    try:
        rb = os.path.realpath(base)
        return os.path.commonpath([os.path.realpath(path), rb]) == rb
    except Exception:
        return False


def _vcodec_args(f, crf, preset="veryfast"):
    """
    Video encoder arguments per codec family.
    ---
    Аргументы видеокодера для каждого семейства кодеков.
    """
    v = f.get("vcodec")
    if v == "copy":
        return ["-c:v", "copy"]
    args = ["-c:v", v]
    if f.get("pix_fmt"):
        args += ["-pix_fmt", f["pix_fmt"]]
    nvenc_preset_map = {
        "ultrafast": "p1",
        "superfast": "p1",
        "veryfast": "p2",
        "faster": "p3",
        "fast": "p4",
        "medium": "p5",
        "slow": "p6",
    }
    if v in ("libx264", "libx265"):
        args += ["-preset", preset, "-crf", str(crf)]
    elif v in ("libvpx-vp9",):
        args += ["-crf", str(crf), "-deadline", "realtime", "-cpu-used", "5"]
    elif v in ("libsvtav1",):
        args += ["-crf", str(crf), "-preset", "8"]
    elif v in ("h264_nvenc", "hevc_nvenc"):
        args += ["-rc", "vbr", "-cq", str(crf), "-preset", nvenc_preset_map.get(preset, "p4")]
    return args


def _audio_args(f):
    """
    Audio encoder arguments (None when the container holds no audio).
    ---
    Аргументы аудиокодера (None, если контейнер не держит звук).
    """
    a = f.get("acodec")
    if a is None:
        return None
    if a in ("pcm_s16le",):
        return ["-c:a", a]
    return ["-c:a", a, "-b:a", "192k"]


def _movflags_args(f):
    """
    faststart for MP4/MOV so browsers can start playback instantly.
    ---
    faststart для MP4/MOV, чтобы браузер начинал playback сразу.
    """
    if f.get("ext") in ("mp4", "mov"):
        return ["-movflags", "+faststart"]
    return []


def _extract_video_path(video_obj) -> str:
    """
    Extracts a file path from a VIDEO object via a fallback chain.
    ---
    Извлекает путь к файлу из VIDEO-объекта через цепочку fallback.
    """
    if video_obj is None:
        return ""
    try:
        if VideoFromFile is not None and isinstance(video_obj, VideoFromFile):
            path = (
                video_obj._VideoFromFile__file
                if hasattr(video_obj, "_VideoFromFile__file") else None
            )
            if path and isinstance(path, str) and os.path.exists(path):
                return os.path.abspath(path)
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] direct VIDEO path read failed: {e}")
    path_attrs = [
        "path",
        "_path",
        "filepath",
        "file_path",
        "source",
        "filename",
        "video_path",
        "_VideoFromFile__file",
    ]
    for attr in path_attrs:
        try:
            if hasattr(video_obj, attr):
                value = getattr(video_obj, attr)
                if isinstance(value, str) and os.path.exists(value):
                    return os.path.abspath(value)
        except Exception:
            continue
    try:
        if hasattr(video_obj, "get_path") and callable(video_obj.get_path):
            path = video_obj.get_path()
            if isinstance(path, str) and os.path.exists(path):
                return os.path.abspath(path)
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] get_path fallback failed: {e}")
    try:
        if hasattr(video_obj, "get_stream_source") and callable(video_obj.get_stream_source):
            source = video_obj.get_stream_source()
            if isinstance(source, str) and os.path.exists(source):
                return os.path.abspath(source)
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] stream source fallback failed: {e}")
    return ""


def _get_video_info(path):
    """
    Fast probe via ffmpeg -i, cached by (path, mtime, size).
    ---
    Быстрый probe через ffmpeg -i, кэш по (путь, mtime, размер).
    """
    try:
        key = (path, os.path.getmtime(path), os.path.getsize(path))
    except Exception:
        key = (path, 0, 0)
    cached = _VIDEO_INFO_CACHE.get(key)
    if cached is not None:
        return cached
    info = {
        "width": 0,
        "height": 0,
        "duration": 0.0,
        "codec": "",
        "has_audio": False,
        "audio_codec": "",
    }
    if _ffmpeg_available():
        try:
            _rc, _out, err = _run_coro_sync(
                _ffmpeg_capture_async(
                    [FFMPEG_PATH, "-nostdin", "-hide_banner", "-i", path],
                    PROBE_TIMEOUT,
                )
            )
            m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
            if m:
                info["duration"] = (
                    int(m.group(1)) * 3600 +
                    int(m.group(2)) * 60 +
                    float(m.group(3))
                )
            video_line = None
            for lm in re.finditer(r"Stream\s*#\d+:\d+[^\n]*Video:[^\n]*", err):
                if re.search(r"\d{2,5}x\d{2,5}", lm.group(0)):
                    video_line = lm.group(0)
                    break
            if video_line is None:
                lm = re.search(r"Stream\s*#\d+:\d+[^\n]*Video:[^\n]*", err)
                if lm:
                    video_line = lm.group(0)
            if video_line:
                cm = re.search(r"Video:\s*([^,\n]+)", video_line)
                if cm:
                    info["codec"] = cm.group(1).strip()
                gm = re.search(r"(\d{2,5})x(\d{2,5})", video_line)
                if gm:
                    info["width"] = int(gm.group(1))
                    info["height"] = int(gm.group(2))
            am = re.search(r"Stream\s*#\d+:\d+[^\n]*Audio:\s*([^,\n]+)", err)
            if am:
                info["has_audio"] = True
                info["audio_codec"] = am.group(1).strip()
        except Exception as e:
            logger.warning(f"[AGSoft Video Save] metadata probe failed: {e}")
    if len(_VIDEO_INFO_CACHE) > 128:
        _VIDEO_INFO_CACHE.clear()
    _VIDEO_INFO_CACHE[key] = info
    return info


def _probe_preview_info(path):
    """
    Info for the footer line under the preview: real resolution, duration,
    codec, audio, file size.
    ---
    Мета-данные для строки информации под превью: реальное разрешение,
    длительность, кодек, звук, размер файла.
    """
    info = {
        "width": 0,
        "height": 0,
        "duration": 0.0,
        "codec": "",
        "has_audio": False,
        "audio_codec": "",
        "size_bytes": 0,
    }
    if not path or not os.path.isfile(path):
        return info
    try:
        info["size_bytes"] = os.path.getsize(path)
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] size read failed: {e}")
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext in ("png", "gif", "webp", "jpg", "jpeg", "bmp"):
        try:
            with Image.open(path) as im:
                info["width"], info["height"] = im.size
            info["codec"] = ext
        except Exception as e:
            logger.warning(f"[AGSoft Video Save] image probe failed: {e}")
        return info
    info.update(_get_video_info(path))
    return info


async def _decode_frames_async(path, w, h, max_frames):
    """
    Reads rawvideo frames from the ffmpeg pipe, frame by frame.
    ---
    Читает rawvideo-кадры из pipe ffmpeg по одному кадру.
    """
    cmd = [
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-map", "0:v:0",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "-",
    ]
    proc = None
    frames = []
    step = w * h * 3
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        while max_frames <= 0 or len(frames) < max_frames:
            try:
                buf = await asyncio.wait_for(
                    proc.stdout.readexactly(step), MAX_FFMPEG_TIMEOUT
                )
            except asyncio.IncompleteReadError:
                break
            except asyncio.TimeoutError:
                logger.warning("[AGSoft Video Save] frame decode timed out.")
                break
            except (OSError, ValueError):
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3))
    finally:
        await _stop_proc(proc)
    return frames


def _video_to_tensor(path, max_frames=None):
    """
    Decodes a video file into an IMAGE tensor [N,H,W,3] (rgb24 pipe).
    DECODE only — no encoders are started. The frame count is clamped by
    both the frame cap and the float32 memory budget.
    ---
    Декодирует видеофайл в IMAGE-тензор [N,H,W,3] (rgb24 pipe).
    Только ДЕКОДИРОВАНИЕ — энкодеры не запускаются. Число кадров ограничено
    и лимитом кадров, и бюджетом памяти float32.
    """
    if max_frames is None:
        max_frames = MAX_TENSOR_FRAMES
    if not _ffmpeg_available() or not os.path.isfile(path):
        return None
    info = _get_video_info(path)
    w = int(info.get("width", 0) or 0)
    h = int(info.get("height", 0) or 0)
    if not w or not h:
        return None
    budget_frames = max(1, MAX_TENSOR_BYTES // (w * h * 3 * 4))
    if max_frames <= 0:
        max_frames = budget_frames
    elif max_frames > budget_frames:
        logger.warning(
            f"[AGSoft Video Save] video_frames limited to {budget_frames} frames "
            f"by the {MAX_TENSOR_BYTES // (1024 * 1024)} MiB memory budget."
        )
        max_frames = budget_frames
    try:
        frames = _run_coro_sync(_decode_frames_async(path, w, h, max_frames))
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] frame decode failed: {e}")
        return None
    if not frames:
        return None
    if len(frames) >= max_frames:
        logger.warning(f"[AGSoft Video Save] video_frames capped at {max_frames} frames.")
    arr = np.stack(frames)
    frames.clear()
    tensor = torch.from_numpy(arr).to(torch.float32)
    del arr
    tensor.div_(255.0)
    return tensor


def _result_video_tensor(images, from_images, preview, result_path):
    """
    Tensor of the finished video: if the video was built from the input
    frames — return them without decoding; otherwise decode the saved/temp
    preview file.
    ---
    Тензор готового видео: если видео собрано из входных кадров — отдаём их
    без декодинга; иначе декодируем готовый/временный файл превью.
    """
    if from_images and images is not None:
        return images
    p = ""
    if preview:
        p = preview.get("path") or preview.get("fullpath") or ""
    if not p:
        p = result_path or ""
    if p:
        t = _video_to_tensor(p)
        if t is not None:
            return t
    if images is not None:
        return images
    return torch.zeros((1, 8, 8, 3), dtype=torch.float32)


def _video_object_from_file(path):
    """
    VIDEO object from the finished/temp file: carries frames, audio track
    and fps WITHOUT re-encoding (direct reference to the file).
    None if there is no file or the new API is unavailable.
    ---
    VIDEO-объект из готового/временного файла: несёт кадры, звуковую
    дорожку и fps БЕЗ перекодирования (прямая ссылка на файл).
    None, если файла нет или новый API недоступен.
    """
    if VideoFromFile is None or not path or not os.path.isfile(path):
        return None
    ext = os.path.splitext(path)[1].lstrip(".").lower()
    if ext in ("png", "jpg", "jpeg", "bmp", "webp", "m4a", "wav", "mp3"):
        return None
    try:
        return VideoFromFile(path)
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] VIDEO object failed for {path}: {e}")
        return None


def _base_read_dirs():
    """
    Official ComfyUI directories allowed for reading/preview.
    ---
    Официальные папки ComfyUI, разрешённые для чтения/превью.
    """
    dirs = []
    for fn in (
        folder_paths.get_input_directory,
        folder_paths.get_output_directory,
        folder_paths.get_temp_directory,
    ):
        try:
            d = fn()
            if d:
                dirs.append(os.path.realpath(d))
        except Exception as e:
            logger.debug(f"[AGSoft Video Save] base dir unavailable: {e}")
    return dirs


def _read_path_allowed(path) -> bool:
    """
    Path check for read/preview: ONLY official ComfyUI dirs.
    ---
    Проверка пути для чтения/превью: ТОЛЬКО официальные папки ComfyUI.
    """
    p = os.path.realpath(path)
    for base in _base_read_dirs():
        if _contained_in(p, base):
            return True
    return False


def _path_allowed(path) -> bool:
    """
    Metadata embedding allowed only into output/temp.
    ---
    Разрешаем вшивку метаданных только в output/temp.
    """
    p = os.path.realpath(path)
    for base in (
        folder_paths.get_output_directory(),
        folder_paths.get_temp_directory(),
    ):
        if _contained_in(p, base):
            return True
    return False


def _cleanup_temp_previews(tmp_dir, max_age=86640) -> None:
    """
    Removes stale temporary no-op previews older than max_age.
    ---
    Удаляет старые временные no-op превью старше max_age.
    """
    try:
        now = time.time()
        for name in os.listdir(tmp_dir):
            if name.startswith("agsoft_preview_") and name.endswith(".mp4"):
                p = os.path.join(tmp_dir, name)
                try:
                    if os.path.isfile(p) and now - os.path.getmtime(p) > max_age:
                        os.remove(p)
                except Exception as e:
                    logger.debug(f"[AGSoft Video Save] temp preview cleanup: {e}")
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] temp dir scan failed: {e}")


async def _stream_file_range(request, path):
    """
    Manual Range-aware file serving (chunked read, no sendfile).
    ---
    Ручная отдача файла с Range (чанковое чтение, без sendfile).
    """
    if not os.path.isfile(path):
        return web.Response(status=404)
    if not _read_path_allowed(path):
        return web.Response(status=403)
    try:
        file_size = await asyncio.to_thread(os.path.getsize, path)
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] size read failed: {e}")
        return web.Response(status=500)
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = "application/octet-stream"
    if file_size == 0:
        return web.Response(status=200, content_type=mime)
    start = 0
    end = file_size - 1
    status = 200
    range_header = request.headers.get("Range")
    if range_header:
        m = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
        if m:
            first, last = m.group(1), m.group(2)
            if first == "" and last == "":
                pass
            elif first == "" and last != "":
                suffix = int(last)
                start = max(0, file_size - suffix)
                end = file_size - 1
                status = 206
            else:
                start = int(first)
                end = int(last) if last != "" else file_size - 1
                if start >= file_size or start > end:
                    return web.Response(
                        status=416,
                        headers={"Content-Range": f"bytes */{file_size}"}
                    )
                end = min(end, file_size - 1)
                status = 206
    count = end - start + 1
    resp = web.StreamResponse(status=status)
    resp.content_type = mime
    resp.headers["Accept-Ranges"] = "bytes"
    resp.headers["Content-Length"] = str(count)
    if status == 206:
        resp.headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"
    await resp.prepare(request)
    CHUNK = 1024 * 1024
    f = None
    try:
        f = await asyncio.to_thread(open, path, "rb")
        await asyncio.to_thread(f.seek, start)
        remaining = count
        while remaining > 0:
            chunk = await asyncio.to_thread(f.read, min(CHUNK, remaining))
            if not chunk:
                break
            await resp.write(chunk)
            remaining -= len(chunk)
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError) as e:
        logger.debug(f"[AGSoft Video Save] client stream ended: {e}")
    finally:
        if f is not None:
            try:
                await asyncio.to_thread(f.close)
            except Exception as e:
                logger.debug(f"[AGSoft Video Save] file close failed: {e}")
    try:
        await resp.write_eof()
    except Exception as e:
        logger.debug(f"[AGSoft Video Save] write_eof skipped: {e}")
    return resp


@PromptServer.instance.routes.get("/agsoft/stream_path")
async def agsoft_stream_path(request):
    """
    File serving by absolute path, ONLY from input/output/temp.
    ---
    Отдача файла по абсолютному пути ТОЛЬКО из input/output/temp.
    """
    path = request.query.get("path", "")
    if not path:
        return web.Response(status=400)
    path = os.path.realpath(path)
    if not _read_path_allowed(path):
        return web.Response(status=403)
    return await _stream_file_range(request, path)


@PromptServer.instance.routes.get("/agsoft/preview_path")
async def agsoft_preview_path(request):
    """
    Live transcode of a source file for the no-op preview.
    ---
    Живой транскод файла источника для no-op превью.
    """
    global _PREVIEW_ACTIVE
    path = request.query.get("path", "")
    if not path:
        return web.Response(status=400)
    path = os.path.realpath(path)
    if not os.path.isfile(path):
        return web.Response(status=404)
    if not _read_path_allowed(path):
        return web.Response(status=403)
    if not _ffmpeg_available():
        return web.Response(status=503, text="ffmpeg not available")
    if _PREVIEW_ACTIVE >= _PREVIEW_MAX:
        return web.Response(status=503, text="preview transcode busy")
    try:
        start = float(request.query.get("start", "0") or 0)
    except ValueError:
        start = 0.0
    if start < 0:
        start = 0.0
    cmd = [FFMPEG_PATH, "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start > 0:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", path, "-map", "0:v:0", "-map", "0:a:0?"]
    if start > 0:
        cmd += [
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
        ]
    else:
        cmd += ["-c:v", "copy"]
    cmd += [
        "-c:a", "aac",
        "-b:a", "128k",
        "-async", "1",
        "-f", "mp4",
        "-movflags", "frag_keyframe+empty_moov",
        "-",
    ]
    _PREVIEW_ACTIVE += 1
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        resp = web.StreamResponse(status=200)
        resp.content_type = "video/mp4"
        resp.headers["Accept-Ranges"] = "none"
        await resp.prepare(request)
        try:
            while True:
                chunk = await proc.stdout.read(256 * 1024)
                if not chunk:
                    break
                await resp.write(chunk)
        except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError) as e:
            logger.debug(f"[AGSoft Video Save] preview client ended: {e}")
        try:
            await resp.write_eof()
        except Exception as e:
            logger.debug(f"[AGSoft Video Save] preview write_eof skipped: {e}")
        return resp
    finally:
        await _stop_proc(proc)
        _PREVIEW_ACTIVE -= 1


def _convert_video_silent(src, out_file, fps, crf, f, preset) -> None:
    """
    Converts video without audio (stream copy when the codec allows it).
    ---
    Конвертация видео без звука (копирование потока, если кодек позволяет).
    """
    if f.get("vcodec") == "copy":
        cmd = [
            FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
            "-i", src,
            "-map", "0:v:0",
            "-an",
            "-c:v", "copy",
        ]
        cmd += _movflags_args(f)
        cmd.append(out_file)
        _run_ffmpeg(cmd)
        return
    cmd = [
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-map", "0:v:0",
    ]
    cmd += _vcodec_args(f, crf, preset)
    if fps:
        cmd += ["-r", str(fps)]
    cmd += _movflags_args(f)
    cmd.append(out_file)
    _run_ffmpeg(cmd)


def _convert_video_with_audio(src, audio_wav, out_file, fps, crf, f, preset) -> None:
    """
    Converts video + external audio in one pass.
    ---
    Конвертация видео + внешний звук за один проход.
    """
    a = _audio_args(f) or ["-c:a", "aac", "-b:a", "192k"]
    cmd = [
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-i", audio_wav,
        "-map", "0:v:0",
        "-map", "1:a:0",
    ]
    cmd += _vcodec_args(f, crf, preset)
    cmd += a
    if f.get("vcodec") != "copy" and fps:
        cmd += ["-r", str(fps)]
    cmd += ["-shortest"]
    cmd += _movflags_args(f)
    cmd.append(out_file)
    _run_ffmpeg(cmd)


def _convert_video_with_src_audio(src, out_file, fps, crf, f, preset) -> None:
    """
    Converts video keeping the source's own audio track, one pass.
    ---
    Конвертация видео со звуком исходника за один проход.
    """
    a = _audio_args(f) or ["-c:a", "aac", "-b:a", "192k"]
    cmd = [
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-map", "0:v:0",
        "-map", "0:a:0",
    ]
    cmd += _vcodec_args(f, crf, preset)
    cmd += a
    if f.get("vcodec") != "copy" and fps:
        cmd += ["-r", str(fps)]
    cmd += ["-shortest"]
    cmd += _movflags_args(f)
    cmd.append(out_file)
    _run_ffmpeg(cmd)


def _strip_audio_copy(src, out_file) -> None:
    """
    Fast audio-less copy of the video stream.
    ---
    Быстрая копия видеопотока без звука.
    """
    _run_ffmpeg([
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-map", "0:v:0",
        "-an",
        "-c:v", "copy",
        out_file,
    ])


def _remux_video_with_audio(src, audio_wav, out_file) -> None:
    """
    Fast remux (copy+AAC) for the no-op preview.
    ---
    Быстрый ремукс (copy+AAC) для no-op превью.
    """
    _run_ffmpeg([
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-i", audio_wav,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        out_file,
    ])


def _frames_pipe_supported(f) -> bool:
    """
    rawvideo pipe works for every encoder except GIF/WebP/copy.
    ---
    rawvideo pipe работает для всех энкодеров кроме GIF/WebP/copy.
    """
    return f.get("vcodec") not in ("gif", "libwebp", "copy")


def _save_frames_video_png(frames, out_file, fps, crf, f, preset, audio_wav=None) -> None:
    """
    Fallback for GIF/WebP through temporary PNG files.
    ---
    Fallback для GIF/WebP через временные PNG.
    """
    if not frames:
        raise ValueError("No frames to save")
    tmp_dir = tempfile.mkdtemp(prefix="agsoft_video_save_")
    try:
        for i, frame in enumerate(frames):
            frame.save(os.path.join(tmp_dir, f"frame_{i:06d}.png"), "PNG")
        cmd = [
            FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
            "-framerate", str(fps),
            "-i", os.path.join(tmp_dir, "frame_%06d.png"),
        ]
        if audio_wav:
            cmd += ["-i", audio_wav, "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
        else:
            cmd += ["-map", "0:v:0"]
        cmd += _vcodec_args(f, crf, preset)
        if audio_wav:
            cmd += _audio_args(f) or ["-c:a", "aac", "-b:a", "192k"]
        cmd += _movflags_args(f)
        cmd.append(out_file)
        _run_ffmpeg(cmd)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def _pipe_frames_async(cmd, frames, w, h, timeout):
    """
    Feeds rawvideo frames into ffmpeg stdin and collects the exit status.
    ---
    Подаёт rawvideo-кадры в stdin ffmpeg и собирает статус завершения.
    """
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            for frame in frames:
                if frame.size != (w, h):
                    frame = frame.resize((w, h))
                if frame.mode != "RGB":
                    frame = frame.convert("RGB")
                proc.stdin.write(frame.tobytes())
                await proc.stdin.drain()
            proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        try:
            _out, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(f"ffmpeg timeout after {timeout}s")
        return proc.returncode, (err or b"").decode("utf-8", "ignore")
    finally:
        await _stop_proc(proc)


def _save_frames_video_pipe(frames, out_file, fps, crf, f, preset, audio_wav=None) -> None:
    """
    Fast frame saving through a rawvideo pipe, no temporary PNGs.
    ---
    Быстрое сохранение кадров через rawvideo pipe без PNG.
    """
    if not frames:
        raise ValueError("No frames to save")
    if not _frames_pipe_supported(f):
        return _save_frames_video_png(frames, out_file, fps, crf, f, preset, audio_wav)
    w, h = frames[0].size
    cmd = [
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
    ]
    if audio_wav:
        cmd += ["-i", audio_wav, "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
    else:
        cmd += ["-map", "0:v:0"]
    cmd += _vcodec_args(f, crf, preset)
    if audio_wav:
        cmd += _audio_args(f) or ["-c:a", "aac", "-b:a", "192k"]
    cmd += _movflags_args(f)
    cmd.append(out_file)
    rc, err = _run_coro_sync(_pipe_frames_async(cmd, frames, w, h, MAX_FFMPEG_TIMEOUT))
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed: {err[-800:]}")


def _save_frames_video(frames, out_file, fps, crf, f, preset, audio_wav=None) -> None:
    """
    Universal entry point for frame sequences.
    ---
    Универсальный вход для последовательности кадров.
    """
    if _frames_pipe_supported(f):
        _save_frames_video_pipe(frames, out_file, fps, crf, f, preset, audio_wav)
    else:
        _save_frames_video_png(frames, out_file, fps, crf, f, preset, audio_wav)


def _extract_audio(src, out_file) -> None:
    """
    Extracts the source audio track into M4A.
    ---
    Извлекает звуковую дорожку исходника в M4A.
    """
    _run_ffmpeg([
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-map", "0:a:0",
        "-c:a", "aac",
        "-b:a", "192k",
        out_file,
    ])


def _encode_audio(wav, out_file) -> None:
    """
    Re-encodes WAV into M4A.
    ---
    Перекодирует WAV в M4A.
    """
    _run_ffmpeg([
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", wav,
        "-c:a", "aac",
        "-b:a", "192k",
        out_file,
    ])


def _extract_first_frame(src, out_png) -> None:
    """
    First video frame as PNG.
    ---
    Первый кадр видео в PNG.
    """
    _run_ffmpeg([
        FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-frames:v", "1",
        out_png,
    ])


def _save_audio_to_temp(audio) -> str:
    """
    Saves an AUDIO dict into a temporary WAV file.
    ---
    Сохраняет AUDIO-словарь во временный WAV.
    """
    wf = audio.get("waveform")
    sr = int(audio.get("sample_rate", 44100))
    arr = wf.cpu().numpy() if hasattr(wf, "cpu") else np.asarray(wf)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype("<i2").T
    tmp_dir = folder_paths.get_temp_directory()
    os.makedirs(tmp_dir, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix="agsoft_audio_", suffix=".wav", dir=tmp_dir)
    os.close(fd)
    with wave.open(path, "wb") as w:
        w.setnchannels(pcm.shape[1] if pcm.ndim == 2 else 1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return os.path.abspath(path)


def _make_png_text_chunk(keyword, text) -> bytes:
    """
    Builds a PNG tEXt chunk.
    ---
    Собирает PNG tEXt-чанк.
    """
    body = keyword.encode("latin-1") + b"\x00" + text.encode("latin-1")
    crc = zlib.crc32(b"tEXt" + body) & 0xFFFFFFFF
    return struct.pack(">I", len(body)) + b"tEXt" + body + struct.pack(">I", crc)


def _embed_png_metadata(png_path, prompt, extra_pnginfo) -> None:
    """
    Embeds workflow/prompt into PNG tEXt chunks right after IHDR.
    ---
    Вшивает workflow/prompt в PNG tEXt-чанки сразу после IHDR.
    """
    try:
        workflow_json = None
        if extra_pnginfo is not None:
            workflow_json = json.dumps(_unwrap_workflow(extra_pnginfo), ensure_ascii=True)
        prompt_json = None
        if prompt is not None:
            prompt_json = json.dumps(prompt, ensure_ascii=True)
        with open(png_path, "rb") as fh:
            data = fh.read()
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            logger.warning(f"Not a PNG, skip metadata embed: {png_path}")
            return
        pos = 8
        out = [data[:8]]
        inserted = False
        while pos + 8 <= len(data):
            length = struct.unpack(">I", data[pos:pos + 4])[0]
            ctype = data[pos + 4:pos + 8]
            chunk_end = pos + 12 + length
            if chunk_end > len(data):
                out.append(data[pos:])
                break
            chunk = data[pos:chunk_end]
            if ctype == b"tEXt":
                body = data[pos + 8:pos + 8 + length]
                sep = body.find(b"\x00")
                kw = body[:sep] if sep != -1 else body
                if kw in (b"workflow", b"prompt"):
                    pos = chunk_end
                    continue
            out.append(chunk)
            if ctype == b"IHDR" and not inserted:
                if workflow_json is not None:
                    out.append(_make_png_text_chunk("workflow", workflow_json))
                if prompt_json is not None:
                    out.append(_make_png_text_chunk("prompt", prompt_json))
                inserted = True
            pos = chunk_end
        if not inserted:
            logger.warning(f"No IHDR found, skip metadata embed: {png_path}")
            return
        with open(png_path, "wb") as fh:
            fh.write(b"".join(out))
        logger.info(
            f"Embedded workflow metadata into PNG: {png_path} "
            f"(workflow={len(workflow_json or '')} bytes)"
        )
    except Exception as e:
        logger.warning(f"PNG metadata embed failed for {png_path}: {e}")


def _ffmeta_escape(s: str) -> str:
    """
    Escapes ffmetadata special characters.
    ---
    Экранирует спецсимволы ffmetadata.
    """
    return (
        s.replace("\\", "\\\\")
        .replace("=", "\\=")
        .replace(";", "\\;")
        .replace("#", "\\#")
        .replace("\n", "\\\n")
    )


def _copy_with_metadata(src, out_file, meta_dict) -> None:
    """
    Fast COPY of the file with metadata embedded: -c copy remux without
    re-encoding (no encoders are started).
    ---
    Быстрая КОПИЯ файла с вшивкой метаданных: ремукс -c copy без
    перекодирования (энкодеры не запускаются).
    """
    ext = os.path.splitext(out_file)[1].lstrip(".").lower()
    fd, meta_path = tempfile.mkstemp(prefix="agsoft_meta_", suffix=".ffmeta")
    os.close(fd)
    try:
        raw = json.dumps(meta_dict, ensure_ascii=False)
        with open(meta_path, "w", encoding="utf-8") as fh:
            fh.write(";FFMETADATA1\n")
            fh.write("comment=" + _ffmeta_escape(raw) + "\n")
        cmd = [
            FFMPEG_PATH, "-y", "-hide_banner", "-loglevel", "error",
            "-i", src,
            "-i", meta_path,
            "-map", "0",
            "-c", "copy",
            "-map_metadata", "1",
        ]
        if ext in ("mp4", "mov"):
            cmd += ["-movflags", "use_metadata_tags+faststart"]
        cmd += [out_file]
        _run_ffmpeg(cmd)
        logger.info(f"Embedded workflow metadata: {out_file} ({len(raw)} bytes)")
    finally:
        try:
            if os.path.exists(meta_path):
                os.remove(meta_path)
        except Exception as e:
            logger.debug(f"[AGSoft Video Save] ffmeta cleanup failed: {e}")


def _embed_metadata(video_file, meta_dict) -> None:
    """
    Embeds metadata into video via ffmetadata remux (in-place).
    ---
    Вшивает метаданные в видео через ffmetadata remux (in-place).
    """
    ext = os.path.splitext(video_file)[1].lstrip(".").lower()
    fd, tmp_out = tempfile.mkstemp(
        prefix="agsoft_meta_",
        suffix=f".{ext}",
        dir=os.path.dirname(os.path.abspath(video_file)),
    )
    os.close(fd)
    try:
        _copy_with_metadata(video_file, tmp_out, meta_dict)
        os.replace(tmp_out, video_file)
    finally:
        try:
            if os.path.exists(tmp_out):
                os.remove(tmp_out)
        except Exception as e:
            logger.debug(f"[AGSoft Video Save] remux temp cleanup failed: {e}")


def _unescape_ffmetadata(s: str) -> str:
    """
    Reverses ffmetadata escaping.
    ---
    Снимает экранирование ffmetadata.
    """
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == "\\" and i + 1 < n:
            nxt = s[i + 1]
            out.append("\n" if nxt == "n" else nxt)
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _parse_ffmetadata_comment(text):
    """
    Reads the workflow JSON from an ffmetadata comment line.
    ---
    Читает JSON воркфлоу из строки comment в ffmetadata.
    """
    m = re.search(r"^comment=(.+)$", text, re.M)
    if not m:
        return None
    try:
        data = json.loads(_unescape_ffmetadata(m.group(1)))
    except Exception:
        return None
    if isinstance(data, dict):
        return _unwrap_workflow(data.get("workflow"))
    return None


def _comment_to_workflow(raw):
    """
    Parses a raw comment string into the pure workflow graph.
    ---
    Разбирает сырую строку comment в чистый граф воркфлоу.
    """
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except Exception:
        return None
    if isinstance(data, dict):
        return _unwrap_workflow(data.get("workflow"))
    return _unwrap_workflow(data)


def _iter_boxes(buf, start, end):
    """
    Iterates MP4 boxes inside a buffer range.
    ---
    Перебирает MP4-боксы в диапазоне буфера.
    """
    p = start
    while p + 8 <= end:
        n = struct.unpack(">I", buf[p:p + 4])[0]
        t = buf[p + 4:p + 8]
        if n < 8:
            break
        yield t, p + 8, min(p + n, end)
        p += n


def _parse_data_box(item):
    """
    Extracts the string payload of an MP4 data box.
    ---
    Извлекает строковое содержимое MP4 data-бокса.
    """
    q = 0
    while q + 8 <= len(item):
        n = struct.unpack(">I", item[q:q + 4])[0]
        if n < 8 or q + n > len(item):
            break
        if item[q + 4:q + 8] == b"data":
            return item[q + 16:q + n].decode("utf-8", "ignore")
        q += n
    return None


def _extract_mp4_comment(path):
    """
    Native MP4/MOV comment parser (moov/udta/meta/keys/ilst).
    ---
    Нативный парсер MP4/MOV comment (moov/udta/meta/keys/ilst).
    """
    with open(path, "rb") as f:
        f.seek(0, 2)
        total = f.tell()
        f.seek(0)
        moov = None
        while f.tell() + 8 <= total:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            n = struct.unpack(">I", hdr[:4])[0]
            t = hdr[4:8]
            h = 8
            if n == 1:
                n = struct.unpack(">Q", f.read(8))[0]
                h = 16
            elif n == 0:
                n = total - (f.tell() - 8)
            if n < h:
                break
            if t == b"moov":
                moov = f.read(n - h)
                break
            f.seek(n - h, 1)
        if not moov:
            return None
        udta = None
        for t, s, e in _iter_boxes(moov, 0, len(moov)):
            if t == b"udta":
                udta = moov[s:e]
                break
        if not udta:
            return None
        keys, ilst = {}, None
        for t, s, e in _iter_boxes(udta, 0, len(udta)):
            if t != b"meta":
                continue
            body = udta[s + 4:e]
            for t2, s2, e2 in _iter_boxes(body, 0, len(body)):
                if t2 == b"keys":
                    cnt = struct.unpack(">I", body[s2 + 4:s2 + 8])[0]
                    p = s2 + 8
                    for _ in range(1, cnt + 1):
                        if p + 8 > e2:
                            break
                        n = struct.unpack(">I", body[p:p + 4])[0]
                        if n < 8 or p + n > e2:
                            break
                        if body[p + 4:p + 8] == b"key ":
                            keys[len(keys) + 1] = body[p + 12:p + n].decode("utf-8", "ignore")
                        p += n
                elif t2 == b"ilst":
                    ilst = body[s2:e2]
        if ilst is None:
            for t, s, e in _iter_boxes(udta, 0, len(udta)):
                if t == b"\xa9cmt":
                    return _parse_data_box(udta[s:e])
            return None
        p = 0
        end = len(ilst)
        while p + 8 <= end:
            n = struct.unpack(">I", ilst[p:p + 4])[0]
            idx = struct.unpack(">I", ilst[p + 4:p + 8])[0]
            if n < 8 or p + n > end:
                break
            if keys.get(idx) == "comment":
                return _parse_data_box(ilst[p + 8:p + n])
            p += n
        return None


def _extract_mkv_comment(path):
    """
    Native EBML/MKV/WebM comment parser (Tags/Tag/SimpleTag).
    ---
    Нативный парсер EBML/MKV/WebM comment (Tags/Tag/SimpleTag).
    """
    SEG, TAGS, TAG, SIMPLE, NAME, STR = (
        0x18538067,
        0x125456A4,
        0x7373,
        0x67C8,
        0x45A3,
        0x4487,
    )
    with open(path, "rb") as f:
        f.seek(0, 2)
        limit = f.tell()
        f.seek(0)

        def read_hdr():
            b = f.read(1)
            if not b:
                return None, None
            b0 = b[0]
            il = next((l for l in range(1, 9) if b0 & (0x80 >> (l - 1))), 0)
            if not il:
                return None, None
            eid = b0
            for _ in range(il - 1):
                nb = f.read(1)
                if not nb:
                    return None, None
                eid = (eid << 8) | nb[0]
            sb = f.read(1)
            if not sb:
                return None, None
            s0 = sb[0]
            sl = next((l for l in range(1, 9) if s0 & (0x80 >> (l - 1))), 0)
            if not sl:
                return None, None
            size = s0 & (0xFF >> sl)
            for _ in range(sl - 1):
                nb = f.read(1)
                if not nb:
                    return None, None
                size = (size << 8) | nb[0]
            return eid, size

        def scan(bound):
            name = None
            while f.tell() < bound:
                eid, size = read_hdr()
                if eid is None:
                    return None
                nxt = f.tell() + size
                if nxt > bound:
                    if eid in (SEG, TAGS, TAG, SIMPLE):
                        r = scan(bound)
                        if r:
                            return r
                        f.seek(bound)
                        return None
                    return None
                if eid == NAME:
                    name = f.read(size).decode("utf-8", "ignore")
                    continue
                if eid == STR:
                    val = f.read(size).decode("utf-8", "ignore")
                    if name == "comment":
                        return val
                    continue
                if eid in (SEG, TAGS, TAG, SIMPLE):
                    r = scan(nxt)
                    if r:
                        return r
                f.seek(nxt)
            return None

        return scan(limit)


def _extract_workflow_sync(tmp, ext):
    """
    Synchronous workflow extraction: native parsers first, ffmpeg fallback.
    ---
    Синхронное извлечение воркфлоу: сначала нативные парсеры, потом ffmpeg.
    """
    workflow = None
    try:
        if ext in ("mp4", "mov", "m4v"):
            workflow = _comment_to_workflow(_extract_mp4_comment(tmp))
        elif ext in ("mkv", "webm"):
            workflow = _comment_to_workflow(_extract_mkv_comment(tmp))
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] native meta parse failed: {e}")
    if workflow is None and _ffmpeg_available():
        try:
            _rc, out, _err = _run_coro_sync(
                _ffmpeg_capture_async(
                    [
                        FFMPEG_PATH,
                        "-nostdin",
                        "-hide_banner",
                        "-i",
                        tmp,
                        "-f",
                        "ffmetadata",
                        "-",
                    ],
                    30,
                )
            )
            workflow = _parse_ffmetadata_comment(out)
        except Exception as e:
            logger.warning(f"[AGSoft Video Save] ffmpeg meta fallback failed: {e}")
    return workflow


def _is_loopback(request) -> bool:
    """
    True for local callers: mutating routes serve only the local UI.
    ---
    True для локальных вызовов: мутирующие роуты обслуживают только локальный UI.
    """
    remote = request.remote or ""
    return remote in ("127.0.0.1", "::1") or remote.startswith("127.")


@PromptServer.instance.routes.post("/agsoft/embed_workflow")
async def agsoft_embed_workflow(request):
    """
    JS endpoint for embedding the workflow into a saved file.
    ---
    JS endpoint для вшивки воркфлоу в сохранённый файл.
    """
    if not _is_loopback(request):
        return web.json_response({"ok": False, "error": "local only"})
    try:
        data = await request.json()
        path = data.get("path") or ""
        workflow = _unwrap_workflow(data.get("workflow"))
        prompt = data.get("prompt")
        if not path or not os.path.isfile(path):
            return web.json_response({"ok": False, "error": "file not found"})
        if not _path_allowed(path):
            return web.json_response({"ok": False, "error": "path not allowed"})
        ext = os.path.splitext(path)[1].lstrip(".").lower()
        if ext == "png":
            if workflow is None and prompt is None:
                return web.json_response({"ok": True})
            await asyncio.to_thread(_embed_png_metadata, path, prompt, workflow)
        elif ext in META_EXTS:
            meta = {}
            if prompt is not None:
                meta["prompt"] = prompt
            if workflow is not None:
                meta["workflow"] = workflow
            if meta:
                await asyncio.to_thread(_embed_metadata, path, meta)
        else:
            return web.json_response({"ok": False, "error": f"unsupported format: {ext}"})
        return web.json_response({"ok": True})
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] embed_workflow failed: {e}")
        return web.json_response({"ok": False, "error": str(e)})


@PromptServer.instance.routes.post("/agsoft/extract_workflow")
async def agsoft_extract_workflow(request):
    """
    JS endpoint restoring the workflow from a dropped video (streaming upload).
    ---
    JS endpoint восстановления воркфлоу из перетащенного видео (streaming upload).
    """
    tmp = None
    try:
        reader = await request.multipart()
        if reader is None:
            return web.json_response({"workflow": None})
        field = None
        f = await reader.next()
        while f is not None:
            if f.name == "file":
                field = f
                break
            f = await reader.next()
        if field is None:
            return web.json_response({"workflow": None})
        suffix = os.path.splitext(field.filename or "")[1] or ".mp4"
        fd, tmp = tempfile.mkstemp(prefix="agsoft_drop_", suffix=suffix)
        os.close(fd)
        written = 0
        too_large = False
        out = await asyncio.to_thread(open, tmp, "wb")
        try:
            while True:
                chunk = await field.read_chunk(1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > DROP_MAX_BYTES:
                    too_large = True
                    break
                await asyncio.to_thread(out.write, chunk)
        finally:
            try:
                await asyncio.to_thread(out.close)
            except Exception as e:
                logger.debug(f"[AGSoft Video Save] drop file close failed: {e}")
        if too_large:
            return web.json_response({"workflow": None, "error": "file too large"})
        ext = os.path.splitext(field.filename or "")[1].lstrip(".").lower()
        workflow = await asyncio.to_thread(_extract_workflow_sync, tmp, ext)
        return web.json_response({"workflow": workflow})
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] extract_workflow failed: {e}")
        return web.json_response({"workflow": None})
    finally:
        if tmp is not None:
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except Exception as e:
                logger.debug(f"[AGSoft Video Save] drop temp cleanup failed: {e}")


# ------------------------------------------------------------------------------
# ENDPOINT: /agsoft/video_save_now — кнопки над превью сохраняют текущий
# (temp или сохранённый) файл в output БЕЗ перекодирования: обычное копирование
# или быстрый ремукс -c copy с метаданными. Воркфлоу приходит ИЗ БРАУЗЕРА.
# ENDPOINT: /agsoft/video_save_now — the buttons over the preview save the
# current (temp or saved) file into output WITHOUT re-encoding: plain copy or
# a fast -c copy remux with metadata. The workflow comes FROM THE BROWSER.
# ------------------------------------------------------------------------------
@PromptServer.instance.routes.post("/agsoft/video_save_now")
async def agsoft_video_save_now(request):
    if not _is_loopback(request):
        return web.json_response({"ok": False, "error": "local only"})
    try:
        data = await request.json()
        src = data.get("path", "") or ""
        filename = os.path.basename(data.get("filename", "") or "")
        ftype = data.get("type", "") or "temp"
        fsub = _norm_subfolder(data.get("subfolder", "") or "")
        if not src and filename:
            bases = {
                "temp": folder_paths.get_temp_directory(),
                "output": folder_paths.get_output_directory(),
                "input": folder_paths.get_input_directory(),
            }
            base = bases.get(ftype, folder_paths.get_temp_directory())
            src = os.path.join(base, fsub, filename)
        src = os.path.realpath(src)
        if not os.path.isfile(src):
            return web.json_response({"ok": False, "error": "file missing"})
        if not _read_path_allowed(src):
            return web.json_response({"ok": False, "error": "path not allowed"})
        if os.path.getsize(src) <= 0:
            return web.json_response({"ok": False, "error": "empty file"})
        params = data.get("params", {}) or {}
        prefix = _safe_prefix(params.get("filename_prefix", "AGSoft_Video"))
        sub = _norm_subfolder(params.get("subfolder", ""))
        out_base = folder_paths.get_output_directory()
        target_dir = os.path.join(out_base, sub) if sub else out_base
        if not _contained_in(target_dir, out_base):
            return web.json_response({"ok": False, "error": "path not allowed"})
        with_meta = bool(data.get("embed_metadata"))
        workflow = _unwrap_workflow(data.get("workflow")) if with_meta else None
        prompt = data.get("prompt") if with_meta else None

        def _do_save():
            os.makedirs(target_dir, exist_ok=True)
            ext = os.path.splitext(src)[1].lstrip(".").lower()
            if ext == "png":
                with open(src, "rb") as fh:
                    if fh.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ValueError("source is not a valid PNG")
            dst = os.path.join(
                target_dir,
                f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.{ext}",
            )
            meta = {}
            if prompt is not None:
                meta["prompt"] = prompt
            if workflow is not None:
                meta["workflow"] = workflow
            if with_meta and meta:
                if ext == "png":
                    shutil.copyfile(src, dst)
                    _embed_png_metadata(dst, prompt, workflow)
                elif ext in META_EXTS:
                    # Ремукс -c copy: метаданные вшиты, перекодирования НЕТ.
                    # -c copy remux: metadata embedded, NO re-encoding.
                    _copy_with_metadata(src, dst, meta)
                else:
                    shutil.copyfile(src, dst)
            else:
                shutil.copyfile(src, dst)
            return dst

        dst = await asyncio.to_thread(_do_save)
        info = await asyncio.to_thread(_probe_preview_info, dst)
        return web.json_response({
            "ok": True,
            "saved_path": dst,
            "filename": os.path.basename(dst),
            "directory": os.path.dirname(dst),
            "info": info,
        })
    except Exception as e:
        logger.warning(f"[AGSoft Video Save] video_save_now failed: {e}")
        return web.json_response({"ok": False, "error": str(e)})


class AGSoftVideoSave:
    """
    🎬 AGSoft Video Save: save/convert video with optional audio, M4A and PNG.
    ---
    🎬 AGSoft Video Save: сохранение/конвертация видео со звуком, M4A и PNG.
    """

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "AGSoft_Video",
                        "tooltip": (
                            "Prefix for the output filename. A timestamp is added automatically.\n"
                            "---\n"
                            "Префикс имени файла. Временная метка добавляется автоматически."
                        ),
                    },
                ),
                "subfolder": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Subfolder inside the output (or temp) directory. Nested paths are allowed: "
                            "'MiniMax' or 'MiniMax/2026'. '..' and unsafe segments are sanitized.\n"
                            "Example: MiniMax -> output/MiniMax/AGSoft_Video_<timestamp>.mp4\n"
                            "---\n"
                            "Подпапка внутри папки output (или temp). Разрешена вложенность: "
                            "'MiniMax' или 'MiniMax/2026'. '..' и небезопасные сегменты санациируются.\n"
                            "Пример: MiniMax -> output/MiniMax/AGSoft_Video_<timestamp>.mp4"
                        ),
                    },
                ),
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Optional: absolute path to a video file to convert.\n"
                            "---\n"
                            "Опционально: абсолютный путь к видеофайлу для конвертации."
                        ),
                    },
                ),
                "frame_rate": (
                    "FLOAT",
                    {
                        "default": 24.0,
                        "min": 1.0,
                        "max": 120.0,
                        "step": 0.1,
                        "tooltip": (
                            "Frames per second for the output video.\n"
                            "---\n"
                            "Кадров в секунду для выходного видео."
                        ),
                    },
                ),
                "format": (
                    _available_formats(),
                    {
                        "default": "video/h264-mp4",
                        "tooltip": (
                            "Output format / codec. The list shows only encoders available in your ffmpeg build.\n"
                            "video/copy-mp4 copies the video stream without re-encoding when possible.\n"
                            "---\n"
                            "Формат / кодек выхода. В списке показываются только энкодеры, доступные в вашей сборке ffmpeg.\n"
                            "video/copy-mp4 копирует видеопоток без перекодирования, если это возможно."
                        ),
                    },
                ),
                "preset": (
                    [
                        "ultrafast",
                        "superfast",
                        "veryfast",
                        "faster",
                        "fast",
                        "medium",
                        "slow",
                    ],
                    {
                        "default": "veryfast",
                        "tooltip": (
                            "Encoding speed / quality preset for CPU encoders. "
                            "Faster presets encode quicker but may produce larger files.\n"
                            "---\n"
                            "Пресет скорости / качества для CPU-энкодеров. "
                            "Быстрые пресеты кодируют быстрее, но файл может получиться больше."
                        ),
                    },
                ),
                "crf": (
                    "INT",
                    {
                        "default": 19,
                        "min": 0,
                        "max": 51,
                        "step": 1,
                        "tooltip": (
                            "Constant Rate Factor: 0 = lossless, 51 = worst. "
                            "Ignored for GIF/WebP/FFV1/ProRes/copy modes.\n"
                            "---\n"
                            "Constant Rate Factor: 0 = без потерь, 51 = худшее качество. "
                            "Игнорируется для GIF/WebP/FFV1/ProRes/copy-режимов."
                        ),
                    },
                ),
                "save_video": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Save video WITHOUT audio. All save options off = no-op with preview "
                            "(nothing saved, no error).\n"
                            "---\n"
                            "Сохранить видео БЕЗ звука. Все опции выключены = no-op с превью "
                            "(ничего не сохраняется, без ошибки)."
                        ),
                    },
                ),
                "save_video_with_audio": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Save video WITH audio. Audio is taken from the audio input if connected, "
                            "otherwise from the source video's own audio track.\n"
                            "---\n"
                            "Сохранить видео СО звуком. Звук берётся со входа audio, если он подключён, "
                            "иначе — из звуковой дорожки самого исходного видео."
                        ),
                    },
                ),
                "save_audio": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "Save the audio track as a SEPARATE M4A file.\n"
                            "---\n"
                            "Сохранить звуковую дорожку ОТДЕЛЬНЫМ файлом M4A."
                        ),
                    },
                ),
                "save_image": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Save the first frame as a PNG image. With save_metadata enabled the PNG also "
                            "carries the workflow (tEXt chunk after IHDR) and opens it on drag & drop.\n"
                            "---\n"
                            "Сохранить первый кадр как PNG. При включённом save_metadata в PNG вшивается "
                            "воркфлоу (tEXt-чанк после IHDR), и он открывается перетаскиванием."
                        ),
                    },
                ),
                "save_metadata": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "Embed the workflow (PURE graph, no wrapper) into the saved file's metadata. "
                            "Dragging the saved PNG onto the canvas opens it natively; dragging the saved "
                            "video opens it via this extension.\n"
                            "---\n"
                            "Вшить воркфлоу (ЧИСТЫЙ граф, без обёртки) в метаданные сохранённого файла. "
                            "Перетаскивание сохранённого PNG на канвас открывает его штатно; "
                            "сохранённого видео — через это расширение."
                        ),
                    },
                ),
                "save_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": (
                            "True = save to the output folder; False = save to temp (preview only, "
                            "no clutter in output).\n"
                            "---\n"
                            "True = сохранять в папку output; False = во временную папку (только превью, "
                            "без мусора в output)."
                        ),
                    },
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {
                        "tooltip": (
                            "Frame sequence to save as video. Used when no video / video_path inputs "
                            "are connected. Passed through to the 'images' output.\n"
                            "---\n"
                            "Последовательность кадров для сохранения. Используется, когда не подключены "
                            "входы video / video_path. Прокидывается на выход 'images'."
                        ),
                    },
                ),
                "video": (
                    IO.VIDEO,
                    {
                        "tooltip": (
                            "Optional: VIDEO object to convert (highest priority). Its own audio track is "
                            "used when the audio input is not connected.\n"
                            "---\n"
                            "Опционально: объект VIDEO для конвертации (наивысший приоритет). Его собственная "
                            "звуковая дорожка используется, когда вход audio не подключён."
                        ),
                    },
                ),
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": (
                            "Optional: AUDIO to mux into the video / save as M4A. Highest priority over the "
                            "source video's own audio track. Also muxed into the no-op preview so you HEAR "
                            "the result before saving. Passed through to the 'audio' output.\n"
                            "---\n"
                            "Опционально: AUDIO для подмешивания в видео / сохранения в M4A. Наивысший приоритет "
                            "перед собственной дорожкой исходного видео. Также подмешивается в no-op превью — "
                            "результат СЛЫШНО до сохранения. Прокидывается на выход 'audio'."
                        ),
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("STRING", IO.VIDEO, "AUDIO", "IMAGE", "IMAGE")
    RETURN_NAMES = ("video_path", "video", "audio", "video_frames", "images")
    OUTPUT_TOOLTIPS = (
        "Path of the saved video (empty in no-op mode).\n"
        "---\n"
        "Путь сохранённого видео (пусто в no-op режиме).",
        "VIDEO object of the finished/temp video: frames + audio track + fps in ONE object (direct "
        "reference to the file, no encoding). Feed it into any VIDEO input. None if there is no video file.\n"
        "---\n"
        "VIDEO-объект готового/временного видео: кадры + звуковая дорожка + fps в ОДНОМ объекте (прямая "
        "ссылка на файл, без энкодинга). Подаётся в любой VIDEO-вход. None, если видеофайла нет.",
        "Passthrough of the audio input (None if not connected).\n"
        "---\n"
        "Сквозной проход входа audio (None, если не подключён).",
        "IMAGE tensor of the finished video (FRAMES ONLY, no audio): temp preview or saved file decoded; "
        "source frames tensor when the video was built from images (no decoding).\n"
        "---\n"
        "IMAGE-тензор готового видео (ТОЛЬКО кадры, без звука): декод temp-превью или сохранённого файла; "
        "тензор кадров источника, если видео собрано из images (без декодинга).",
        "Passthrough of the images input (None if not connected).\n"
        "---\n"
        "Сквозной проход входа images (None, если не подключён).",
    )
    FUNCTION = "save_video"
    CATEGORY = "AGSoft/Video"
    OUTPUT_NODE = True
    WEB_DIRECTORY = "./web"
    DESCRIPTION = (
        "🎬 AGSoft Video Save.\n"
        "Saves video from frames or converts an existing video; saves only what is enabled "
        "(video, video+audio, audio M4A, first frame PNG).\n"
        "All options off = no-op preview with audio, nothing is written to output.\n"
        "Buttons over the preview save the current video to output without re-encoding "
        "(with or without workflow metadata); the footer line shows real W×H, fps, duration, codec, audio, size.\n"
        "Outputs: video_path, video (VIDEO object with audio+fps), audio, video_frames, images (passthrough). "
        "Settings widgets collapse under the arrow button.\n"
        "---\n"
        "🎬 AGSoft Video Save.\n"
        "Сохраняет видео из кадров или конвертирует существующее; сохраняет только включённое "
        "(видео, видео+звук, звук M4A, первый кадр PNG).\n"
        "Все опции выключены = no-op превью со звуком, в output ничего не пишется.\n"
        "Кнопки над превью сохраняют текущее видео в output без перекодирования "
        "(с метаданными воркфлоу или без); строка под превью показывает реальные W×H, fps, длительность, кодек, звук, размер.\n"
        "Выходы: video_path, video (VIDEO-объект со звуком и fps), audio, video_frames, images (сквозные). "
        "Виджеты настроек сворачиваются кнопкой-стрелкой."
    )

    def save_video(
        self,
        filename_prefix: str,
        subfolder: str,
        video_path: str,
        frame_rate: float,
        format: str,
        preset: str,
        crf: int,
        save_video: bool,
        save_video_with_audio: bool,
        save_audio: bool,
        save_image: bool,
        save_metadata: bool,
        save_output: bool,
        images: Optional[Any] = None,
        video: Optional[Any] = None,
        audio: Optional[Any] = None,
        prompt: Optional[Any] = None,
        extra_pnginfo: Optional[Any] = None,
    ) -> dict:
        audio_wav = None
        try:
            # ------------------------------------------------------------------
            # NO-OP preview
            # ------------------------------------------------------------------
            if not (save_video or save_video_with_audio or save_audio or save_image):
                logger.info("[AGSoft Video Save] All save options disabled — no-op preview.")
                if audio is not None:
                    audio_wav = _save_audio_to_temp(audio)
                src_preview = None
                if video is not None:
                    src_preview = _extract_video_path(video) or None
                if src_preview is None and video_path and os.path.exists(video_path):
                    cand = os.path.realpath(video_path)
                    if _read_path_allowed(cand):
                        src_preview = cand
                preview = None
                tmp_dir = folder_paths.get_temp_directory()
                os.makedirs(tmp_dir, exist_ok=True)
                _cleanup_temp_previews(tmp_dir)
                tmp_file = os.path.join(
                    tmp_dir,
                    f"agsoft_preview_{time.strftime('%Y%m%d_%H%M%S')}.mp4",
                )
                tensor_from_images = False
                try:
                    if src_preview:
                        if audio_wav is not None:
                            try:
                                _remux_video_with_audio(src_preview, audio_wav, tmp_file)
                                preview = {
                                    "kind": "file",
                                    "filename": os.path.basename(tmp_file),
                                    "subfolder": "",
                                    "type": "temp",
                                    "format": "video/mp4",
                                    "fullpath": tmp_file,
                                    "noop": True,
                                    "workflow_embedded": False,
                                    "supports_workflow": False,
                                }
                            except Exception as e:
                                logger.warning(f"[AGSoft Video Save] no-op remux failed: {e}")
                                preview = None
                        if preview is None:
                            ext = os.path.splitext(src_preview)[1].lstrip(".").lower()
                            preview = {
                                "kind": "path",
                                "path": src_preview,
                                "ext": ext,
                                "filename": os.path.basename(src_preview),
                                "subfolder": "",
                                "type": "path",
                                "format": "",
                                "fullpath": src_preview,
                                "noop": True,
                                "workflow_embedded": False,
                                "supports_workflow": False,
                            }
                    elif images is not None and len(images) > 0:
                        tensor_from_images = True
                        frames = []
                        for img_tensor in images:
                            arr = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
                            frames.append(Image.fromarray(arr, "RGB"))
                        _save_frames_video(
                            frames,
                            tmp_file,
                            frame_rate,
                            23,
                            FORMAT_PRESETS["video/h264-mp4"],
                            "veryfast",
                            audio_wav,
                        )
                        preview = {
                            "kind": "file",
                            "filename": os.path.basename(tmp_file),
                            "subfolder": "",
                            "type": "temp",
                            "format": "video/mp4",
                            "fullpath": tmp_file,
                            "noop": True,
                            "workflow_embedded": False,
                            "supports_workflow": False,
                        }
                except Exception as e:
                    logger.warning(f"[AGSoft Video Save] no-op preview failed: {e}")
                if preview:
                    preview["frame_rate"] = frame_rate
                    ppath = preview.get("fullpath") or preview.get("path") or ""
                    if ppath:
                        preview.update(_probe_preview_info(ppath))
                video_tensor = _result_video_tensor(
                    images, tensor_from_images, preview, ""
                )
                video_obj = _video_object_from_file(
                    preview.get("fullpath") or preview.get("path") or ""
                ) if preview else None
                return {
                    "ui": {"gifs": [preview] if preview else []},
                    "result": ("", video_obj, audio, video_tensor, images),
                }
            # ------------------------------------------------------------------
            # Обычный режим сохранения / Regular save mode
            # ------------------------------------------------------------------
            f = FORMAT_PRESETS.get(format, FORMAT_PRESETS["video/h264-mp4"])
            if f.get("acodec") is None:
                if save_video_with_audio:
                    logger.warning(f"{format} cannot hold audio — save_video_with_audio skipped.")
                    save_video_with_audio = False
                if save_audio:
                    logger.warning(f"{format} cannot hold audio — save_audio skipped.")
                    save_audio = False
            wf_clean = None
            if save_metadata and extra_pnginfo is not None:
                wf_clean = _unwrap_workflow(extra_pnginfo)
            src_video = None
            if video is not None:
                src_video = _extract_video_path(video)
                if not src_video:
                    raise ValueError("[AGSoft Video Save] Could not extract path from VIDEO object.")
                logger.info(f"Converting VIDEO object: {src_video}")
            elif video_path and os.path.exists(video_path):
                src_video = os.path.realpath(video_path)
                if not _read_path_allowed(src_video):
                    raise ValueError(
                        "[AGSoft Video Save] video_path must be inside ComfyUI input/output/temp folders."
                    )
                logger.info(f"Converting video path: {src_video}")
            frames = None
            tensor_from_images = False
            if src_video is None:
                if images is None or len(images) == 0:
                    raise ValueError("[AGSoft Video Save] No source: connect video, video_path or images.")
                if f.get("vcodec") == "copy":
                    logger.warning(
                        "video/copy-mp4 is not supported for image frames. Falling back to video/h264-mp4."
                    )
                    format = "video/h264-mp4"
                    f = FORMAT_PRESETS[format]
                tensor_from_images = True
                frames = []
                for img_tensor in images:
                    arr = (img_tensor.cpu().numpy() * 255).astype(np.uint8)
                    frames.append(Image.fromarray(arr, "RGB"))
                logger.info(f"Saving {len(frames)} frames from IMAGE tensor")
            # ------------------------------------------------------------------
            # Probe звука исходника делаем только если он реально нужен.
            # Probe the source audio only when it is actually needed.
            # ------------------------------------------------------------------
            has_src_audio = False
            need_src_audio_probe = (
                src_video is not None and
                audio is None and
                (save_video_with_audio or save_audio)
            )
            if need_src_audio_probe:
                has_src_audio = bool(_get_video_info(src_video).get("has_audio"))
            if audio is not None:
                audio_wav = _save_audio_to_temp(audio)
                logger.info("Audio source: audio input")
            elif has_src_audio:
                logger.info("Audio source: source video audio track")
            have_audio = (audio_wav is not None) or has_src_audio
            if save_video_with_audio and not have_audio:
                logger.warning("save_video_with_audio enabled but no audio available — skipping.")
                save_video_with_audio = False
            if save_audio and not have_audio:
                logger.warning("save_audio enabled but no audio available — skipping.")
                save_audio = False
            # ------------------------------------------------------------------
            # Output / temp
            # ------------------------------------------------------------------
            if save_output:
                base_dir = folder_paths.get_output_directory()
                out_type = "output"
            else:
                base_dir = folder_paths.get_temp_directory()
                out_type = "temp"
            sub_clean = _norm_subfolder(subfolder)
            output_dir = os.path.join(base_dir, sub_clean) if sub_clean else base_dir
            if not _contained_in(output_dir, base_dir):
                raise ValueError("[AGSoft Video Save] subfolder escapes the target directory.")
            os.makedirs(output_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            base_name = f"{_safe_prefix(filename_prefix)}_{timestamp}"
            video_file = None
            video_with_audio = None
            audio_file = None
            saved_image = None
            silent_out = os.path.join(output_dir, f"{base_name}.{f['ext']}")
            audio_out = os.path.join(output_dir, f"{base_name}_audio.{f['ext']}")
            # ------------------------------------------------------------------
            # Источник: видео / Source: video
            # ------------------------------------------------------------------
            if src_video is not None:
                if save_video and save_video_with_audio:
                    if audio_wav is not None:
                        _convert_video_with_audio(
                            src_video,
                            audio_wav,
                            audio_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                        )
                    else:
                        _convert_video_with_src_audio(
                            src_video,
                            audio_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                        )
                    video_with_audio = audio_out
                    try:
                        _strip_audio_copy(audio_out, silent_out)
                        video_file = silent_out
                    except Exception as e:
                        logger.warning(f"[AGSoft Video Save] audio strip copy failed: {e}")
                        _convert_video_silent(
                            src_video,
                            silent_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                        )
                        video_file = silent_out
                else:
                    if save_video:
                        _convert_video_silent(
                            src_video,
                            silent_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                        )
                        video_file = silent_out
                    if save_video_with_audio:
                        if audio_wav is not None:
                            _convert_video_with_audio(
                                src_video,
                                audio_wav,
                                audio_out,
                                frame_rate,
                                crf,
                                f,
                                preset,
                            )
                        else:
                            _convert_video_with_src_audio(
                                src_video,
                                audio_out,
                                frame_rate,
                                crf,
                                f,
                                preset,
                            )
                        video_with_audio = audio_out
                if save_audio:
                    audio_file = os.path.join(output_dir, f"{base_name}_sound.m4a")
                    if audio_wav is not None:
                        _encode_audio(audio_wav, audio_file)
                    else:
                        _extract_audio(src_video, audio_file)
                if save_image:
                    saved_image = os.path.join(output_dir, f"{base_name}.png")
                    _extract_first_frame(src_video, saved_image)
            # ------------------------------------------------------------------
            # Источник: кадры / Source: frames
            # ------------------------------------------------------------------
            else:
                if save_video and save_video_with_audio and audio_wav is not None:
                    _save_frames_video(
                        frames,
                        audio_out,
                        frame_rate,
                        crf,
                        f,
                        preset,
                        audio_wav,
                    )
                    video_with_audio = audio_out
                    try:
                        _strip_audio_copy(audio_out, silent_out)
                        video_file = silent_out
                    except Exception as e:
                        logger.warning(f"[AGSoft Video Save] audio strip copy failed: {e}")
                        _save_frames_video(
                            frames,
                            silent_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                            None,
                        )
                        video_file = silent_out
                else:
                    if save_video:
                        _save_frames_video(
                            frames,
                            silent_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                            None,
                        )
                        video_file = silent_out
                    if save_video_with_audio and audio_wav is not None:
                        _save_frames_video(
                            frames,
                            audio_out,
                            frame_rate,
                            crf,
                            f,
                            preset,
                            audio_wav,
                        )
                        video_with_audio = audio_out
                if save_audio and audio_wav is not None:
                    audio_file = os.path.join(output_dir, f"{base_name}_sound.m4a")
                    _encode_audio(audio_wav, audio_file)
                if save_image:
                    saved_image = os.path.join(output_dir, f"{base_name}.png")
                    frames[0].save(saved_image, "PNG")
            # ------------------------------------------------------------------
            # Metadata embed
            # ------------------------------------------------------------------
            embedded_paths = set()
            if save_metadata and (wf_clean is not None or prompt is not None):
                if saved_image is not None:
                    try:
                        _embed_png_metadata(saved_image, prompt, wf_clean)
                        if wf_clean is not None:
                            embedded_paths.add(saved_image)
                    except Exception as e:
                        logger.warning(f"PNG metadata embed failed: {e}")
                meta_dict = {}
                if prompt is not None:
                    meta_dict["prompt"] = prompt
                if wf_clean is not None:
                    meta_dict["workflow"] = wf_clean
                if meta_dict:
                    for vf in (video_with_audio, video_file):
                        if vf is not None and os.path.splitext(vf)[1].lstrip(".").lower() in META_EXTS:
                            try:
                                _embed_metadata(vf, meta_dict)
                                if wf_clean is not None:
                                    embedded_paths.add(vf)
                            except Exception as e:
                                logger.warning(f"Metadata embed failed for {vf}: {e}")
            # ------------------------------------------------------------------
            # Preview
            # ------------------------------------------------------------------
            preview_file = (
                video_with_audio or video_file or saved_image or audio_file
            )
            if preview_file in (video_with_audio, video_file) and preview_file:
                preview_mime = f["mime"]
            elif preview_file == saved_image:
                preview_mime = "image/png"
            elif preview_file == audio_file:
                preview_mime = "audio/mp4"
            else:
                preview_mime = ""
            result_path = preview_file or ""
            preview_ext = os.path.splitext(preview_file)[1].lstrip(".").lower() if preview_file else ""
            supports_workflow = preview_ext in META_EXTS or preview_ext == "png"
            preview_workflow_embedded = bool(
                save_metadata and
                wf_clean is not None and
                preview_file in embedded_paths
            )
            preview = {
                "kind": "file",
                "filename": os.path.basename(preview_file) if preview_file else "",
                "subfolder": sub_clean,
                "type": out_type,
                "format": preview_mime,
                "frame_rate": frame_rate,
                "fullpath": preview_file or "",
                "noop": False,
                "workflow_embedded": preview_workflow_embedded,
                "supports_workflow": supports_workflow,
            }
            preview.update(_probe_preview_info(preview_file))
            video_tensor = _result_video_tensor(
                images, tensor_from_images, preview, result_path
            )
            video_obj = _video_object_from_file(preview.get("fullpath") or result_path)
            return {
                "ui": {"gifs": [preview]},
                "result": (result_path, video_obj, audio, video_tensor, images),
            }
        except Exception as e:
            error_msg = f"[AGSoft Video Save] Error saving video: {str(e)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        finally:
            if audio_wav is not None:
                try:
                    os.remove(audio_wav)
                except Exception as e:
                    logger.debug(f"[AGSoft Video Save] temp wav cleanup failed: {e}")

    @classmethod
    def IS_CHANGED(cls, **kwargs) -> float:
        # Всегда пересчитывать: результат зависит от файлов и включённых опций.
        # Always recompute: the result depends on files and enabled options.
        return float("nan")

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs) -> Union[bool, str]:
        video = kwargs.get("video")
        images = kwargs.get("images")
        video_path = kwargs.get("video_path", "") or ""
        if video is not None or images is not None:
            return True
        if video_path:
            if not os.path.exists(video_path):
                return f"Video path does not exist: {video_path}"
            if not os.path.isfile(video_path):
                return f"Video path is not a file: {video_path}"
            if not _read_path_allowed(video_path):
                return f"Video path must be inside ComfyUI input/output/temp folders: {video_path}"
        return True


NODE_CLASS_MAPPINGS = {
    "AGSoftVideoSave": AGSoftVideoSave
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftVideoSave": "🎬AGSoft Video Save"
}
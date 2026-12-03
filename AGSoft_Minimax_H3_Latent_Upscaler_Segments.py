"""
==============================================================================
AGSoft_Minimax_H3_Latent_Upscaler_Segments.py
==============================================================================
Нода: 🎬🧊 AGSoft Minimax H3 Latent Upscaler Segments
Описание / Description:
Потоковый посегментный апскейл + refine + декод длинных латентов MiniMax H3.
Латент режется по временной сетке модели (17k+5 кадров), каждый сегмент
апскейлится обученной 3D-сетью, уточняется семплером и декодируется tiled-VAE,
пиксели сразу кодируются в чанк на диске и освобождают RAM. Переносимая голова
РЕ-ПРОЕЦИРУЕТСЯ через VAE: окно lead+overlap декодированных пикселей кодируется
обратно, поэтому каждый контекст лежит точно на многообразии VAE и структурный
смаз не накапливается по цепочке из десятков сегментов. Чекпоинты фаз
(up / ref / mp4) и финальная сборка живут ТОЛЬКО в temp-папке ComfyUI и
очищаются при рестарте; в output ничего не пишется. Финальная сборка — ffmpeg
concat чанков + mux аудио. Длительность ролика и синхрон звука сохраняются кадр
в кадр. Общий latent-выход отдаёт сшитый refine-видеолатент вместе с исходным
аудио одним AV-паком, поэтому цепочка Segments → Segments делает второй проход
апскейла со сквозным звуком; сшивка выполняется только при подключённом выходе.
---
Streaming per-segment upscale + refine + decode of long MiniMax H3 latents.
The latent is cut on the model temporal grid (17k+5 frames); each segment is
upscaled by the learned 3D network, refined by the sampler and decoded by the
tiled VAE; pixels are immediately encoded to a disk chunk and free RAM. The
carried head is RE-PROJECTED through the VAE: the lead+overlap window of decoded
pixels is encoded back, so every context lies exactly on the VAE manifold and
structural smear does not accumulate across dozens of segments. Phase
checkpoints (up / ref / mp4) and the final assembly live ONLY in the ComfyUI
temp folder and are cleared on restart; nothing is written to output. Final
assembly is an ffmpeg concat of chunks plus audio mux. Duration and audio sync
are preserved frame for frame. The common latent output returns the stitched
refined video joined with the source audio as one AV pack, so a
Segments → Segments chain runs a second upscale pass with passthrough sound;
stitching runs only when linked.
Возможности / Features:
⚡ Ре-проекция головы через VAE: переносимый контекст всегда на многообразии,
структурный смаз не накапливается даже на 14+ отрезках
VAE round-trip of the carried head: the context always lies on the manifold,
structural smear does not accumulate even across 14+ segments
⚡ Пресеты сегмента 1/2/3/4/5/10/15/20/25/30 с + custom; дефолт 124 кадра (5 с)
Segment presets 1/2/3/4/5/10/15/20/25/30 s + custom; default 124 frames (5 s)
⚡ Аудио сквозное на ВСЕХ сегментах: нулевая маска его члена joint AV-пака
запрещает денойзинг дорожки, поэтому губы попадают в оригинал с первого кадра
Audio is passthrough on EVERY segment: a zero mask on its joint AV member
forbids denoising the track, so lips match the original from the first frame
⚡ Старты сегментов кратны 5 латентам: фаза цикла (1,4,4,4,4) не съезжает,
длительность выхода равна длительности входа кадр в кадр
Segment starts are multiples of 5 latents: the (1,4,4,4,4) cycle phase never
shifts, output duration equals input duration frame for frame
⚡ Чанки без B-кадров и с единым timescale: DTS монотонен на стыках
Chunks carry no B-frames and share one timescale: DTS stays monotonic at joins
⚡ Тон якорится к источнику по ДВУМ моментам — локальная яркость и локальное
усиление: пережог не накапливается даже на двадцати отрезках
Tone is anchored to the source on TWO moments — local brightness and local
gain: burn cannot accumulate even across twenty segments
⚡ Перекрытие на сетке 5k+2: 7 латентов (22 кадра) для длинных сегментов,
2 латента (5 кадров) для коротких
Grid-aligned overlap: 7 latents (22 frames) for long segments, 2 latents
(5 frames) for short ones
⚡ Masked hold: голова сегмента = готовый хвост предыдущего, noise_mask=0,
затем побитовая фиксация; общее окно идентично и просто отбрасывается
Masked hold: segment head = previous finished tail, noise_mask=0, then a
bit-exact fix; the shared window is identical and simply trimmed
⚡ Lead-in декод берётся ДО окна перекрытия: тёплый контекст causal-VAE
без повтора кадров и без brightness flash
Lead-in decode is taken BEFORE the overlap window: warm causal-VAE context
without repeating frames and without a brightness flash
⚡ RAM = O(1): пиксели не накапливаются, чанки сразу на диск
RAM = O(1): pixels never accumulate, chunks go straight to disk
⚡ Resume внутри сессии: готовые фазы сегмента пропускаются
In-session resume: completed segment phases are skipped
⚡ Только tiled-декод с авто-уменьшением плитки, без standard-фолбэка
Tiled decode only with automatic tile shrink, no standard fallback
⚡ Контроль кадров: доставлено против источника в логе, расхождение видно сразу
Frame accounting: delivered vs source in the log, any mismatch is visible
⚡ Общий latent-выход: сшитый refine-видеолатент + исходное аудио одним AV-паком;
цепочка Segments → Segments делает второй проход апскейла со сквозным звуком
Chainable latent output: stitched refined video + source audio as one AV pack;
a Segments → Segments chain runs a second upscale pass with passthrough sound
⚡ Сшивка только при подключённом latent-выходе: без линка RAM остаётся O(1)
Stitching only when the latent output is linked: unlinked RAM stays O(1)
⚡ Все файлы только в ComfyUI/temp: в output ничего не создаётся
All files live only in ComfyUI/temp: nothing is created in output
⚡ Четыре выхода: latent, audio, video, filepath
Four outputs: latent, audio, video, filepath
⚡ Ранняя защита входа: аудио-сигнатура Bx32xDxT и пустая заглушка отклоняются
с понятным текстом вместо дампа шейпа
Early input guard: the Bx32xDxT audio signature and an empty placeholder are
rejected with a clear message instead of a shape dump
Автор / Author: AGSoft
Дата / Date: 03.12.2026
==============================================================================
"""
import os
import re
import math
import time
import asyncio
import hashlib
import logging
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
import comfy.utils
import comfy.samplers
import comfy.sample
import comfy.model_management
import comfy.nested_tensor
import folder_paths
from nodes import common_ksampler

try:
    import imageio_ffmpeg
    FFMPEG_PATH = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG_PATH = "ffmpeg"
try:
    from comfy_api.input_impl import VideoFromFile
except Exception:
    VideoFromFile = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# print("[AGSoft Minimax H3 Latent Upscaler Segments] v12.06 loaded (VAE round-trip of carried head, temp-only outputs, single-device AV pack)")

# ------------------------------------------------------------------------------
# Константы / Constants
# ------------------------------------------------------------------------------
_LATENT_UPSCALE_FOLDER = "latent_upscale_models"
if _LATENT_UPSCALE_FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.add_model_folder_path(
        _LATENT_UPSCALE_FOLDER,
        os.path.join(folder_paths.models_dir, _LATENT_UPSCALE_FOLDER),
    )

VAE_DOWNSAMPLE = 16
H3_VIDEO_CHANNELS = 24
H3_AUDIO_CHANNELS = 32
H3_FPS = 24
H3_AUDIO_LATENT_FPS = 40
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
# Перекрытие обязано быть 5k+2, как и длина сегмента: тогда шаг кратен 5 и
# старт сегмента попадает в начало цикла (1,4,4,4,4), а не в его середину.
# The overlap must be 5k+2 like the segment length: then the stride is a
# multiple of 5 and a segment start lands on a (1,4,4,4,4) cycle boundary.
OVERLAP_LATENTS_LONG = 7     # 22 кадра контекста: почти бесшовно / 22 frames: nearly seamless
OVERLAP_LATENTS_SHORT = 2    # 5 кадров: минимум для коротких сегментов / 5 frames: short segments
OVERLAP_MIN_T = 22           # с какого T берём длинное перекрытие / long overlap from this T
LEADIN_LATENTS = 5           # один цикл тёплого контекста VAE / one cycle of warm VAE context
MIN_SEGMENT_LATENTS = 12     # 39 кадров — минимальный сегмент / 39 frames: minimum segment
BASE_POOL_DIV = 8            # масштаб локальной статистики тона / local tone statistics scale
TONE_EPS = 1e-4              # порог значимости локального усиления / local gain significance
VIDEO_TIMESCALE = 12288      # 24 fps * 512: целый тик на кадр / 24 fps * 512: whole tick per frame
DEFAULT_AUDIO_SAMPLE_RATE = 32000
LATENT_OUTPUT_INDEX = 0      # слот выхода latent в RETURN_TYPES / latent slot in RETURN_TYPES
LOG_PREFIX = "[AGSoft Minimax H3 Latent Upscaler Segments] "
SEG_PRESETS = [
    "1s (39)", "2s (56)", "3s (73)", "4s (107)", "5s (124)", "10s (243)",
    "15s (362)", "20s (481)", "25s (600)", "30s (736)", "custom",
]
DEFAULT_PRESET = "5s (124)"
_PRECISION_DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
MODEL_CACHE = {}
_HASH_CACHE = {}


def _T(en: str, ru: str) -> str:
    """Двуязычный тултип / Bilingual tooltip."""
    return en + "\n---\n" + ru


def _log(msg: str) -> None:
    print(f"{LOG_PREFIX} {msg}")


def _run_coro_blocking(coro):
    """Дожидается корутину и внутри работающего event loop ядра:
    отдельный поток со своим циклом, исключение пробрасывается вызывающему.
    Awaits a coroutine even inside the running core event loop:
    a dedicated thread with its own loop; exceptions propagate to the caller."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box = {}

    def worker():
        try:
            box["ok"] = asyncio.run(coro)
        except BaseException as e:
            box["err"] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join()
    if "err" in box:
        raise box["err"]
    return box.get("ok")


def _is_interrupt(exc: Exception) -> bool:
    """Пользовательская остановка не должна глотаться обработкой путей.
    A user interrupt must not be swallowed by path handling."""
    cls = comfy.model_management.InterruptProcessingException if hasattr(
        comfy.model_management, "InterruptProcessingException") else None
    return cls is not None and isinstance(exc, cls)


# ------------------------------------------------------------------------------
# Временная сетка H3 / H3 temporal grid
# ------------------------------------------------------------------------------
def _align_frames(n: int) -> int:
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def _latent_t(frame_count: int) -> int:
    fc = _align_frames(frame_count)
    return 2 if fc <= 5 else ((fc - 5) // 17) * 5 + 2


def _frame_count(t: int) -> int:
    """Пиксельные кадры для T латент-кадров (цикл 1,4,4,4,4).
    Pixel frames for T latent steps (cycle 1,4,4,4,4)."""
    t = max(0, int(t))
    cycles, rem = divmod(t, 5)
    head = (0, 1, 5, 9, 13)[rem]
    return cycles * 17 + head


def _preset_frames(preset: str, custom: int) -> int:
    if preset and preset != "custom":
        m = re.search(r"\((\d+)\)", preset)
        if m:
            return _align_frames(int(m.group(1)))
    snapped = _align_frames(int(custom))
    if snapped != int(custom):
        _log(f"segment_frames {custom} snapped to grid -> {snapped}")
    return snapped


def _overlap_latents(t_seg: int) -> int:
    """Перекрытие на сетке 5k+2: длинное для длинных сегментов, короткое иначе.
    Overlap on the 5k+2 grid: long for long segments, short otherwise."""
    return OVERLAP_LATENTS_LONG if t_seg >= OVERLAP_MIN_T else OVERLAP_LATENTS_SHORT


def _plan_segments(t_total: int, t_seg: int, ov_lat: int) -> list:
    """План [start,end): старты кратны 5, шаг t_seg-перекрытие, короткий хвост
    сливается с предыдущим сегментом.
    Plan [start,end): starts are multiples of 5, stride t_seg-overlap, a short
    tail is merged into the previous segment."""
    t_seg = max(MIN_SEGMENT_LATENTS, t_seg)
    # Инвариант сетки: шаг кратен 5, иначе фаза цикла съезжает и кадры теряются.
    # Grid invariant: the stride must be a multiple of 5, otherwise the cycle
    # phase shifts and frames are lost.
    while (t_seg - ov_lat) % 5 != 0:
        t_seg += 1
    if t_total <= t_seg:
        return [(0, t_total)]
    stride = t_seg - ov_lat
    plans = []
    start = 0
    while start < t_total:
        end = min(start + t_seg, t_total)
        if end < t_total and (t_total - end) < MIN_SEGMENT_LATENTS:
            end = t_total
        plans.append((start, end))
        if end >= t_total:
            break
        start += stride
    if len(plans) > 1 and (plans[-1][1] - plans[-1][0]) < MIN_SEGMENT_LATENTS:
        plans[-2] = (plans[-2][0], plans[-1][1])
        plans.pop()
    return plans


def _hold_mask(video: torch.Tensor, head_latents: int) -> torch.Tensor:
    """Маска денойзинга видео: 0 на удерживаемой голове, 1 на остальном.
    При нулевой голове маска полностью единичная — видео денойзится целиком.
    Video denoise mask: 0 on the held head, 1 elsewhere. With a zero head the
    mask is all ones — the whole video is denoised."""
    b, _c, t, h, w = video.shape
    mask = torch.ones((b, 1, t, h, w), dtype=video.dtype, device=video.device)
    mask[:, :, :head_latents] = 0.0
    return mask


def _audio_hold_mask(audio: torch.Tensor) -> torch.Tensor:
    """Аудио удерживается целиком: маска нулевая по всей дорожке.
    The audio is held entirely: the mask is zero over the whole track."""
    b, _c, d, t = audio.shape
    return torch.zeros((b, 1, d, t), dtype=audio.dtype, device=audio.device)


def _splice_head(target: torch.Tensor, source_tail: torch.Tensor) -> torch.Tensor:
    """Побитовая замена головы сегмента готовым хвостом предыдущего.
    Bit-exact replacement of the segment head with the previous finished tail."""
    n = int(source_tail.shape[2])
    out = target.clone()
    out[:, :, :n] = source_tail.to(dtype=out.dtype, device=out.device)
    return out


def _leadin_slice(prev_ref, ov_lat: int):
    """Латенты ДО окна перекрытия: непрерывный тёплый контекст для causal-VAE.
    Латенты самого перекрытия уже стоят в голове сегмента, повторять их нельзя.
    Latents BEFORE the overlap window: continuous warm context for the causal
    VAE. The overlap latents already sit in the segment head, repeating them
    would stutter the decoder input."""
    need = ov_lat + LEADIN_LATENTS
    if prev_ref is None or int(prev_ref.shape[2]) < need:
        return None, 0
    lead = prev_ref[:, :, -need:-ov_lat]
    return lead, _frame_count(LEADIN_LATENTS)


def _latent_base(x: torch.Tensor) -> torch.Tensor:
    """Локальное среднее латента по кадрам: несёт яркость и цвет.
    Local mean of the latent per frame: carries brightness and color."""
    b, c, t, h, w = x.shape
    bh, bw = max(1, h // BASE_POOL_DIV), max(1, w // BASE_POOL_DIV)
    flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w).float()
    small = F.adaptive_avg_pool2d(flat, (bh, bw))
    up = F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)
    return up.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(x.dtype)


def _local_gain(x: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """Локальное усиление (RMS отклонения от среднего): несёт контраст.
    Local gain (RMS of the deviation from the mean): carries contrast."""
    resid = x - base
    return _latent_base(resid * resid).add(TONE_EPS).sqrt()


def _match_tone(refined: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Тон берём у источника по ДВУМ моментам: среднее (яркость) и усиление
    (контраст). Выравнивание только среднего оставляет рост контраста, и он
    копится по цепочке голов — за десяток отрезков даёт пережог. Структура
    детализации остаётся от refine, статистика — от собственного апскейла.
    Tone comes from the source on TWO moments: mean (brightness) and gain
    (contrast). Matching the mean alone lets contrast grow, and it accumulates
    down the head chain — a dozen segments then show burn. Detail structure
    stays from the refine, statistics come from the segment's own upscale."""
    br = _latent_base(refined)
    bs = _latent_base(source)
    gr = _local_gain(refined, br)
    gs = _local_gain(source, bs)
    # На плоских участках усиление не трогаем: делить нечего, а шум усиливать нельзя.
    # Flat areas keep their gain: nothing to divide, and noise must not be boosted.
    ratio = torch.where(gr > TONE_EPS, gs / gr.clamp_min(TONE_EPS), torch.ones_like(gr))
    return (refined - br) * ratio + bs


# ------------------------------------------------------------------------------
# Латент-хелперы / Latent helpers
# ------------------------------------------------------------------------------
def _is_nested(value) -> bool:
    if isinstance(value, comfy.nested_tensor.NestedTensor):
        return True
    if not hasattr(value, "is_nested"):
        return False
    return bool(value.is_nested)


def _split_input_latent(latent: dict):
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError("Input latent must be a LATENT dict with 'samples' / "
                         "входной latent должен быть словарём LATENT с ключом 'samples'")
    samples = latent["samples"]
    if _is_nested(samples):
        members = list(samples.unbind())
        if len(members) != 2:
            raise ValueError("Joint AV latent must contain [video, audio] / "
                             "совместный AV-латент должен содержать [video, audio]")
        return members[0], members[1]
    if torch.is_tensor(samples):
        return samples, None
    raise TypeError("Unsupported latent samples type / неподдерживаемый тип samples")


def _validate_video(video: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(video) or not video.is_floating_point():
        raise TypeError("H3 video latent must be a float tensor / "
                        "видеолатент H3 должен быть float-тензором")
    # Аудио-член пака — 4D Bx32xDxT на сетке 40 Hz: это не видеоисточник.
    # The audio pack member is 4D Bx32xDxT on the 40 Hz grid: not a video source.
    if video.ndim == 4 and video.shape[1] == H3_AUDIO_CHANNELS:
        raise ValueError(
            f"Audio latent {tuple(video.shape)} is connected to the video input. "
            f"Connect the source H3 video / joint AV latent instead.\n---\n"
            f"К входу видео подключён аудиолатент {tuple(video.shape)}. "
            f"Подключите исходный видео- / совместный AV-латент H3.")
    if video.ndim == 4:
        video = video.unsqueeze(2)
    if video.ndim != 5 or video.shape[1] != H3_VIDEO_CHANNELS:
        raise ValueError(f"H3 video latent must be Bx24xTxHxW, got {tuple(video.shape)} / "
                         f"видеолатент H3 должен быть Bx24xTxHxW, получено {tuple(video.shape)}")
    # Нулевая заглушка прошла бы проверку каналов: отклоняем её явно.
    # An all-zero placeholder would pass the channel check: reject it explicitly.
    if tuple(video.shape) == (1, H3_VIDEO_CHANNELS, 1, 4, 4) and not bool(video.any()):
        raise ValueError("Empty placeholder latent is connected to the video input. "
                         "Connect a real H3 latent.\n---\n"
                         "К входу видео подключён пустой латент-заглушка. "
                         "Подключите настоящий латент H3.")
    return video


def _wrap_nested(video: torch.Tensor, audio: torch.Tensor):
    return comfy.nested_tensor.NestedTensor((video, audio))


def _latent_output_used(prompt, unique_id) -> bool:
    """Сшивка латента только по запросу графа: без линка RAM остаётся O(1).
    Stitch the latent only when the graph asks for it: unlinked RAM stays O(1)."""
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    me = str(unique_id)
    for nid, node in prompt.items():
        if str(nid) == me or not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for val in inputs.values():
            if (isinstance(val, (list, tuple)) and len(val) == 2
                    and isinstance(val[1], int)
                    and str(val[0]) == me and val[1] == LATENT_OUTPUT_INDEX):
                return True
    return False


def _stitch_latent(run_dir: str, plans: list, ov_lat: int, t_total: int, audio_in):
    """Сшивает refine-чекпоинты в общий латент; голова перекрытия отбрасывается.
    Старты кратны 5, поэтому срез ov_lat латентов равен ровно ov_frames кадрам.
    Stitch refine checkpoints into one latent; the overlap head is trimmed.
    Starts are multiples of 5, so slicing ov_lat latents equals ov_frames frames."""
    parts = []
    for i, (start, end) in enumerate(plans):
        seg = _load_latent(os.path.join(run_dir, f"seg_{i:04d}_ref.safetensors"))
        if seg is None:
            raise RuntimeError(f"Missing refine checkpoint for segment {i} / "
                               f"нет refine-чекпоинта сегмента {i}")
        parts.append(seg[:, :, ov_lat:] if i > 0 else seg)
    full = torch.cat(parts, dim=2) if len(parts) > 1 else parts[0]
    del parts
    if int(full.shape[2]) != t_total:
        logger.warning("%s stitched T=%d, source T=%d", LOG_PREFIX, int(full.shape[2]), t_total)
    # Аудио-член входного пака мог остаться на GPU: выходной пак обязан быть
    # однородным по устройству, иначе downstream упадёт на той же паковке.
    # The input audio member may still sit on GPU: the output pack must be
    # device-uniform, otherwise downstream crashes on the same packing.
    if audio_in is not None:
        audio_in = audio_in.to(full.device)
    return {"samples": _wrap_nested(full, audio_in) if audio_in is not None else full}


def _tensor_hash(t: torch.Tensor) -> str:
    """Отпечаток содержимого чанками, с кэшем по идентичности буфера.
    Chunked content fingerprint, cached by buffer identity."""
    key = (id(t), tuple(t.shape), str(t.dtype), t.data_ptr())
    hit = _HASH_CACHE.get(key)
    if hit is not None:
        return hit
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode("utf-8"))
    src = t.detach().contiguous()
    try:
        flat = src.view(torch.uint8).reshape(-1)
    except RuntimeError:
        flat = src.to(torch.float32).contiguous().view(torch.uint8).reshape(-1)
    chunk = 8 * 1024 * 1024
    for i in range(0, flat.numel(), chunk):
        h.update(flat[i:i + chunk].to("cpu", copy=False).numpy().tobytes())
    digest = h.hexdigest()
    _HASH_CACHE[key] = digest
    while len(_HASH_CACHE) > 16:
        _HASH_CACHE.pop(next(iter(_HASH_CACHE)))
    return digest


# ------------------------------------------------------------------------------
# 3D-сеть апскейлера / Upscaler 3D network
# ------------------------------------------------------------------------------
def normalization(channels: int) -> nn.Module:
    return nn.GroupNorm(32, channels)


def zero_module(module: nn.Module) -> nn.Module:
    for p in module.parameters():
        p.detach().zero_()
    return module


class ResBlockEmb3D(nn.Module):
    """Res-блок с scale-embedding (AdaGN) / Residual block with scale embedding."""

    def __init__(self, channels: int, emb_channels: int, dropout: float = 0.0):
        super().__init__()
        self.in_layers = nn.Sequential(
            normalization(channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_channels, 2 * channels))
        self.out_norm = normalization(channels)
        self.out_layers = nn.Sequential(
            nn.SiLU(), nn.Dropout(p=dropout),
            zero_module(nn.Conv3d(channels, channels, 3, padding=1)),
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        scale, shift = torch.chunk(emb_out, 2, dim=1)
        h = self.out_norm(h) * (1 + scale) + shift
        h = self.out_layers(h)
        return x + h


class TemporalConv(nn.Module):
    """Depthwise-свёртка по времени / Depthwise temporal convolution."""

    def __init__(self, channels: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.norm = normalization(channels)
        self.dwconv = nn.Conv3d(channels, channels, (kernel_size, 1, 1),
                                padding=(padding, 0, 0), groups=channels)
        self.pwconv = nn.Conv3d(channels, channels, 1)
        nn.init.zeros_(self.pwconv.weight)
        nn.init.zeros_(self.pwconv.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pwconv(self.dwconv(F.silu(self.norm(x))))
        return x + h


class LatentResizer3D(nn.Module):
    """3D-бэкбон: encoder -> trilinear -> decoder, время сохраняется.
    3D backbone: encoder -> trilinear -> decoder, time preserved."""

    def __init__(self, in_channels: int = 24, in_blocks: int = 12, out_blocks: int = 12,
                 channels: int = 512, dropout: float = 0.1, temporal_every: int = 2,
                 temporal_kernel: int = 5):
        super().__init__()
        self.conv_in = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.embed = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_blocks = nn.ModuleList()
        for b in range(in_blocks):
            self.in_blocks.append(ResBlockEmb3D(channels, 64, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.in_blocks.append(TemporalConv(channels, temporal_kernel))
        self.out_blocks = nn.ModuleList()
        for b in range(out_blocks):
            self.out_blocks.append(ResBlockEmb3D(channels, 64, dropout))
            if temporal_every > 0 and b % temporal_every == 0:
                self.out_blocks.append(TemporalConv(channels, temporal_kernel))
        self.norm_out = normalization(channels)
        self.conv_out = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor, scale: float = 1.0, target_size=None) -> torch.Tensor:
        if target_size is None or tuple(target_size) == tuple(x.shape[-3:]):
            return x
        emb = self.embed(torch.tensor([scale - 1.0], dtype=x.dtype, device=x.device).unsqueeze(0))
        x = self.conv_in(x)
        for b in self.in_blocks:
            x = b(x, emb.expand(x.shape[0], -1)) if isinstance(b, ResBlockEmb3D) else b(x)
        x = F.interpolate(x, size=tuple(target_size), mode="trilinear", align_corners=False)
        for b in self.out_blocks:
            x = b(x, emb.expand(x.shape[0], -1)) if isinstance(b, ResBlockEmb3D) else b(x)
        x = self.norm_out(x)
        x = F.silu(x)
        return self.conv_out(x)


LATENTS_MEAN = [
    0.858090341091156, -0.9606591463088989, 1.0661640167236328, -0.5090325474739075,
    -0.2727581858634949, -1.3675414323806763, -0.2553254961967468, -0.26907554268836975,
    -0.5376840829849243, -0.046409729681736, 0.6657370328903198, 0.19690127670764923,
    -0.5460608005523682, -0.4035342037677765, -0.23683024942874908, 0.25928452610969543,
    -0.30133944749832153, 0.211341992020607, -1.1206848621368408, 0.3581933379173279,
    -0.04225143790245056, 0.2604829967021942, 0.22864092886447906, 0.7056031823158264,
]
LATENTS_STD = [
    1.2223774194717407, 1.2767263650894165, 1.6831774711608887, 1.7549455165863037,
    1.5636216402053833, 2.194143533706665, 0.9653137922286987, 1.0569885969161987,
    0.841948926448822, 0.7729952931404114, 1.8955937623977661, 0.946841835975647,
    0.7996809482574463, 0.44988900423049927, 0.7197399735450745, 0.6936293244361877,
    2.961095094680786, 2.7694199085235596, 3.0496184825897217, 2.1088054180145264,
    3.276226282119751, 3.1627357006073, 2.2816812992095947, 2.6127843856811523,
]


def _make_norm_tensors(device, dtype):
    mean = torch.tensor(LATENTS_MEAN, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    std = torch.tensor(LATENTS_STD, dtype=dtype, device=device).view(1, -1, 1, 1, 1)
    return mean, std


def _arch_family(sd: dict) -> str:
    """Семейство архитектуры по сигнатуре ключей state_dict.
    Architecture family from the state_dict key signature."""
    if "conv_in.weight" in sd and any(k.startswith("in_blocks.") for k in sd):
        return "h3_3d"
    return "unknown"


def _detect_arch(sd: dict) -> dict:
    cfg = {"in_channels": 24, "in_blocks": 12, "out_blocks": 12, "channels": 512,
           "dropout": 0.1, "temporal_every": 2, "temporal_kernel": 5}
    if "conv_in.weight" in sd:
        cfg["in_channels"] = sd["conv_in.weight"].shape[1]
        cfg["channels"] = sd["conv_in.weight"].shape[0]
    in_ids, out_ids, t_in, t_out = set(), set(), set(), set()
    for k in sd.keys():
        m = re.match(r"in_blocks\.(\d+)\.in_layers\.", k)
        if m:
            in_ids.add(int(m.group(1)))
        m = re.match(r"out_blocks\.(\d+)\.in_layers\.", k)
        if m:
            out_ids.add(int(m.group(1)))
        m = re.match(r"in_blocks\.(\d+)\.dwconv\.weight", k)
        if m:
            t_in.add(int(m.group(1)))
        m = re.match(r"out_blocks\.(\d+)\.dwconv\.weight", k)
        if m:
            t_out.add(int(m.group(1)))
    if in_ids:
        cfg["in_blocks"] = len(in_ids)
    if out_ids:
        cfg["out_blocks"] = len(out_ids)
    if t_in or t_out:
        for k in sd.keys():
            if k.endswith("dwconv.weight"):
                cfg["temporal_kernel"] = sd[k].shape[2]
                break
    else:
        cfg["temporal_every"] = 0
    return cfg


def _load_sd(path: str, dtype) -> dict:
    sd = comfy.utils.load_torch_file(path)
    if isinstance(sd, dict) and isinstance(sd.get("model"), dict):
        sd = sd["model"]
    if any(k.startswith("upscaler.") for k in sd):
        sd = {k[len("upscaler."):]: v for k, v in sd.items() if k.startswith("upscaler.")}
    out = {}
    for k, v in sd.items():
        out[k] = v.to(dtype=dtype) if (torch.is_tensor(v) and v.is_floating_point()
                                       and v.dtype != dtype) else v
    return out


def load_model(name: str, device, precision: str) -> nn.Module:
    key = f"{name}::{device}::{precision}"
    if key in MODEL_CACHE:
        return MODEL_CACHE[key].to(device)
    path = folder_paths.get_full_path(_LATENT_UPSCALE_FOLDER, name)
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {name}")
    dtype = _PRECISION_DTYPES.get(precision, torch.float32)
    sd = _load_sd(path, dtype)
    # Ранняя проверка семейства: чужая архитектура даёт понятную ошибку,
    # а не дамп несовпавших ключей на сотни строк.
    # Early family check: a foreign architecture yields a clear error
    # instead of a hundreds-of-lines mismatched-key dump.
    if _arch_family(sd) != "h3_3d":
        hint_en = ""
        hint_ru = ""
        if "input_proj.0.weight" in sd or any(k.startswith("pre_blocks.") for k in sd):
            hint_en = (" This file belongs to a different SR family "
                       "(input_proj / pre_blocks / upsample*), e.g. Kandinsky SR.")
            hint_ru = (" Этот файл относится к другому семейству SR "
                       "(input_proj / pre_blocks / upsample*), например Kandinsky SR.")
        del sd
        raise ValueError(
            f"Checkpoint '{name}' is not a MiniMax H3 3D upscaler "
            f"(expected conv_in / in_blocks / out_blocks keys).{hint_en} "
            f"Select a minimax_h3_latent_upscaler_3d*.safetensors checkpoint.\n---\n"
            f"Чекпоинт '{name}' не является 3D-апскейлером MiniMax H3 "
            f"(ожидаются ключи conv_in / in_blocks / out_blocks).{hint_ru} "
            f"Выберите чекпоинт minimax_h3_latent_upscaler_3d*.safetensors.")
    cfg = _detect_arch(sd)
    with torch.device("meta"):
        model = LatentResizer3D(
            in_channels=cfg["in_channels"], in_blocks=cfg["in_blocks"],
            out_blocks=cfg["out_blocks"], channels=cfg["channels"],
            dropout=cfg["dropout"], temporal_every=cfg["temporal_every"],
            temporal_kernel=cfg["temporal_kernel"],
        )
    model.load_state_dict(sd, strict=True, assign=True)
    model.train(False).requires_grad_(False)
    model.to(device)
    del sd
    MODEL_CACHE[key] = model
    logger.info("%s loaded %s | precision=%s | device=%s", LOG_PREFIX, name, precision, device)
    return model


def upscale_latent_exact(video: torch.Tensor, model_name: str, target_h: int, target_w: int,
                         device: str, precision: str, offload_after: bool,
                         scale_embedding: float) -> torch.Tensor:
    src_h, src_w = int(video.shape[-2]), int(video.shape[-1])
    if target_h == src_h and target_w == src_w:
        return video.clone()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    dtype = _PRECISION_DTYPES.get(precision, torch.float32)
    temporal = int(video.shape[2])
    work = video.to(device=dev, dtype=dtype, copy=True)
    model = load_model(model_name, dev, precision)
    mean, std = _make_norm_tensors(dev, dtype)
    with torch.inference_mode():
        work.sub_(mean).div_(std)
        out = model(work, scale=scale_embedding, target_size=(temporal, target_h, target_w))
        out.mul_(std).add_(mean)
    del work
    out = out.to(device="cpu", dtype=video.dtype)
    if dev.type == "cuda" and offload_after:
        model.to("cpu")
        torch.cuda.empty_cache()
    return out


def _alignment_grid(align: int) -> int:
    return math.lcm(max(1, int(align)), VAE_DOWNSAMPLE)


def _aligned_pixel_size(w_target, h_target, w_in, h_in, align, keep_proportion):
    grid = _alignment_grid(align)
    w_target = max(float(grid), float(w_target))
    h_target = max(float(grid), float(h_target))
    if not keep_proportion:
        return (max(grid, int(round(w_target / grid)) * grid),
                max(grid, int(round(h_target / grid)) * grid))
    aspect = float(w_in) / float(h_in)
    ideal_h = w_target / aspect
    w_center = max(1, int(round(w_target / grid)))
    h_center = max(1, int(round(ideal_h / grid)))
    best = None
    for w_units in range(max(1, w_center - 2), w_center + 3):
        for h_units in range(max(1, h_center - 2), h_center + 3):
            width = w_units * grid
            height = h_units * grid
            ratio_error = abs(math.log((width / height) / aspect))
            size_error = abs(width / w_target - 1.0) + abs(height / ideal_h - 1.0)
            score = (ratio_error * 4.0 + size_error, ratio_error, size_error)
            if best is None or score < best[0]:
                best = (score, width, height)
    return best[1], best[2]


def _target_size(src: torch.Tensor, mode: str, scale: float, width: int, height: int,
                 megapixels: float, align: int, keep_proportion: bool):
    """Целевые latent H/W и эффективный scale для всего ролика.
    Target latent H/W and effective scale for the whole clip."""
    _b, _c, _t, h_in, w_in = src.shape
    ds = VAE_DOWNSAMPLE
    if mode == "scale by multiplier":
        w_tgt, h_tgt = w_in * ds * scale, h_in * ds * scale
    elif mode == "target dimensions":
        w_tgt, h_tgt = float(width), float(height)
    elif mode == "megapixels":
        target_px = megapixels * 1024 * 1024
        ar = w_in / h_in
        h_tgt = (target_px / ar) ** 0.5
        w_tgt = h_tgt * ar
    else:
        raise ValueError(f"Unsupported mode: {mode}")
    w_fin, h_fin = _aligned_pixel_size(w_tgt, h_tgt, w_in, h_in, align, bool(keep_proportion))
    w_out = max(w_in, int(w_fin // ds))
    h_out = max(h_in, int(h_fin // ds))
    eff = ((w_out / w_in) + (h_out / h_in)) / 2.0
    return h_out, w_out, eff


# ------------------------------------------------------------------------------
# Кондиционирование: ретаргет пространства + re-index окна сегмента
# Conditioning: spatial retarget + per-segment window re-index
# ------------------------------------------------------------------------------
def _retarget_keyframes(positive, target_h: int, target_w: int, model_name: str,
                        device: str, precision: str, offload_after: bool):
    if not isinstance(positive, (list, tuple)):
        return positive
    out = []
    changed = False
    for pair in positive:
        if not (isinstance(pair, (list, tuple)) and len(pair) >= 2):
            out.append(pair)
            continue
        tensor, extra = pair[0], pair[1]
        kfs = extra.get("minimax_keyframes") if isinstance(extra, dict) else None
        if not kfs:
            out.append(pair)
            continue
        new_kfs = []
        pair_changed = False
        for kf in kfs:
            lat = kf.get("latent") if isinstance(kf, dict) else None
            if not torch.is_tensor(lat):
                new_kfs.append(kf)
                continue
            s5 = lat.unsqueeze(2) if lat.dim() == 4 else lat
            if s5.dim() != 5 or s5.shape[1] != H3_VIDEO_CHANNELS:
                new_kfs.append(kf)
                continue
            sh, sw = int(s5.shape[-2]), int(s5.shape[-1])
            if (sh, sw) == (target_h, target_w) or target_h < sh or target_w < sw:
                new_kfs.append(kf)
                continue
            up = upscale_latent_exact(s5, model_name, target_h, target_w, device,
                                      precision, offload_after,
                                      ((target_h / sh) + (target_w / sw)) / 2.0)
            new_kf = dict(kf)
            new_kf["latent"] = up.squeeze(2) if lat.dim() == 4 else up
            new_kfs.append(new_kf)
            pair_changed = True
        if pair_changed:
            new_extra = dict(extra)
            new_extra["minimax_keyframes"] = new_kfs
            out.append([tensor, new_extra] + list(pair[2:]))
            changed = True
        else:
            out.append(pair)
    return out if changed else positive


def _reindex_keyframes(positive, offset_frames: int, seg_frames: int):
    """Сдвиг resolved_frame_index в окно сегмента, гайды вне окна отбрасываются.
    Shift resolved_frame_index into the segment window; outside guides dropped."""
    if not isinstance(positive, (list, tuple)):
        return positive
    out = []
    for pair in positive:
        if not (isinstance(pair, (list, tuple)) and len(pair) >= 2):
            out.append(pair)
            continue
        tensor, extra = pair[0], pair[1]
        kfs = extra.get("minimax_keyframes") if isinstance(extra, dict) else None
        if not kfs:
            out.append(pair)
            continue
        new_kfs = []
        for kf in kfs:
            if not isinstance(kf, dict) or "resolved_frame_index" not in kf:
                new_kfs.append(kf)
                continue
            idx = int(kf["resolved_frame_index"]) - offset_frames
            lat = kf.get("latent")
            g_frames = _frame_count(int(lat.shape[2])) if torch.is_tensor(lat) and lat.dim() == 5 else 1
            if idx < 0 or idx + g_frames > seg_frames:
                continue
            new_kf = dict(kf)
            new_kf["resolved_frame_index"] = idx
            new_kfs.append(new_kf)
        new_extra = dict(extra)
        new_extra["minimax_keyframes"] = new_kfs
        out.append([tensor, new_extra] + list(pair[2:]))
    return out


def _create_empty_cond(positive):
    empty = []
    for pair in positive:
        if isinstance(pair, (list, tuple)) and len(pair) >= 1:
            cond_tensor = pair[0]
            extra = pair[1] if len(pair) > 1 else {}
            empty_tensor = torch.zeros_like(cond_tensor) if torch.is_tensor(cond_tensor) else cond_tensor
            empty_extra = {}
            if isinstance(extra, dict):
                for key, value in extra.items():
                    empty_extra[key] = torch.zeros_like(value) if torch.is_tensor(value) else value
            empty.append([empty_tensor, empty_extra])
        else:
            empty.append(pair)
    return empty


# ------------------------------------------------------------------------------
# Temp-чекпоинты / Temp checkpoints
# ------------------------------------------------------------------------------
def _run_dir(run_key: str) -> str:
    temp_root = os.path.realpath(folder_paths.get_temp_directory())
    base = os.path.realpath(os.path.join(temp_root, "AGSoft_H3_Segments"))
    path = os.path.realpath(os.path.join(base, os.path.basename(run_key)))
    if not path.startswith(base + os.sep):
        raise ValueError("Run directory escapes the temp folder / каталог рана вне temp")
    os.makedirs(path, exist_ok=True)
    return path


def _save_latent(path: str, tensor: torch.Tensor) -> None:
    try:
        comfy.utils.save_torch_file({"video": tensor.detach().cpu()}, path)
    except Exception as e:
        logger.warning("%s checkpoint save failed: %s", LOG_PREFIX, e)


def _load_latent(path: str):
    try:
        sd = comfy.utils.load_torch_file(path)
        return sd.get("video")
    except Exception as e:
        logger.warning("%s checkpoint load failed: %s", LOG_PREFIX, e)
        return None


# ------------------------------------------------------------------------------
# FFmpeg: кодирование чанка, wav, финальная сборка
# FFmpeg: chunk encode, wav, final assembly
# ------------------------------------------------------------------------------
async def _run_ffmpeg(args: list, feed=None) -> None:
    proc = await asyncio.create_subprocess_exec(
        FFMPEG_PATH, *args,
        stdin=asyncio.subprocess.PIPE if feed is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        if feed is not None:
            for chunk in feed:
                proc.stdin.write(chunk)
                await proc.stdin.drain()
            proc.stdin.close()
        _out, err = await proc.communicate()
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', 'ignore')[-800:]}")
    finally:
        try:
            proc.kill()
        except Exception:
            logger.debug("%s ffmpeg already exited", LOG_PREFIX)
        await proc.wait()


def _pixel_chunks(pixels: torch.Tensor, step: int = 8):
    arr = (pixels.clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
    for i in range(0, arr.shape[0], step):
        yield arr[i:i + step].tobytes()


async def _encode_chunk(pixels: torch.Tensor, path: str, fps: int, crf: int) -> None:
    # Без B-кадров DTS равен PTS: concat не сдвигает пакеты на стыках,
    # единый timescale даёт целый тик на кадр и точную длину чанка.
    # With no B-frames DTS equals PTS: concat never shifts packets at joins,
    # a single timescale gives a whole tick per frame and an exact chunk length.
    h, w = int(pixels.shape[1]), int(pixels.shape[2])
    args = ["-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
            "-r", str(fps), "-i", "pipe:0", "-c:v", "libx264", "-crf", str(crf),
            "-preset", "medium", "-bf", "0", "-video_track_timescale", str(VIDEO_TIMESCALE),
            "-pix_fmt", "yuv420p", path]
    await _run_ffmpeg(args, feed=_pixel_chunks(pixels))


async def _encode_wav(waveform: torch.Tensor, sample_rate: int, path: str) -> None:
    wav = waveform[0].movedim(0, -1).contiguous().cpu().float().numpy()
    channels = int(wav.shape[1])
    args = ["-y", "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels),
            "-i", "pipe:0", path]
    await _run_ffmpeg(args, feed=[wav.tobytes()])


async def _assemble(chunk_paths: list, wav_path, out_path: str) -> None:
    list_path = os.path.join(os.path.dirname(out_path), "concat_list.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for p in chunk_paths:
            safe_p = p.replace("\\", "/")
            f.write(f"file '{safe_p}'\n")
    args = ["-y", "-fflags", "+genpts", "-f", "concat", "-safe", "0", "-i", list_path]
    if wav_path:
        args += ["-i", wav_path, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                 "-avoid_negative_ts", "make_zero", "-shortest"]
    else:
        args += ["-c:v", "copy", "-avoid_negative_ts", "make_zero"]
    args.append(out_path)
    await _run_ffmpeg(args)


# ------------------------------------------------------------------------------
# Нода / Node
# ------------------------------------------------------------------------------
class AGSoftMinimaxH3LatentUpscalerSegments:
    CATEGORY = "AGSoft/MiniMaxH3"
    FUNCTION = "process"
    WEB_DIRECTORY = "./web"
    RETURN_TYPES = ("LATENT", "AUDIO", "VIDEO", "STRING")
    RETURN_NAMES = ("latent", "audio", "video", "filepath")
    OUTPUT_TOOLTIPS = (
        _T("Stitched refined latent as ONE pack: upscaled video + untouched source audio "
           "(joint AV NestedTensor) when the source had audio, plain video latent otherwise. "
           "Feed another Segments node for a second upscale pass with passthrough sound, or "
           "H3-aware decoders. Built only while this output is linked, so unlinked RAM stays O(1).",
           "Сшитый refine-латент ОДНИМ паком: апскейленное видео + нетронутое исходное аудио "
           "(совместный AV NestedTensor), если у источника был звук; иначе обычный видеолатент. "
           "Подавайте на второй Segments для ещё одного прохода апскейла со сквозным звуком или на "
           "H3-совместимые декодеры. Собирается только при подключённом выходе — без линка RAM O(1)."),
        _T("Decoded audio of the source latent (passes through untouched).",
           "Декодированное аудио исходного латента (проходит без изменений)."),
        _T("Assembled movie as a TEMP file (ffmpeg concat of segment chunks + audio). "
           "Duration and lip sync equal the source clip frame for frame. Nothing is written "
           "to the output folder.",
           "Собранный ролик как ВРЕМЕННЫЙ файл (ffmpeg concat чанков сегментов + аудио). "
           "Длительность и синхрон губ равны исходному ролику кадр в кадр. В папку output "
           "ничего не пишется."),
        _T("Absolute path of the assembled video inside the ComfyUI temp folder.",
           "Абсолютный путь собранного видео внутри temp-папки ComfyUI."),
    )
    DESCRIPTION = (
        "🎬🧊AGSoft Minimax H3 Latent Upscaler Segments.\n"
        "Streaming per-segment pipeline for long MiniMax H3 latents: the video is cut on the model "
        "temporal grid (17k+5 frames), each segment is upscaled by the learned 3D network, refined "
        "by the built-in sampler and decoded by the tiled VAE; pixels are encoded to a disk chunk "
        "immediately so RAM stays flat for 30 s / 2 min / 5 min movies. CONTINUITY WITHOUT "
        "ACCUMULATION: the carried head is RE-PROJECTED through the VAE — the lead+overlap pixel "
        "window of the previous segment is encoded back to latents, so every context the model "
        "sees lies exactly on the VAE manifold; without this, a 4-step refined head is slightly "
        "off-manifold and the error compounds over a dozen segments into smear and posterization. "
        "AUDIO IS PASSTHROUGH ON EVERY SEGMENT: the model needs the joint AV pack, so the track "
        "stays in it but carries a zero denoise mask on its own member — the sampler reads it as "
        "finished and draws the lips against the original track from the very first frame; the "
        "shipped audio is the source audio, decoded once. Segment starts are always multiples of "
        "5 latents, so the (1,4,4,4,4) cycle phase never shifts and the output duration equals the "
        "source frame for frame. Chunks are encoded without B-frames on a single video timescale, "
        "so packet timestamps stay monotonic across joins. Every segment's tone is anchored to its "
        "own upscaled source on two moments: local brightness AND local contrast gain, so neither "
        "exposure nor contrast can accumulate down the head chain even with twenty short segments. "
        "The overlap sits on the same 5k+2 grid: 7 latents (22 frames) for long segments, 2 latents "
        "(5 frames) for short ones; that head is replaced with the previous segment's finished tail "
        "and held with a zero noise mask during refine, then fixed bit-exact and trimmed, so joins "
        "carry no blending, no ghosting and no motion jump. The decode lead-in is taken BEFORE the "
        "overlap window. ALL FILES (phase checkpoints, chunks, wav, assembly) live ONLY in the "
        "ComfyUI temp folder and are cleared on restart; nothing is created in output. Four "
        "outputs: latent (stitched refined video + source audio, built only when linked), audio, "
        "video (temp file), filepath. Only the MiniMax H3 3D upscaler checkpoint family "
        "(conv_in / in_blocks / out_blocks) is supported; other SR families are rejected early.\n"
        "---\n"
        "🎬🧊AGSoft Minimax H3 Latent Upscaler Segments.\n"
        "Потоковый посегментный конвейер для длинных латентов MiniMax H3: видео режется по временной "
        "сетке модели (17k+5 кадров), каждый сегмент апскейлится обученной 3D-сетью, уточняется "
        "встроенным семплером и декодируется tiled VAE; пиксели сразу кодируются в чанк на диске, "
        "поэтому RAM не растёт для роликов 30 с / 2 мин / 5 мин. НЕПРЕРЫВНОСТЬ БЕЗ НАКОПЛЕНИЯ: "
        "переносимая голова РЕ-ПРОЕЦИРУЕТСЯ через VAE — пиксельное окно lead+overlap предыдущего "
        "сегмента кодируется обратно в латент, поэтому любой контекст, который видит модель, лежит "
        "точно на многообразии VAE; без этого голова, уточнённая за 4 шага, слегка вне многообразия, "
        "и ошибка накапливается за десяток сегментов в смаз и постеризацию. ЗВУК СКВОЗНОЙ НА КАЖДОМ "
        "СЕГМЕНТЕ: модели нужен совместный AV-пак, поэтому дорожка остаётся в нём, но несёт нулевую "
        "маску денойзинга на своём члене — семплер читает её как готовую и рисует губы под оригинал "
        "с самого первого кадра; в файл уходит исходный звук, декодированный один раз. Старты "
        "сегментов всегда кратны 5 латентам, поэтому фаза цикла (1,4,4,4,4) не съезжает и "
        "длительность выхода равна исходной кадр в кадр. Чанки кодируются без B-кадров на едином "
        "video timescale, поэтому таймстампы пакетов монотонны на стыках. Тон каждого сегмента "
        "якорится к его собственному апскейленному источнику по ДВУМ моментам: локальная яркость И "
        "локальное усиление контраста, поэтому ни экспозиция, ни контраст не накапливаются по "
        "цепочке голов даже на двадцати коротких отрезках. Перекрытие лежит на той же сетке 5k+2: "
        "7 латентов (22 кадра) для длинных сегментов, 2 латента (5 кадров) для коротких; голова "
        "заменяется готовым хвостом предыдущего сегмента и удерживается нулевой noise-маской при "
        "refine, затем фиксируется побитово и отбрасывается — на стыках нет бленда, раздвоения и "
        "рывка движения. Lead-in для декода берётся ДО окна перекрытия. ВСЕ файлы (чекпоинты фаз, "
        "чанки, wav, сборка) живут ТОЛЬКО в temp-папке ComfyUI и очищаются при рестарте; в output "
        "ничего не создаётся. Четыре выхода: latent (сшитый refine-видеолатент + исходное аудио, "
        "собирается только при линке), audio, video (temp-файл), filepath. Поддерживается только "
        "семейство 3D-апскейлеров MiniMax H3 (conv_in / in_blocks / out_blocks); другие семейства "
        "SR отклоняются сразу."
    )

    @classmethod
    def INPUT_TYPES(cls):
        try:
            models = list(folder_paths.get_filename_list(_LATENT_UPSCALE_FOLDER))
        except Exception:
            models = []
        if not models:
            models = [" "]
        required = {
            "latent": ("LATENT", {"tooltip": _T(
                "Source MiniMax H3 latent (plain video or joint AV NestedTensor). Cut into segments "
                "on the 17k+5 frame grid; duration is preserved, audio is passthrough. An audio-only "
                "member or an empty placeholder is rejected with a clear message.",
                "Исходный латент MiniMax H3 (обычный видео или совместный AV NestedTensor). Режется "
                "на сегменты по сетке 17k+5 кадров; длительность сохраняется, звук сквозной. "
                "Аудио-член или пустая заглушка отклоняются с понятным сообщением.")}),
            "model_name": (models, {"tooltip": _T(
                "Checkpoint of the learned MiniMax H3 3D upscaler (conv_in / in_blocks / out_blocks "
                "keys) from models/latent_upscale_models. Other SR families are not compatible.",
                "Чекпоинт обученного 3D-апскейлера MiniMax H3 (ключи conv_in / in_blocks / out_blocks) "
                "из models/latent_upscale_models. Другие семейства SR несовместимы.")}),
            "segment_preset": (SEG_PRESETS, {"default": DEFAULT_PRESET, "tooltip": _T(
                "Segment length preset. 124 frames (5 s) suits 12-16 GB VRAM; 39/56 for 8 GB cards; "
                "243-736 for 24-98 GB cards. custom uses segment_frames. Longer segments carry a "
                "22-frame held context, short ones a 5-frame context.",
                "Пресет длины сегмента. 124 кадра (5 с) для 12-16 ГБ VRAM; 39/56 для 8 ГБ карт; "
                "243-736 для 24-98 ГБ карт. custom использует segment_frames. Длинные сегменты несут "
                "22 кадра удержанного контекста, короткие — 5 кадров.")}),
            "segment_frames": ("INT", {"default": 124, "min": 39, "max": 736, "step": 17, "tooltip": _T(
                "Custom segment length in frames (mode custom); snapped up to the 17k+5 grid. "
                "39/56/73/107/124/243/362/481/600/736 are exact grid values.",
                "Своя длина сегмента в кадрах (режим custom); снапится вверх к сетке 17k+5. "
                "39/56/73/107/124/243/362/481/600/736 — точные значения сетки.")}),
            "mode": (["scale by multiplier", "target dimensions", "megapixels"],
                     {"default": "scale by multiplier", "tooltip": _T(
                         "How the target pixel size is computed.",
                         "Как вычисляется целевой размер в пикселях.")}),
            "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.05, "tooltip": _T(
                "Upscale multiplier (mode: scale by multiplier).",
                "Множитель апскейла (режим: scale by multiplier).")}),
            "width": ("INT", {"default": 1920, "min": 64, "max": 8192, "step": 8, "tooltip": _T(
                "Target pixel width (mode: target dimensions).",
                "Целевая ширина в пикселях (режим: target dimensions).")}),
            "height": ("INT", {"default": 1088, "min": 64, "max": 8192, "step": 8, "tooltip": _T(
                "Target pixel height (mode: target dimensions).",
                "Целевая высота в пикселях (режим: target dimensions).")}),
            "megapixels": ("FLOAT", {"default": 2.0, "min": 0.1, "max": 16.0, "step": 0.1, "tooltip": _T(
                "Target frame area in megapixels (mode: megapixels).",
                "Целевая площадь кадра в мегапикселях (режим: megapixels).")}),
            "align": ("INT", {"default": 32, "min": 1, "max": 512, "step": 1, "tooltip": _T(
                "Output pixel grid step, kept compatible with the 16-pixel H3 VAE grid.",
                "Шаг пиксельной сетки выхода, совместимый с 16-пиксельной сеткой H3 VAE.")}),
            "keep_proportion": ("BOOLEAN", {"default": True, "tooltip": _T(
                "Preserve the source aspect ratio when snapping to the grid.",
                "Сохранять пропорцию источника при снапе к сетке.")}),
            "device": (["cuda", "cpu"], {"default": "cuda", "tooltip": _T(
                "Compute device of the upscaler network; falls back to CPU without CUDA.",
                "Устройство вычислений сети апскейлера; откат на CPU без CUDA.")}),
            "precision": (["fp32", "fp16", "bf16"], {"default": "fp16", "tooltip": _T(
                "Inference precision of the upscaler network.",
                "Точность инференса сети апскейлера.")}),
            "offload_after_upscale": ("BOOLEAN", {"default": True, "tooltip": _T(
                "Move the cached upscaler to CPU after each segment to free VRAM for refine/decode.",
                "Переносить кэшированный апскейлер на CPU после каждого сегмента, освобождая VRAM "
                "для refine/декода.")}),
            "model": ("MODEL", {"tooltip": _T(
                "Model used for refine sampling of each upscaled segment.",
                "Модель для refine-семплирования каждого апскейленного сегмента.")}),
            "positive": ("CONDITIONING", {"tooltip": _T(
                "Conditioning; minimax_keyframes are retargeted spatially and re-indexed per segment.",
                "Кондиционирование; minimax_keyframes ретаргетятся по пространству и re-index по "
                "сегменту.")}),
            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                             "control_after_generate": True, "tooltip": _T(
                                 "Base seed; segment i uses seed + i.",
                                 "Базовый сид; сегмент i использует seed + i.")}),
            "steps": ("INT", {"default": 4, "min": 1, "max": 10000, "tooltip": _T(
                "Refine steps per segment (3-5 usually enough).",
                "Шаги refine на сегмент (обычно достаточно 3-5).")}),
            "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                              "tooltip": _T("CFG scale. Usually 1.0 for H3.",
                                            "Масштаб CFG. Обычно 1.0 для H3.")}),
            "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"tooltip": _T(
                "Refine sampling algorithm.", "Алгоритм refine-семплирования.")}),
            "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"tooltip": _T(
                "Refine noise scheduler.", "Планировщик шума refine.")}),
            "crf": ("INT", {"default": 17, "min": 0, "max": 51, "step": 1, "tooltip": _T(
                "x264 CRF of segment chunks and the final movie (lower = better quality).",
                "CRF x264 чанков сегментов и финального ролика (меньше = лучше качество).")}),
        }
        optional = {
            "negative": ("CONDITIONING", {"tooltip": _T(
                "Optional negative conditioning.", "Опциональный негатив.")}),
            "sigmas": ("SIGMAS", {"tooltip": _T(
                "Optional custom sigmas; overrides steps/scheduler.",
                "Опциональные сигмы; перекрывают steps/scheduler.")}),
            "denoise": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": _T(
                "Refine denoise of the VIDEO (only without custom sigmas). Audio is never denoised.",
                "Денойзинг refine для ВИДЕО (только без своих сигм). Звук не денойзится никогда.")}),
            "vae": ("VAE", {"tooltip": _T(
                "Video VAE for tiled per-segment decode and head re-projection. Required.",
                "Video VAE для посегментного tiled-декода и ре-проекции головы. Обязателен.")}),
            "audio_vae": ("VAE", {"tooltip": _T(
                "Audio VAE for the final audio decode.", "Audio VAE для финального декода аудио.")}),
            "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 32, "tooltip": _T(
                "Tiled decode tile size in pixels.", "Размер плитки tiled-декода в пикселях.")}),
            "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32, "tooltip": _T(
                "Tiled decode tile overlap in pixels.", "Перекрытие плиток tiled-декода в пикселях.")}),
            "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4, "tooltip": _T(
                "Video VAE frames decoded per pass.", "Кадров видео-VAE за один проход.")}),
            "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4, "tooltip": _T(
                "Video VAE temporal overlap in frames.", "Временное перекрытие видео-VAE в кадрах.")}),
        }
        hidden = {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}
        return {"required": required, "optional": optional, "hidden": hidden}

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        name = kwargs.get("model_name")
        if name and name != " ":
            if folder_paths.get_full_path(_LATENT_UPSCALE_FOLDER, name) is None:
                return f"Model not found in {_LATENT_UPSCALE_FOLDER}: {name}"
        return True

    # ------------------------------------------------------------------
    # Декод / Decode
    # ------------------------------------------------------------------
    def _decode_tiled(self, vae, latent: torch.Tensor, tile_size: int, overlap: int,
                      temporal_size: int, temporal_overlap: int) -> torch.Tensor:
        if tile_size < overlap * 4:
            overlap = tile_size // 4
        if temporal_size < temporal_overlap * 2:
            temporal_overlap = temporal_overlap // 2
        t_comp = vae.temporal_compression_decode() if hasattr(vae, "temporal_compression_decode") else None
        if t_comp:
            ts = max(2, int(temporal_size) // int(t_comp))
            to = max(1, min(ts // 2, int(temporal_overlap) // int(t_comp)))
        else:
            ts, to = None, None
        s_comp = vae.spacial_compression_decode() if hasattr(vae, "spacial_compression_decode") else 16
        s_comp = max(1, int(s_comp or 16))
        tx = max(1, int(tile_size) // s_comp)
        ov = max(0, int(overlap) // s_comp)
        last_err = None
        for attempt in range(3):
            try:
                if ts is not None:
                    return vae.decode_tiled(latent, tile_x=tx, tile_y=tx, overlap=ov,
                                            tile_t=ts, overlap_t=to)
                return vae.decode_tiled(latent, tile_x=tx, tile_y=tx, overlap=ov)
            except TypeError:
                return vae.decode_tiled(latent, tile_x=tx, tile_y=tx, overlap=ov)
            except Exception as e:
                last_err = e
                tx = max(1, tx // 2)
                ov = max(0, ov // 2)
                if ts is not None:
                    ts = max(2, ts // 2)
                    to = max(1, min(to, ts // 2))
                logger.warning("%s tiled decode retry %d with smaller tiles: %s",
                               LOG_PREFIX, attempt + 1, e)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        raise RuntimeError(f"Tiled decode failed after retries / tiled-декод не удался: {last_err}")

    def _encode_head(self, vae, pixels_fhwc: torch.Tensor, n: int):
        """Ре-проекция окна пикселей [F,H,W,C] в латент и взятие последних n
        латент-кадров: голова следующего сегмента ложится на многообразие VAE.
        Re-project a pixel window [F,H,W,C] to latent and take its last n
        latent frames: the next segment head lands on the VAE manifold."""
        try:
            x = pixels_fhwc.clamp(0.0, 1.0).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
            lat = vae.encode(x)
            if lat.shape[2] < n:
                return None
            return lat[:, :, -n:].detach().cpu()
        except Exception as e:
            logger.warning("%s head re-projection failed, fallback to raw tail: %s",
                           LOG_PREFIX, e)
            return None

    def _decode_audio(self, audio_vae, audio_latent: torch.Tensor):
        try:
            if hasattr(audio_vae, "decode_audio"):
                decoded = audio_vae.decode_audio(audio_latent)
            else:
                decoded = audio_vae.decode(audio_latent)
        except Exception as e:
            logger.warning("%s audio decode failed: %s", LOG_PREFIX, e)
            return None
        waveform, sample_rate = None, None
        if isinstance(decoded, dict):
            waveform = decoded.get("waveform")
            sample_rate = decoded.get("sample_rate")
        elif torch.is_tensor(decoded):
            waveform = decoded
        if waveform is None:
            return None
        if sample_rate is None:
            sample_rate = audio_vae.audio_sample_rate if hasattr(audio_vae, "audio_sample_rate") else None
        if sample_rate is None:
            sample_rate = DEFAULT_AUDIO_SAMPLE_RATE
        if waveform.dim() == 2:
            waveform = waveform.unsqueeze(0)
        if waveform.dim() == 3 and waveform.shape[-1] <= 8 < waveform.shape[1]:
            waveform = waveform.movedim(-1, 1)
        if waveform.dim() != 3:
            return None
        return {"waveform": waveform.detach().cpu().float().contiguous(),
                "sample_rate": int(sample_rate)}

    # ------------------------------------------------------------------
    # Refine сегмента со сквозным звуком / Segment refine with passthrough audio
    # ------------------------------------------------------------------
    def _run_refine(self, model, lat, pos, negative, seed_i, steps, cfg, sampler_name,
                    scheduler, denoise, sigmas, mask):
        """Один прогон семплирования: обычный путь или кастомные сигмы.
        One sampling pass: the standard path or custom sigmas."""
        if sigmas is None:
            result = common_ksampler(
                model=model, seed=int(seed_i), steps=int(steps), cfg=float(cfg),
                sampler_name=sampler_name, scheduler=scheduler,
                positive=pos, negative=negative, latent=lat, denoise=float(denoise))
            return result[0]["samples"]
        samples_in = lat["samples"]
        noise = comfy.sample.prepare_noise(samples_in, int(seed_i), None)
        sampler = comfy.samplers.sampler_object(sampler_name)
        return comfy.samplers.sample(
            model, noise, pos, negative, float(cfg),
            comfy.model_management.get_torch_device(), sampler, sigmas,
            model_options=model.model_options if hasattr(model, "model_options") else {},
            latent_image=samples_in, denoise_mask=mask, callback=None,
            disable_pbar=False, seed=int(seed_i))

    def _refine_segment(self, model, pos_seg, negative, sample_video, audio_slice, mask,
                        seed_i, steps, cfg, sampler_name, scheduler, denoise, sigmas):
        """Модель H3 требует совместный AV-пак, поэтому дорожка остаётся в нём,
        но получает нулевую маску своего члена: семплер читает её как готовую и
        не перерисовывает. Видео-маска при этом держит только голову перекрытия,
        а у первого сегмента она единичная — звук сквозной уже с первого кадра.
        ---
        The H3 model requires the joint AV pack, so the track stays inside it
        but gets a zero mask on its own member: the sampler reads it as finished
        and does not redraw it. The video mask holds only the overlap head, and
        for the first segment it is all ones — audio is passthrough from frame 0."""
        if audio_slice is None:
            lat = {"samples": sample_video, "noise_mask": mask}
            return self._run_refine(model, lat, pos_seg, negative, seed_i, steps, cfg,
                                    sampler_name, scheduler, denoise, sigmas, mask)
        # Члены AV-пака обязаны лежать на одном устройстве: ядро пакует их
        # torch.cat до любого переноса на GPU, pack_latents устройства не меняет.
        # AV pack members must share one device: the core packs them with
        # torch.cat before any move to GPU; pack_latents never moves devices.
        audio_slice = audio_slice.to(sample_video.device)
        av = _wrap_nested(sample_video, audio_slice)
        nested_mask = _wrap_nested(mask, _audio_hold_mask(audio_slice))
        lat = {"samples": av, "noise_mask": nested_mask}
        try:
            return self._run_refine(model, lat, pos_seg, negative, seed_i, steps, cfg,
                                    sampler_name, scheduler, denoise, sigmas, nested_mask)
        except Exception as e:
            if _is_interrupt(e):
                raise
            # Ядро без поддержки маски на совместном латенте: держим хотя бы видео.
            # A core without nested-mask support: hold at least the video member.
            logger.warning("%s nested hold mask rejected, video-only hold: %s", LOG_PREFIX, e)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        lat = {"samples": av, "noise_mask": mask}
        return self._run_refine(model, lat, pos_seg, negative, seed_i, steps, cfg,
                                sampler_name, scheduler, denoise, sigmas, mask)

    # ------------------------------------------------------------------
    # Основной конвейер / Main pipeline
    # ------------------------------------------------------------------
    def process(self, latent, model_name, segment_preset, segment_frames, mode, scale, width,
                height, megapixels, align, keep_proportion, device, precision,
                offload_after_upscale, model, positive, seed, steps, cfg, sampler_name,
                scheduler, crf, negative=None, sigmas=None, denoise=0.35, vae=None,
                audio_vae=None, tile_size=512, overlap=64, temporal_size=64,
                temporal_overlap=8, prompt=None, unique_id=None) -> tuple:
        if not model_name or model_name == " ":
            raise ValueError(f"Place checkpoints into models/{_LATENT_UPSCALE_FOLDER}/ / "
                             f"положите чекпоинты в models/{_LATENT_UPSCALE_FOLDER}/")
        if vae is None:
            raise ValueError("Segments needs the video VAE for per-segment decode / "
                             "Segments нужен video VAE для посегментного декода")
        t_start = time.time()
        video_in, audio_in = _split_input_latent(latent)
        video_in = _validate_video(video_in)
        t_total = int(video_in.shape[2])
        expected_frames = _frame_count(t_total)
        seg_frames = _preset_frames(segment_preset, segment_frames)
        t_seg = _latent_t(seg_frames)
        ov_lat = _overlap_latents(t_seg)
        ov_frames = _frame_count(ov_lat)
        plans = _plan_segments(t_total, t_seg, ov_lat)
        target_h, target_w, eff = _target_size(video_in, mode, scale, width, height,
                                               megapixels, align, keep_proportion)
        _log(f"plan: {len(plans)} segments | T={t_total} ({expected_frames}f) | seg={seg_frames}f | "
             f"overlap={ov_lat}lat/{ov_frames}f | target {target_w * 16}x{target_h * 16} | "
             f"scale={eff:.3f} | audio={'passthrough' if audio_in is not None else 'none'}")
        run_key = _tensor_hash(video_in) + "_" + hashlib.blake2b(
            f"{model_name}|{mode}|{scale}|{width}|{height}|{megapixels}|{align}|"
            f"{keep_proportion}|{device}|{precision}|{seg_frames}|{seed}|{steps}|{cfg}|"
            f"{sampler_name}|{scheduler}|{denoise}|grid5ov{ov_lat}audio2roundtrip1".encode("utf-8"),
            digest_size=8).hexdigest()
        run_dir = _run_dir(run_key)
        pos_global = _retarget_keyframes(positive, target_h, target_w, model_name,
                                         device, precision, offload_after_upscale)
        if negative is None:
            negative = _create_empty_cond(positive)
        total_steps = len(plans) * 3 + 1
        pbar = comfy.utils.ProgressBar(total_steps)
        chunk_paths = []
        prev_ref = None
        carry_pixels = None
        done_frames = 0
        for i, (start, end) in enumerate(plans):
            seg_t = end - start
            offset_f = _frame_count(start)
            seg_f = _frame_count(seg_t)
            up_path = os.path.join(run_dir, f"seg_{i:04d}_up.safetensors")
            ref_path = os.path.join(run_dir, f"seg_{i:04d}_ref.safetensors")
            mp4_path = os.path.join(run_dir, f"seg_{i:04d}.mp4")
            t0 = time.time()
            seg_up = _load_latent(up_path) if os.path.exists(up_path) else None
            if seg_up is None:
                src_seg = video_in[:, :, start:end].contiguous()
                seg_up = upscale_latent_exact(src_seg, model_name, target_h, target_w,
                                              device, precision, offload_after_upscale, eff)
                _save_latent(up_path, seg_up)
                del src_seg
            pbar.update(1)
            seg_ref = _load_latent(ref_path) if os.path.exists(ref_path) else None
            if seg_ref is None:
                pos_seg = _reindex_keyframes(pos_global, offset_f, seg_f)
                # Голова берётся из ре-проецированных пикселей предыдущего
                # сегмента: контекст гарантированно на многообразии VAE.
                # The head comes from the previous segment's re-projected
                # pixels: the context is guaranteed on the VAE manifold.
                hold_tail = None
                if carry_pixels is not None:
                    hold_tail = self._encode_head(vae, carry_pixels, ov_lat)
                if hold_tail is None and prev_ref is not None and seg_up.shape[2] >= ov_lat:
                    hold_tail = prev_ref[:, :, -ov_lat:]
                sample_video = seg_up
                if hold_tail is not None:
                    sample_video = _splice_head(seg_up, hold_tail)
                mask = _hold_mask(sample_video, ov_lat if hold_tail is not None else 0)
                audio_slice = None
                if audio_in is not None:
                    a0 = int(round(offset_f / H3_FPS * H3_AUDIO_LATENT_FPS))
                    a1 = int(round((offset_f + seg_f) / H3_FPS * H3_AUDIO_LATENT_FPS))
                    a1 = min(a1, int(audio_in.shape[-1]))
                    audio_slice = audio_in[..., a0:a1] if a1 > a0 else None
                samples = self._refine_segment(
                    model, pos_seg, negative, sample_video, audio_slice, mask,
                    int(seed) + i, steps, cfg, sampler_name, scheduler, denoise, sigmas)
                seg_ref = samples.unbind()[0] if _is_nested(samples) else samples
                seg_ref = seg_ref.detach().cpu()
                # Тон якорим к собственному апскейлу сегмента по яркости и
                # контрасту: голова остаётся побитово равной хвосту предыдущего,
                # тело не наследует ни уровень, ни усиление.
                # Anchor the tone to this segment's own upscale in brightness
                # and contrast: the head stays bit-equal to the previous tail,
                # the body inherits neither level nor gain.
                if hold_tail is not None:
                    seg_ref = _splice_head(seg_ref, hold_tail)
                    body = _match_tone(seg_ref[:, :, ov_lat:], seg_up[:, :, ov_lat:])
                    seg_ref = torch.cat([seg_ref[:, :, :ov_lat], body], dim=2)
                    del body
                else:
                    seg_ref = _match_tone(seg_ref, seg_up)
                _save_latent(ref_path, seg_ref)
                del samples, sample_video
            pbar.update(1)
            next_carry = None
            have_chunk = os.path.exists(mp4_path)
            has_next = i + 1 < len(plans)
            next_ref = os.path.join(run_dir, f"seg_{i + 1:04d}_ref.safetensors") if has_next else None
            need_carry = has_next and not os.path.exists(next_ref)
            if have_chunk and not need_carry:
                done_frames += seg_f - (ov_frames if i > 0 else 0)
            else:
                lead, drop = _leadin_slice(prev_ref, ov_lat)
                if lead is not None:
                    decode_in = torch.cat([lead.to(seg_ref.dtype), seg_ref], dim=2)
                else:
                    decode_in = seg_ref
                    drop = 0
                pixels = self._decode_tiled(vae, decode_in, tile_size, overlap,
                                            temporal_size, temporal_overlap)
                if pixels.dim() == 5:
                    pixels = pixels.reshape(-1, pixels.shape[-3], pixels.shape[-2], pixels.shape[-1])
                raw = pixels
                # Окно lead+overlap для ре-проекции головы: 17+22 кадра дают
                # 12 латентов, последние 7 = перекрытие. У первого сегмента
                # окно берётся с хвоста его собственных кадров.
                # Lead+overlap window for the head re-projection: 17+22 frames
                # give 12 latents, the last 7 are the overlap. For the first
                # segment the window is taken from the tail of its own frames.
                if need_carry:
                    if drop > 0:
                        need = drop + ov_frames
                        win = raw[:need] if raw.shape[0] >= need else None
                    else:
                        need = _frame_count(LEADIN_LATENTS) + ov_frames
                        win = raw[-need:] if raw.shape[0] >= need else None
                    if win is not None:
                        next_carry = win.detach().cpu().float().clone()
                pixels = raw[drop:]
                if i > 0:
                    # Перекрытие идентично хвосту предыдущего чанка — отбрасываем
                    # ровно его пиксельную длину, длительность не меняется.
                    # The overlap equals the previous chunk tail — trim exactly
                    # its pixel length, duration stays unchanged.
                    pixels = pixels[ov_frames:]
                written = int(pixels.shape[0])
                if not have_chunk:
                    _run_coro_blocking(_encode_chunk(pixels, mp4_path, H3_FPS, int(crf)))
                done_frames += written
                del pixels, raw, decode_in
            chunk_paths.append(mp4_path)
            pbar.update(1)
            prev_ref = seg_ref
            carry_pixels = next_carry
            del seg_up
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _log(f"[seg {i + 1}/{len(plans)}] lat {start}:{end} (T={seg_t}) frames={seg_f} "
                 f"delivered={seg_f - (ov_frames if i > 0 else 0)} "
                 f"head={'vae' if carry_pixels is not None else 'raw'} "
                 f"time={time.time() - t0:.2f}s")
        # Общий латент собираем только по запросу графа: сшитый refine-видеолатент
        # + исходное аудио одним паком; без линка RAM остаётся O(1).
        # Build the common latent only on graph demand: stitched refined video +
        # source audio as one pack; unlinked RAM stays O(1).
        latent_out = None
        if _latent_output_used(prompt, unique_id):
            latent_out = _stitch_latent(run_dir, plans, ov_lat, t_total, audio_in)
        audio_out = None
        wav_path = None
        if audio_in is not None and audio_vae is not None:
            audio_out = self._decode_audio(audio_vae, audio_in)
            if audio_out is not None:
                wav_path = os.path.join(run_dir, "audio.wav")
                _run_coro_blocking(_encode_wav(audio_out["waveform"],
                                               audio_out["sample_rate"], wav_path))
        # Финальная сборка — только в temp: в output ничего не создаётся.
        # Final assembly lives only in temp: nothing is created in output.
        preview_path = os.path.join(run_dir, "preview.mp4")
        _run_coro_blocking(_assemble(chunk_paths, wav_path, preview_path))
        pbar.update(1)
        if audio_out is None:
            sr = audio_vae.audio_sample_rate if hasattr(audio_vae, "audio_sample_rate") else None
            audio_out = {"waveform": torch.zeros((1, 1, 1), dtype=torch.float32),
                         "sample_rate": sr or DEFAULT_AUDIO_SAMPLE_RATE}
        video_obj = VideoFromFile(preview_path) if VideoFromFile is not None else None
        if done_frames != expected_frames:
            logger.warning("%s frame count mismatch: delivered %d, source %d "
                           "(доставлено %d, источник %d)",
                           LOG_PREFIX, done_frames, expected_frames, done_frames, expected_frames)
        _log(f"DONE: {done_frames}/{expected_frames} frames "
             f"({done_frames / H3_FPS:.3f}s / {expected_frames / H3_FPS:.3f}s) -> {preview_path} | "
             f"total {time.time() - t_start:.2f}s")
        return (latent_out, audio_out, video_obj, preview_path)


NODE_CLASS_MAPPINGS = {
    "AGSoftMinimaxH3LatentUpscalerSegments": AGSoftMinimaxH3LatentUpscalerSegments,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftMinimaxH3LatentUpscalerSegments": "🎬🧊AGSoft Minimax H3 Latent Upscaler Segments",
}
"""
==============================================================================
AGSoft_H3_Ref2V.py
==============================================================================
Нода: 🎬AGSoft H3 Ref2V
Категория / Category: AGSoft/MiniMaxH3
Описание / Description:
Одна нода вместо связки «нативная MiniMax H3 Reference to Video + 📍AGSoft Add
Guide for MiniMax H3»: кодирует промпт с презентацией референсов (ref2va),
добавляет направляющие кадры/аудио в minimax_keyframes и отдаёт пустой
совместный AV-латент. Семплера, декода, шин цепи и калькулятора пресетов нет:
нода готовит кондиционирование для внешнего KSampler; размер и длительность
обычно приходят линками из 🎬AGSoft MiniMax Base.
---
One node instead of the "native MiniMax H3 Reference to Video + 📍AGSoft Add
Guide for MiniMax H3" pair: encodes the prompt with the reference presentation
(ref2va), adds guide frames/audio into minimax_keyframes and outputs an empty
joint AV latent. No sampler, no decode, no chain buses, no preset calculator:
the node prepares conditioning for an external KSampler; size and duration
usually arrive via links from 🎬AGSoft MiniMax Base.
Возможности / Features:
⚡ Рефы 1:1 с нативом: до 9 image, до 3 video (поток кадров IMAGE) с парными
   дорожками, до 3 audio; порядок презентации и теги <Picture i>/<Video k>/
   <Audio j> как в core; match/max, холст 768, выравнивание 17N+5
   Refs 1:1 with native: up to 9 image, up to 3 video (IMAGE frame stream)
   with paired soundtracks, up to 3 audio; presentation order and tags
   <Picture i>/<Video k>/<Audio j> as in core; match/max, 768 canvas, 17N+5
⚡ Гайды 0–16 как в Add Guide: Seconds через fps или Frames напрямую,
   -1 = последний кадр, клипы 17k+5, кроп аудио по FRAME_RESCALE,
   понятные двуязычные ошибки границ
   Guides 0-16 like Add Guide: Seconds via fps or Frames directly,
   -1 = last frame, 17k+5 clips, audio crop by FRAME_RESCALE,
   clear bilingual bounds errors
⚡ Слияние гайдов по индексу: image+audio на одном кадре = один ключ
   Guide merge by index: image+audio on one frame = a single key
⚡ vae/audio_vae опциональны (без них рефы кондиционируют только
   текст-энкодер); перепутанные сокеты VAE авто-корректируются с warning
   vae/audio_vae optional (without them refs only condition the text
   encoder); swapped VAE sockets auto-corrected with a warning
⚡ Динамические сокеты рефов (подключено+1) и гайдов по счётчику (JS)
   Dynamic ref sockets (connected+1) and guide sockets by counter (JS)
⚡ Автоскрытие пар seconds_i/frames_i по счётчику и position_mode (JS)
   Auto-hiding of seconds_i/frames_i pairs by counter and position_mode (JS)
⚡ Выходы width/height/total_frames/duration_seconds для нижестоящих нод
   width/height/total_frames/duration_seconds outputs for downstream nodes
⚡ Защитная нормализация ref_video: 5D→4D, диапазон 0..1, fallback get_pixels
   Defensive ref_video normalization: 5D→4D, 0..1 range, get_pixels fallback
Порядок сокетов / Socket order:
clip → vae → audio_vae → ref_image_N / ref_video_N / ref_video_audio_N /
ref_audio_N (подключено+1) → image_i / audio_i (по счётчику гайдов).
Порядок виджетов / Widget order:
width, height, length, ref_image_size, number_of_guides, position_mode, fps,
пары seconds_i/frames_i (видны только активные и своего режима), prompt внизу.
Выходы / Outputs:
positive — conditioning с minimax_refs и слитыми minimax_keyframes;
latent — пустой AV NestedTensor (видео 24ch + аудио 32ch);
width/height — фактический размер, кратный 32;
total_frames — кадры после выравнивания ВВЕРХ до 17N+5;
duration_seconds — total_frames / 24 (таймлайн H3 всегда 24).
Семантика гайдов / Guide semantics:
Seconds: индекс = round(sec * fps); fps — только конвертер, таймлайн 24.
Frames: индекс напрямую; -1 = последний кадр; выход за границы — ошибка.
Батч >=5 кадров режется ВНИЗ до 17k+5 и центрируется cover-crop.
Аудио гайда кропается до конца аудиодорожки латента.
Гайды с одинаковым индексом сливаются в один ключ (image+audio);
при двух image на одном индексе побеждает последний слот.
Seconds: index = round(sec * fps); fps is a converter only, timeline is 24.
Frames: index directly; -1 = last frame; out of bounds raises an error.
Batches >=5 frames trim DOWN to 17k+5 and center cover-crop.
Guide audio crops to the latent audio track end.
Guides sharing an index merge into one key (image+audio);
with two images on one index the last slot wins.
Отличия от натива / Differences from native:
округление ВВЕРХ до 32 и 17N+5; слияние ключей по индексу вместо append;
авто-коррекция перепутанных VAE; защитная нормализация потоков кадров.
Математика кодирования рефов и гайдов 1:1 с core.
Round UP to 32 and 17N+5; key merge by index instead of append;
swapped-VAE auto-correction; defensive frame-stream normalization.
Ref and guide encoding math is 1:1 with core.
JS / Frontend (web/js/ags_h3_ref2v.js):
четырёхканальное автоскрытие, динамические сокеты с восстановлением линков,
санация высоты только при смене видимости виджетов; ручной ресайз и
растяжение prompt остаются нативными; инфостроки нет сознательно.
Four-channel auto-hiding, dynamic sockets with link restore, height sanitize
only on visibility change; manual resize and prompt stretch stay native;
no info line on purpose.
Автор / Author: AGSoft
Дата / Date: 30.11.2026
==============================================================================
"""

import math
import logging
import torch
import comfy.utils
import comfy.audio
import comfy.model_management
import comfy.nested_tensor
import node_helpers

try:
    from comfy.ldm.minimax.model import FRAME_RESCALE
except Exception:
    #_audio latent fps / video fps: сколько аудио-токенов на пиксельный кадр
    #_audio latent fps / video fps: audio tokens per pixel frame
    FRAME_RESCALE = 40.0 / 24.0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
# print("[AGSoft H3 Ref2V] v11.30c loaded (detailed headers, native Ref2V + merged guides)")

FPS = 24
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
MAX_RESOLUTION = 16384
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_GUIDES = 16
LOG_PREFIX = "[AGSoft H3 Ref2V]"


def _tip(en: str, ru: str) -> str:
    """Двуязычный тултип / Bilingual tooltip."""
    return en + "\n---\n" + ru


def fit_to_multiple(value: int, multiple: int = 32) -> int:
    """Округляет ВВЕРХ до кратного / Rounds UP to a multiple."""
    return ((value + multiple - 1) // multiple) * multiple


def fit_length_to_17n5(value: int) -> int:
    """Выравнивает ВВЕРХ до 17N+5 / Aligns UP to 17N+5."""
    v = max(5, int(value))
    return v + (5 - v % 17) % 17


def video_latent_t(frame_count: int) -> int:
    """Temporal-размер видео-латента H3 / H3 video latent temporal size."""
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def _resize(image: torch.Tensor, width: int, height: int, crop: str) -> torch.Tensor:
    """Ресайз тензора lanczos / Resize image tensor with lanczos."""
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _empty_av_latent(width: int, height: int, length: int) -> tuple:
    """Пустой совместный AV-латент H3 / Empty joint H3 AV latent."""
    frame_count = fit_length_to_17n5(length)
    latent_t = video_latent_t(frame_count)
    audio_t = round(frame_count / FPS * AUDIO_LATENT_FPS)
    video = torch.zeros([1, 24, latent_t, height // 16, width // 16],
                        device=comfy.model_management.intermediate_device())
    audio = torch.zeros([1, 32, 2, audio_t],
                        device=comfy.model_management.intermediate_device())
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}, frame_count


def _vae_kind(vae) -> str:
    """'audio' или 'video' по классу модели / 'audio' or 'video' by model class."""
    if vae is None:
        return None
    fsm = vae.first_stage_model if hasattr(vae, "first_stage_model") else None
    if fsm is None:
        return None
    tag = (type(fsm).__name__ + " " + str(type(fsm).__module__)).lower()
    return "audio" if "audio" in tag else "video"


def _sort_vaes(vae, audio_vae) -> tuple:
    """Ставит VAE по сокетам, даже если перепутали / Fixes swapped VAE sockets."""
    if _vae_kind(vae) == "audio" and _vae_kind(audio_vae) != "audio":
        logger.warning("%s VAE sockets were swapped, auto-corrected", LOG_PREFIX)
        return audio_vae, vae
    return vae, audio_vae


def _video_latent(vae, pixels: torch.Tensor) -> torch.Tensor:
    """Кодирует пиксели видео-VAE с проверкой типа / Encodes via video VAE, kind-checked."""
    if _vae_kind(vae) != "video":
        raise ValueError("Image encoding needs the VIDEO VAE in the vae socket / "
                         "для изображений нужен VIDEO VAE в сокете vae")
    return vae.encode(pixels)


def _norm_waveform(wav: torch.Tensor) -> torch.Tensor:
    """Нормализует волну к [B, C, T] / Normalizes wave to [B, C, T]."""
    wav = wav.detach().cpu().float()
    if wav.dim() == 1:
        wav = wav.view(1, 1, -1)
    elif wav.dim() == 2:
        wav = wav.unsqueeze(1)
    elif wav.dim() > 3:
        wav = wav.reshape(-1, wav.shape[-2], wav.shape[-1])
    return wav.clamp(-1.0, 1.0)


def _encode_ref_audio(audio_vae, audio: dict) -> tuple:
    """Ресемпл + кодирование в 32ch латент / Resample + encode into a 32ch latent."""
    if _vae_kind(audio_vae) != "audio":
        raise ValueError("Reference audio needs the AUDIO VAE in the audio_vae socket / "
                         "для референс-аудио нужен AUDIO VAE в сокете audio_vae")
    waveform = _norm_waveform(audio["waveform"])
    sr = int(audio.get("sample_rate", 44100))
    vae_sr = audio_vae.audio_sample_rate if hasattr(audio_vae, "audio_sample_rate") else 32000
    if sr != vae_sr:
        waveform = comfy.audio.resample(waveform, sr, vae_sr)
    if waveform.shape[-1] < 1:
        waveform = torch.zeros((*waveform.shape[:-1], vae_sr), dtype=waveform.dtype)
    z = audio_vae.encode(waveform[:1].movedim(1, -1))
    return z, z.shape[-1]


def _video_to_frames(video) -> torch.Tensor:
    """Приводит вход к [F, H, W, C] / Normalizes input to [F, H, W, C]."""
    t = None
    if isinstance(video, torch.Tensor):
        t = video
    elif hasattr(video, "get_pixels"):
        t = video.get_pixels()
    if t is None:
        raise TypeError(f"Unsupported ref_video input type: {type(video).__name__}")
    if t.dim() == 5:
        t = t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])
    t = t.detach().cpu()
    if t.dtype != torch.float32:
        t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    return t


def adapt_canvas(width: int, height: int) -> tuple:
    """Холст референс-видео 768 / Reference video canvas 768."""
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE
    else:
        nom_w, nom_h = BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio
    if nom_w * nom_h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(CANVAS_MULTIPLE, round(nom_w / CANVAS_MULTIPLE) * CANVAS_MULTIPLE),
            max(CANVAS_MULTIPLE, round(nom_h / CANVAS_MULTIPLE) * CANVAS_MULTIPLE))


def _guide_frames(image: torch.Tensor) -> int:
    """Кадры гайда: одиночный или клип 17k+5 / Guide frames: single or 17k+5 clip."""
    n = image.shape[0]
    if n < 5:
        return 1
    while n % 17 != 5:
        n -= 1
    return n


def _build_refs(width: int, height: int, vae, audio_vae, refs: dict,
                ref_image_size: str, frame_count: int) -> tuple:
    """Презентация референсов 1:1 с нативом / Reference presentation 1:1 with native."""
    ref_items, ref_blocks = [], []
    for i in range(MAX_REF_IMAGES):
        img = refs.get(f"ref_image_{i}")
        if img is None:
            continue
        h, w = img.shape[1], img.shape[2]
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((width * height) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(img[:1], tw, th, "disabled")
        ref_items.append({"type": "image", "data": resized})
        if vae is not None:
            z = _video_latent(vae, resized)
            ref_blocks.append({"kind": "image", "latent_h": th // 16,
                               "latent_w": tw // 16, "latent": z})
    for i in range(MAX_REF_VIDEOS):
        video_frames = refs.get(f"ref_video_{i}")
        if video_frames is None:
            continue
        soundtrack = refs.get(f"ref_video_audio_{i}")
        video_frames = _video_to_frames(video_frames)
        vh, vw = video_frames.shape[1], video_frames.shape[2]
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        frames = _resize(video_frames, cw, ch, "disabled")
        if frames.shape[0] > frame_count:
            frames = frames[:frame_count]
        n = frames.shape[0]
        if n < 5:
            raise ValueError("Ref videos need at least 5 frames / минимум 5 кадров")
        while n % 17 != 5:
            n -= 1
        frames = frames[:n]
        if soundtrack is not None:
            ref_items.append({"type": "audio"})
        sample_idx = list(range(0, frames.shape[0], FPS // 2))
        ref_items.append({"type": "video", "data": frames[sample_idx],
                          "timestamps": [k / 2.0 for k in range(len(sample_idx))]})
        if vae is None:
            continue
        z = _video_latent(vae, frames)
        audio_latent, ref_audio_t = (None, 0)
        if soundtrack is not None and audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
        ref_blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                           "latent_t": z.shape[2], "latent_h": ch // 16,
                           "latent_w": cw // 16, "ref_audio_t": ref_audio_t,
                           "latent": z, "audio_latent": audio_latent})
    for i in range(MAX_REF_AUDIOS):
        audio = refs.get(f"ref_audio_{i}")
        if audio is None:
            continue
        ref_items.append({"type": "audio"})
        if audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, audio)
            ref_blocks.append({"kind": "audio", "ref_audio_t": ref_audio_t,
                               "audio_latent": audio_latent})
    return ref_items, ref_blocks


def _apply_guides(width: int, height: int, fc: int, audio_t: int, vae, audio_vae,
                  count: int, mode: str, fps: float, slots: dict) -> list:
    """Мульти-гайды со слиянием по индексу / Multi guides merged by frame index."""
    merged = {}
    for i in range(1, count + 1):
        img = slots.get(f"image_{i}")
        aud = slots.get(f"audio_{i}")
        if img is None and aud is None:
            continue
        if mode == "Seconds":
            value = float(slots.get(f"seconds_{i}") or 0.0)
            fi = -1 if value < 0 else int(round(value * fps))
        else:
            value = int(slots.get(f"frames_{i}") or 0)
            fi = -1 if value < 0 else value
        resolved = fi if fi >= 0 else fc + fi
        gf = _guide_frames(img) if img is not None else 1
        if resolved < 0 or resolved + gf > fc:
            raise ValueError(f"guide #{i}: frame {resolved} + {gf} outside {fc} / "
                             f"гайд #{i}: кадр {resolved} + {gf} вне {fc}")
        kf = merged.get(resolved)
        if kf is None:
            kf = {"resolved_frame_index": resolved}
            merged[resolved] = kf
        if img is not None:
            if vae is None:
                raise ValueError(f"guide #{i}: image needs the VIDEO VAE / "
                                 f"гайд #{i}: изображению нужен VIDEO VAE")
            kf["latent"] = _video_latent(vae, _resize(img[:gf], width, height, "center"))
        if aud is not None:
            if audio_vae is None:
                raise ValueError(f"guide #{i}: audio needs the AUDIO VAE / "
                                 f"гайд #{i}: аудио требует AUDIO VAE")
            z, rt = _encode_ref_audio(audio_vae, aud)
            max_rt = math.floor(audio_t - FRAME_RESCALE * resolved)
            if max_rt < 1:
                raise ValueError(f"guide #{i}: frame {resolved} past audio track end / "
                                 f"гайд #{i}: кадр {resolved} за концом аудиодорожки")
            if rt > max_rt:
                z = z[..., :max_rt].clone()
            kf["audio_latent"] = z
    return list(merged.values())


def _log_keyframes(keyframes: list, tag: str) -> None:
    """Диагностика индексов и наличия image/audio / Diagnostics of indices and img/aud."""
    summary = []
    for kf in keyframes:
        flags = ("img" if "latent" in kf else "---") + "/" + \
                ("aud" if "audio_latent" in kf else "---")
        summary.append(f"{kf.get('resolved_frame_index')}:{flags}")
    logger.info("%s keyframes: %s", tag, ", ".join(summary) if summary else "none")


def _guide_widgets() -> dict:
    """Виджеты группы гайдов / Guide group widgets."""
    out = {
        "number_of_guides": ("INT", {"default": 0, "min": 0, "max": MAX_GUIDES, "step": 1,
            "tooltip": _tip(
                "How many guide slots are active (0 = none); slots hold image/audio pairs.",
                "Сколько слотов гайдов активно (0 = нет); слоты держат пары image/audio.")}),
        "position_mode": (["Seconds", "Frames"], {"default": "Seconds", "tooltip": _tip(
            "Guide position: Seconds via fps or Frames directly; -1 = last frame.",
            "Позиция гайдов: Seconds через fps или Frames напрямую; -1 = последний кадр.")}),
        "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5,
            "tooltip": _tip(
                "FPS only for guide seconds-to-frames conversion; the H3 timeline stays 24.",
                "FPS только для перевода секунд гайдов в кадры; таймлайн H3 всегда 24.")}),
    }
    for i in range(1, MAX_GUIDES + 1):
        out[f"seconds_{i}"] = ("FLOAT", {"default": 0.0, "min": -1.0, "max": 3600.0,
            "step": 0.05, "tooltip": _tip(
                f"Position of guide #{i} in seconds, -1 = last frame.",
                f"Позиция направляющей #{i} в секундах, -1 = последний кадр.")})
        out[f"frames_{i}"] = ("INT", {"default": 0, "min": -1, "max": 9999, "step": 1,
            "tooltip": _tip(
                f"Position of guide #{i} in frames, -1 = last frame.",
                f"Позиция направляющей #{i} в кадрах, -1 = последний кадр.")})
    return out


class AGSoft_H3_Ref2V:
    """🎬 Нативный Ref2V + гайды в одной ноде / Native Ref2V + guides in one node."""
    CATEGORY = "AGSoft/MiniMaxH3"
    FUNCTION = "main"
    WEB_DIRECTORY = "./web"
    DESCRIPTION = (
        "Native MiniMax H3 Reference to Video analogue plus the Add Guide group: "
        "ref2va conditioning and an empty joint AV latent, no sampler/decode. "
        "Refs: <Picture i>, <Video k>, <Audio j>; guides merge by frame index.\n"
        "---\n"
        "Аналог нативной MiniMax H3 Reference to Video плюс группа Add Guide: "
        "кондиционирование ref2va и пустой совместный AV-латент, без семплера/декода. "
        "Рефы: <Picture i>, <Video k>, <Audio j>; гайды сливаются по индексу кадра."
    )

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "clip": ("CLIP", {"tooltip": _tip(
                "CLIP / text encoder (Qwen3-VL for H3). Encodes the prompt with the "
                "reference presentation (minimax_ref_items).",
                "CLIP / текст-энкодер (Qwen3-VL для H3). Кодирует промпт с презентацией "
                "референсов (minimax_ref_items).")}),
            "width": ("INT", {"default": 1344, "min": 32, "max": MAX_RESOLUTION, "step": 32,
                "tooltip": _tip("Frame width in px, multiple of 32.",
                                "Ширина кадра в px, кратна 32.")}),
            "height": ("INT", {"default": 768, "min": 32, "max": MAX_RESOLUTION, "step": 32,
                "tooltip": _tip("Frame height in px, multiple of 32.",
                                "Высота кадра в px, кратна 32.")}),
            "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17,
                "tooltip": _tip(
                    "Frame count at 24 fps, aligned UP to 17N+5 (124 = ~5s).",
                    "Число кадров при 24 fps, выравнивание ВВЕРХ до 17N+5 (124 = ~5с).")}),
            "ref_image_size": (["match", "max"], {"default": "match", "tooltip": _tip(
                "match = down-only to the generation area; max = 2048px short edge, slower.",
                "match = только вниз до площади генерации; max = короткая сторона 2048px, медленнее.")}),
        }
        required.update(_guide_widgets())
        required["prompt"] = ("STRING", {"default": "", "multiline": True, "tooltip": _tip(
            "Text prompt; refs addressed as <Picture i>, <Video k>, <Audio j>.",
            "Текстовый промпт; рефы адресуются как <Picture i>, <Video k>, <Audio j>.")})
        optional = {
            "vae": ("VAE", {"tooltip": _tip(
                "Video VAE. OPTIONAL: without it refs only condition the text encoder.",
                "Видео-VAE. ОПЦИОНАЛЕН: без него рефы кондиционируют только текст-энкодер.")}),
            "audio_vae": ("VAE", {"tooltip": _tip(
                "Audio VAE. OPTIONAL: without it reference audio only conditions the text encoder.",
                "Аудио-VAE. ОПЦИОНАЛЕН: без него референс-аудио кондиционирует только текст-энкодер.")}),
        }
        for i in range(MAX_REF_IMAGES):
            optional[f"ref_image_{i}"] = ("IMAGE", {"tooltip": _tip(
                f"Reference image #{i + 1} -> <Picture {i + 1}>.",
                f"Референс-изображение #{i + 1} -> <Picture {i + 1}>.")})
        for i in range(MAX_REF_VIDEOS):
            optional[f"ref_video_{i}"] = ("IMAGE", {"tooltip": _tip(
                f"Reference video #{i + 1} as frame stream (IMAGE) -> <Video {i + 1}>.",
                f"Референс-видео #{i + 1} потоком кадров (IMAGE) -> <Video {i + 1}>.")})
            optional[f"ref_video_audio_{i}"] = ("AUDIO", {"tooltip": _tip(
                f"Soundtrack paired with ref_video_{i}.",
                f"Дорожка, парная с ref_video_{i}.")})
        for i in range(MAX_REF_AUDIOS):
            optional[f"ref_audio_{i}"] = ("AUDIO", {"tooltip": _tip(
                f"Standalone reference audio #{i + 1} (voice/timbre).",
                f"Отдельный референс-аудио #{i + 1} (голос/тембр).")})
        for i in range(1, MAX_GUIDES + 1):
            optional[f"image_{i}"] = ("IMAGE", {"tooltip": _tip(
                f"Guide image/clip #{i}; batches >=5 frames become 17k+5 clips.",
                f"Направляющее изображение/клип #{i}; батчи >=5 кадров становятся клипами 17k+5.")})
            optional[f"audio_{i}"] = ("AUDIO", {"tooltip": _tip(
                f"Guide audio #{i} (needs audio_vae).",
                f"Направляющее аудио #{i} (нужен audio_vae).")})
        return {"required": required, "optional": optional}

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        n = kwargs.get("number_of_guides", 0)
        if n is not None and not (0 <= int(n) <= MAX_GUIDES):
            return f"number_of_guides out of range 0..{MAX_GUIDES}: {n}"
        return True

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "INT", "INT", "FLOAT")
    RETURN_NAMES = ("positive", "latent", "width", "height", "total_frames", "duration_seconds")
    OUTPUT_TOOLTIPS = (
        _tip("Conditioning with minimax_refs and merged minimax_keyframes guides.",
             "Conditioning с minimax_refs и слитыми гайдами minimax_keyframes."),
        _tip("Empty joint AV latent: video 24ch + audio 32ch NestedTensor.",
             "Пустой совместный AV-латент: видео 24ch + аудио 32ch NestedTensor."),
        _tip("Generation frame width, multiple of 32.", "Ширина кадра генерации, кратна 32."),
        _tip("Generation frame height, multiple of 32.", "Высота кадра генерации, кратна 32."),
        _tip("Total frame count aligned to 17N+5.", "Общее число кадров, выровненное до 17N+5."),
        _tip("Exact clip duration in seconds (total_frames / 24).",
             "Точная длительность клипа в секундах (total_frames / 24)."),
    )

    def main(self, width: int, height: int, length: int, ref_image_size: str,
             number_of_guides: int, position_mode: str, fps: float, prompt: str,
             clip, vae=None, audio_vae=None, **slots) -> tuple:
        vae, audio_vae = _sort_vaes(vae, audio_vae)
        width = max(CANVAS_MULTIPLE, fit_to_multiple(int(width)))
        height = max(CANVAS_MULTIPLE, fit_to_multiple(int(height)))
        latent, frame_count = _empty_av_latent(width, height, int(length))
        audio_t = round(frame_count / FPS * AUDIO_LATENT_FPS)
        ref_items, ref_blocks = _build_refs(width, height, vae, audio_vae,
                                            slots, ref_image_size, frame_count)
        tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if ref_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": ref_blocks})
        keyframes = _apply_guides(width, height, frame_count, audio_t, vae, audio_vae,
                                  int(number_of_guides), position_mode, float(fps), slots)
        if keyframes:
            _log_keyframes(keyframes, LOG_PREFIX)
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})
        return (cond, latent, width, height, frame_count, frame_count / 24.0)


NODE_CLASS_MAPPINGS = {
    "AGSoft_H3_Ref2V": AGSoft_H3_Ref2V,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoft_H3_Ref2V": "🎬AGSoft H3 Ref2V",
}
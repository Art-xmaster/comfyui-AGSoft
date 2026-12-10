"""
==============================================================================
AGSoft_H3_Ref2V_Movie_Scene.py
==============================================================================
Нода / Node: 🎬AGSoft H3 Ref2V Movie Scene
Версия / Version: v12.11
Автор / Author: AGSoft
Дата / Date: 11.12.2026
------------------------------------------------------------------------------
Описание / Description:
EN:
 One node per scene of a MiniMax H3 Ref2V movie; a chain of identical nodes is
 the film. Five optional buses carry the shared state (model, encoded refs,
 sampler/decode params, resources with the film timeline and seam anchor,
 previous scene latent); any bus can be overridden locally. Duration is the
 NEW part: the sampled window is new + carried overlap + the geiru tail when
 ANOTHER SCENE continues this one. An upscaler reading the latent output is
 not a continuation. geiru_drop is a FILM-LEVEL flag: set on the first scene
 and inherited through chain_base by every link. The film timeline is counted
 in WHOLE DELIVERED FRAMES, never in accumulated seconds, so the song cannot
 drift against the picture. The previous tail is carried bit-exactly: masked
 splices it into the target head under a zero noise mask on video and audio,
 and the NEW part gets its own timeline-locked audio keyframe anchored where
 the held sound ends. Colour cannot ratchet: the seam anchor compares the RAW
 decode of the carried head with the RAW decode of the previous scene tail, so
 its gain stays near 1; the slow model drift is treated by a bounded pull
 towards the FROZEN scene-1 palette reference with clamped gain and offset, a
 drift gate, partial strength and a per-frame rollback. The latent output is
 ALWAYS the full window: a carried head occupies 5k+2 latent steps, so cutting
 it would leave the remainder off phase — delivery trimming of an upscaled
 scene belongs to H3 Movie Assemble. stitched_audio is universal: the song cut
 to the film length when source_audio is linked, otherwise the accumulated
 generated soundtrack. The info output dumps every widget value, the effective
 value actually used, where each came from (bus or local widget) and which
 sockets are connected, so a mis-set scene is visible without guessing.
RU:
 Одна нода — одна сцена фильма MiniMax H3 Ref2V; цепочка одинаковых нод и есть
 фильм. Пять опциональных шин несут общее (модель, закодированные рефы,
 параметры семплера/декода, ресурсы с таймлайном фильма и якорем стыка, латент
 предыдущей сцены); любую шину можно переопределить локально. Длительность —
 НОВАЯ часть: окно = новое + перекрытие + geiru-хвост, когда эту сцену
 продолжает ДРУГАЯ СЦЕНА. Апскейлер, читающий выход латента, продолжением не
 является. geiru_drop — флаг УРОВНЯ ФИЛЬМА: ставится на первой сцене и
 наследуется по chain_base всеми звеньями. Таймлайн фильма считается в ЦЕЛЫХ
 ДОСТАВЛЕННЫХ КАДРАХ, а не в накопленных секундах, поэтому песня не может
 уплыть относительно картинки. Хвост прошлой сцены переносится побитово:
 masked вклеивает его в голову таргета под нулевой noise-маской на видео и
 аудио, а НОВАЯ часть получает свой привязанный к таймлайну аудио-кейфрейм там,
 где заканчивается запертый звук. Цвет не уходит в храповик: якорь стыка
 сравнивает СЫРОЙ декод перенесённой головы с СЫРЫМ декодом хвоста предыдущей
 сцены, поэтому его усиление около 1; медленный модельный дрейф лечит
 ограниченная подтяжка к ЗАМОРОЖЕННОМУ эталону палитры сцены 1 с клампами
 усиления и сдвига, порогом дрейфа, частичной силой и покадровым откатом.
 Выход latent ВСЕГДА полное окно: перенесённая голова занимает 5k+2
 латент-шагов, поэтому её срез оставил бы остаток вне фазы — обрезка доставки
 апскейленной сцены принадлежит H3 Movie Assemble. stitched_audio универсален:
 срез песни по длине фильма при подключённом source_audio, иначе накопленный
 сгенерированный звук. Выход info отдаёт все значения виджетов, фактически
 применённые значения, источник каждого (шина или локальный виджет) и список
 подключённых сокетов, поэтому неверно выставленную сцену видно без догадок.
Возможности / Features:
⚡ info dumps widgets + effective + source of each + connected sockets
 info отдаёт виджеты + применённое + источник каждого + подключённые сокеты
⚡ color_strength next to color_stabilize: mode and its strength read together
 color_strength рядом с color_stabilize: режим и его сила читаются вместе
⚡ Bounded pull to the frozen reference: gain 1.08, offset 0.040, drift gate
 Ограниченная подтяжка к эталону: усиление 1.08, сдвиг 0.040, порог дрейфа
⚡ Per-frame rollback: a frame changing more than 0.060 returns to the source
 Покадровый откат: кадр с изменением больше 0.060 возвращается к источнику
⚡ No colour ratchet: the seam anchor compares RAW decode on both sides
 Нет цветового храповика: якорь стыка сравнивает СЫРОЙ декод с обеих сторон
⚡ Continuation means another SCENE: an upscaler never reserves a geiru tail
 Продолжение — это другая СЦЕНА: апскейлер не резервирует geiru-хвост
⚡ Whole-frame film timeline: the song cannot drift against the picture
 Кадровый таймлайн фильма: песня не может уплыть относительно картинки
⚡ Timeline-locked audio keyframe on the NEW part: real lip sync, not a cover
 Привязанный к таймлайну аудио-кейфрейм на НОВУЮ часть: липсинк, а не кавер
⚡ Universal stitched_audio: song for lip sync, generated sound for plain runs
 Универсальный stitched_audio: песня для липсинка, генерация для обычных прогонов
⚡ Bit-exact latent carry, warm lead-in decode, full-window latent output
 Побитовый перенос латента, тёплый lead-in декод, латент всегда полным окном
==============================================================================
"""

import re
import json
import math
import time
import logging

import torch

import comfy.utils
import comfy.audio
import comfy.sample
import comfy.samplers
import comfy.model_management
import comfy.nested_tensor
import node_helpers
from nodes import common_ksampler

try:
    from comfy.ldm.minimax.model import FRAME_PER_TOKEN, FRAME_RESCALE
except ImportError:
    FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
    FRAME_RESCALE = 5.0 / 3.0

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# print("[AGSoft H3 Ref2V Movie Scene] v12.11 loaded (color_strength in group, full info dump)")

FPS = 24
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
REF_IMAGE_SHORT_EDGE = 2048
CYCLE_FRAMES = 17
CYCLE_LATENTS = 5
GEIRU_FRAMES = 17
LEADIN_LATENTS = 5
MAX_REF_IMAGES = 9
MAX_REF_VIDEOS = 3
MAX_REF_AUDIOS = 3
MAX_GUIDES = 8
PLACEHOLDER_SIZE = 64
DEFAULT_AUDIO_SAMPLE_RATE = 32000
LOG_PREFIX = "[AGSoft H3 Movie Scene]"
CACHE_LIMIT = 8
STATS_EPS = 1e-5
SEAM_GAIN_LIMIT = 1.25
SEAM_SHIFT_LIMIT = 0.12
PULL_GAIN_LIMIT = 1.08
PULL_SHIFT_LIMIT = 0.040
MIN_DRIFT = 0.008
MAX_FRAME_CHANGE = 0.060
SCENE_CLASS = "AGSoftH3Ref2VMovieScene"

MODEL_BUS = "AGS_MOVIE_MODEL"
REFS_BUS = "AGS_MOVIE_REFS"
ADV_BUS = "AGS_MOVIE_ADV"
BASE_BUS = "AGS_MOVIE_BASE"
LATENT_BUS = "AGS_MOVIE_LATENT"

OUT_LATENT_BUS = 4
OUT_LATENT_PLAIN = 6

PRESET_LIST = [
    "512×512 (1:1)", "768×768 (1:1)", "1024×1024 (1:1)", "1280×1280 (1:1)",
    "576×384 (3:2)", "768×512 (3:2)", "960×640 (3:2)", "1152×768 (3:2)",
    "1536×1024 (3:2)", "640×480 (4:3)", "768×576 (4:3)", "1024×768 (4:3)",
    "1280×960 (4:3)", "1536×1152 (4:3)", "640×352 (16:9)", "768×448 (16:9)",
    "896×512 (16:9)", "1024×576 (16:9)", "1280×704 (16:9)", "1536×864 (16:9)",
    "1920×1088 (16:9)", "2048×1152 (16:9)",
]
ASPECT_RATIOS = ["1:1", "3:2", "2:3", "4:3", "3:4", "16:9", "9:16", "21:9", "9:21"]

_SAMPLE_CACHE = {}


def _T(en: str, ru: str) -> str:
    """Двуязычный тултип / Bilingual tooltip."""
    return en + "\n---\n" + ru


def fit_to_multiple(value: int, multiple: int = CANVAS_MULTIPLE) -> int:
    return ((int(value) + multiple - 1) // multiple) * multiple


def align_frames(value: int) -> int:
    """Длина клипа H3: 17N+5 / H3 clip length: 17N+5."""
    v = max(5, int(value))
    return v + (5 - v % CYCLE_FRAMES) % CYCLE_FRAMES


def _pixel_frames(t: int) -> int:
    """Пиксельные кадры для T латент-шагов / Pixel frames for T latent steps."""
    t = max(0, int(t))
    cycles, rem = divmod(t, CYCLE_LATENTS)
    return cycles * CYCLE_FRAMES + (0, 1, 5, 9, 13)[rem]


def latent_t(frames: int) -> int:
    fc = align_frames(frames)
    return 2 if fc <= 5 else ((fc - 5) // CYCLE_FRAMES) * CYCLE_LATENTS + 2


def _carry_steps(frames: int) -> int:
    """Шаги переноса: всегда 5k+2, иначе старт хвоста уйдёт с фазы 0.
    Carry steps: always 5k+2, otherwise the tail start leaves phase 0."""
    steps = latent_t(frames)
    while steps > 2 and steps % CYCLE_LATENTS != 2:
        steps -= 1
    return max(2, steps)


def _samples_at(frames: int, sr: int) -> int:
    """Сэмплы для целого числа кадров фильма / Samples for a whole film frame count."""
    return max(1, int(round(int(frames) * int(sr) / FPS)))


def _continued_by_scene(prompt, unique_id) -> bool:
    """Продолжает ли мою сцену ДРУГАЯ СЦЕНА, а не апскейлер или сейвер.
    Does another SCENE continue mine, not an upscaler or a saver."""
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    me = str(unique_id)
    for nid, node in prompt.items():
        if str(nid) == me or not isinstance(node, dict):
            continue
        if node.get("class_type") != SCENE_CLASS:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        for key in ("chain_latent", "latent"):
            val = inputs.get(key)
            if (isinstance(val, (list, tuple)) and len(val) == 2
                    and str(val[0]) == me):
                return True
    return False


def _resize(image: torch.Tensor, width: int, height: int, crop: str) -> torch.Tensor:
    samples = image[..., :3].movedim(-1, 1)
    samples = comfy.utils.common_upscale(samples, width, height, "lanczos", crop)
    return samples.movedim(1, -1)


def _to_frames(img: torch.Tensor) -> torch.Tensor:
    if img.dim() == 5:
        b, f, h, w, c = img.shape
        return img.reshape(b * f, h, w, c)
    return img


def _video_to_frames(video) -> torch.Tensor:
    """Реф-видео: тензор или объект с get_pixels / tensor or get_pixels object."""
    t = None
    if isinstance(video, torch.Tensor):
        t = video
    elif hasattr(video, "get_pixels"):
        t = video.get_pixels()
    if t is None:
        raise TypeError(f"Unsupported ref_video type: {type(video).__name__}")
    if t.dim() == 5:
        t = t.reshape(t.shape[0] * t.shape[1], *t.shape[2:])
    t = t.detach().cpu()
    if t.dtype != torch.float32:
        t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    return t


def adapt_canvas(width: int, height: int) -> tuple:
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


def _calc_size(mode, preset, invert, custom_width, custom_height,
               megapixels_value, aspect_ratio) -> tuple:
    if mode == "Preset":
        m = re.search(r"(\d+)\D+(\d+)", str(preset))
        w, h = (int(m.group(1)), int(m.group(2))) if m else (1280, 704)
    elif mode == "Custom":
        w, h = int(custom_width), int(custom_height)
    else:
        wr, hr = map(int, str(aspect_ratio).split(":"))
        x = math.sqrt(float(megapixels_value) * 1_000_000 / (wr * hr))
        w, h = round(wr * x), round(hr * x)
    if invert:
        w, h = h, w
    return max(64, fit_to_multiple(w)), max(64, fit_to_multiple(h))


def _vae_kind(vae) -> str:
    if vae is None:
        return None
    fsm = vae.first_stage_model if hasattr(vae, "first_stage_model") else None
    if fsm is None:
        return None
    tag = (type(fsm).__name__ + " " + str(type(fsm).__module__)).lower()
    return "audio" if "audio" in tag else "video"


def _sort_vaes(vae, audio_vae) -> tuple:
    if _vae_kind(vae) == "audio" and _vae_kind(audio_vae) != "audio":
        logger.warning("%s VAE sockets were swapped, auto-corrected", LOG_PREFIX)
        return audio_vae, vae
    return vae, audio_vae


def _video_latent(vae, pixels: torch.Tensor) -> torch.Tensor:
    if _vae_kind(vae) != "video":
        raise ValueError("Image encoding needs the VIDEO VAE in the vae socket / "
                         "для изображений нужен VIDEO VAE в сокете vae")
    return vae.encode(pixels)


def _norm_waveform(wav: torch.Tensor) -> torch.Tensor:
    wav = wav.detach().cpu().float()
    if wav.dim() == 1:
        wav = wav.view(1, 1, -1)
    elif wav.dim() == 2:
        wav = wav.unsqueeze(1)
    elif wav.dim() > 3:
        wav = wav.reshape(-1, wav.shape[-2], wav.shape[-1])
    return wav.clamp(-1.0, 1.0)


def _resample(wav: torch.Tensor, src_sr: int, dst_sr: int) -> torch.Tensor:
    if int(src_sr) == int(dst_sr):
        return wav
    return comfy.audio.resample(wav, int(src_sr), int(dst_sr))


def _fit_len(wav: torch.Tensor, want: int) -> torch.Tensor:
    """Ровно want сэмплов: недостача добивается тишиной, излишек режется.
    Exactly want samples: pad with silence, trim the excess."""
    have = int(wav.shape[-1])
    if have == want:
        return wav
    if have > want:
        return wav[..., :want].contiguous()
    pad = torch.zeros((*wav.shape[:-1], want - have), dtype=wav.dtype)
    return torch.cat([wav, pad], dim=-1)


def _encode_ref_audio(audio_vae, audio: dict) -> tuple:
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
    return z, int(z.shape[-1])


def _audio_dict(piece: torch.Tensor, sr: int) -> dict:
    return {"waveform": piece, "sample_rate": int(sr)}


def _silence(samples: int, sr: int) -> dict:
    return _audio_dict(torch.zeros(1, 1, max(1, int(samples))), sr)


def _gen_audio_silence(audio_vae) -> dict:
    sr = audio_vae.audio_sample_rate if hasattr(audio_vae, "audio_sample_rate") else None
    return {"waveform": torch.zeros((1, 1, 1), dtype=torch.float32),
            "sample_rate": int(sr) if sr else DEFAULT_AUDIO_SAMPLE_RATE}


def _placeholder_image() -> torch.Tensor:
    return torch.zeros((1, PLACEHOLDER_SIZE, PLACEHOLDER_SIZE, 3), dtype=torch.float32)


def _wave_slice(wav: torch.Tensor, start: int, want: int) -> tuple:
    """Сэмпл-точный срез от целого смещения / Sample-accurate slice from an int offset."""
    n = int(wav.shape[-1])
    a = max(0, int(start))
    if a >= n:
        return torch.zeros((*wav.shape[:-1], want), dtype=wav.dtype), True
    piece = wav[..., a:min(a + want, n)]
    padded = int(piece.shape[-1]) < want
    return _fit_len(piece, want), padded


def _split_av(latent: dict, name: str) -> tuple:
    if not isinstance(latent, dict) or "samples" not in latent:
        raise ValueError(f"{name}: expected a LATENT dict with 'samples' / "
                         f"{name}: ожидался словарь LATENT с ключом 'samples'")
    samples = latent["samples"]
    nested = bool(samples.is_nested) if hasattr(samples, "is_nested") else False
    if nested:
        members = list(samples.unbind())
        if len(members) != 2:
            raise ValueError(f"{name}: AV pack must contain [video, audio] / "
                             f"{name}: AV-пак должен содержать [video, audio]")
        return members[0], members[1]
    if torch.is_tensor(samples):
        return samples, None
    raise TypeError(f"{name}: unsupported samples type / неподдерживаемый тип samples")


def _validate_video(video: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.is_tensor(video) or not video.is_floating_point():
        raise TypeError(f"{name}: video latent must be a float tensor / "
                        f"{name}: видеолатент должен быть float-тензором")
    if video.ndim == 4 and video.shape[1] == 32:
        raise ValueError(f"{name}: an audio member is connected as video / "
                         f"{name}: аудио-член подключён как видео")
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(f"{name}: video latent must be Bx24xTxHxW, got {tuple(video.shape)} / "
                         f"{name}: видеолатент должен быть Bx24xTxHxW, получено {tuple(video.shape)}")
    if video.shape[0] != 1:
        raise ValueError(f"{name}: batch size must be 1 / {name}: размер батча должен быть 1")
    return video


def _empty_av(width: int, height: int, frames: int) -> dict:
    device = comfy.model_management.intermediate_device()
    video = torch.zeros([1, 24, latent_t(frames), height // 16, width // 16], device=device)
    audio = torch.zeros([1, 32, 2, round(frames / FPS * AUDIO_LATENT_FPS)], device=device)
    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def _guide_frames(image: torch.Tensor) -> int:
    n = int(image.shape[0])
    if n < 5:
        return 1
    while n % CYCLE_FRAMES != 5:
        n -= 1
    return n


def _build_refs(width, height, vae, audio_vae, slots, ref_image_size, frames) -> tuple:
    """Презентация референсов 1:1 с нативом / Reference presentation 1:1 with native."""
    items, blocks = [], []
    for i in range(MAX_REF_IMAGES):
        img = slots.get(f"ref_image_{i}")
        if img is None:
            continue
        h, w = int(img.shape[1]), int(img.shape[2])
        if ref_image_size == "match":
            scale = min(1.0, math.sqrt((width * height) / (w * h)))
        else:
            scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
        tw = max(CANVAS_MULTIPLE, round(w * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        th = max(CANVAS_MULTIPLE, round(h * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        resized = _resize(img[:1], tw, th, "disabled")
        items.append({"type": "image", "data": resized})
        if vae is not None:
            blocks.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                           "latent": _video_latent(vae, resized)})
    for i in range(MAX_REF_VIDEOS):
        stream = slots.get(f"ref_video_{i}")
        if stream is None:
            continue
        soundtrack = slots.get(f"ref_video_audio_{i}")
        audio_latent, ref_audio_t = (None, 0)
        if soundtrack is not None and audio_vae is not None:
            audio_latent, ref_audio_t = _encode_ref_audio(audio_vae, soundtrack)
        if audio_latent is not None:
            items.append({"type": "audio"})
        vf = _video_to_frames(stream)
        vh, vw = int(vf.shape[1]), int(vf.shape[2])
        cw, ch = adapt_canvas(vw, vh)
        if vw * vh < cw * ch:
            cw = max(CANVAS_MULTIPLE, round(vw / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
            ch = max(CANVAS_MULTIPLE, round(vh / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
        rf = _resize(vf, cw, ch, "disabled")
        if rf.shape[0] > frames:
            rf = rf[:frames]
        n = int(rf.shape[0])
        if n < 5:
            raise ValueError("Reference videos need at least 5 frames / минимум 5 кадров")
        while n % CYCLE_FRAMES != 5:
            n -= 1
        rf = rf[:n]
        idx = list(range(0, n, FPS // 2))
        items.append({"type": "video", "data": rf[idx],
                      "timestamps": [k / 2.0 for k in range(len(idx))]})
        if vae is None:
            continue
        z = _video_latent(vae, rf)
        blocks.append({"kind": "video_audio" if ref_audio_t else "video",
                       "latent_t": int(z.shape[2]), "latent_h": ch // 16, "latent_w": cw // 16,
                       "ref_audio_t": ref_audio_t, "latent": z, "audio_latent": audio_latent})
    for i in range(MAX_REF_AUDIOS):
        audio = slots.get(f"ref_audio_{i}")
        if audio is None or audio_vae is None:
            continue
        z, rt = _encode_ref_audio(audio_vae, audio)
        items.append({"type": "audio"})
        blocks.append({"kind": "audio", "ref_audio_t": rt, "audio_latent": z})
    return items, blocks


def _carry_tail(prev_video, prev_audio, need_lat: int, geiru: bool) -> tuple:
    """Хвост прошлого латента в ШАГАХ; аудио держится до РЕАЛЬНОГО конца.
    Previous latent tail in STEPS; audio is held to the REAL end."""
    t_prev = int(prev_video.shape[2])
    end = t_prev - (CYCLE_LATENTS if geiru else 0)
    if end < 2:
        end = t_prev
    need = max(2, int(need_lat))
    if need > end:
        need = min(need, end)
        while need > 2 and need % CYCLE_LATENTS != 2:
            need -= 1
    start = end - need
    tail = prev_video[:, :, start:end].clone()
    audio_tail = None
    if prev_audio is not None:
        a_start = int(round(_pixel_frames(start) * FRAME_RESCALE))
        a_end = int(prev_audio.shape[-1])
        if a_end > a_start:
            audio_tail = prev_audio[..., a_start:a_end].clone()
    return tail, audio_tail, _pixel_frames(need), need


def _hold_masks(video, audio, head_lat: int, held_audio: int,
                soft_steps: int, release_steps: int) -> tuple:
    """Ноль на удержанном; soft и release открывают хвост звука.
    Zero on the held part; soft and release open the sound tail."""
    device = video.device
    mv = torch.ones((1, 1, int(video.shape[2]), int(video.shape[3]), int(video.shape[4])),
                    dtype=video.dtype, device=device)
    mv[:, :, :head_lat] = 0.0
    ma = torch.ones((1, 1, int(audio.shape[2]), int(audio.shape[-1])),
                    dtype=audio.dtype, device=device)
    core = max(0, held_audio - soft_steps)
    if core > 0:
        ma[..., :core] = 0.0
    if release_steps > 0 and core > 0:
        n = min(release_steps, core)
        ramp = torch.linspace(0.0, 1.0, n + 2, device=device, dtype=ma.dtype)[1:-1]
        ma[..., core - n:core] = ramp
    return mv, ma


def _empty_cond(positive):
    out = []
    for pair in positive:
        if isinstance(pair, (list, tuple)) and len(pair) >= 1:
            tensor = pair[0]
            extra = pair[1] if len(pair) > 1 else {}
            zeros = torch.zeros_like(tensor) if isinstance(tensor, torch.Tensor) else tensor
            new_extra = {}
            if isinstance(extra, dict):
                for k, v in extra.items():
                    new_extra[k] = torch.zeros_like(v) if isinstance(v, torch.Tensor) else v
            out.append([zeros, new_extra])
        else:
            out.append(pair)
    return out


def _sig_tuple(sigmas):
    if sigmas is None:
        return None
    if isinstance(sigmas, torch.Tensor):
        return tuple(float(x) for x in sigmas.detach().cpu().flatten().tolist())
    return tuple(float(x) for x in sigmas)


def _sampling_key(model, cond, negative, latent_dict, sigmas, seed, steps, cfg,
                  sampler_name, scheduler, denoise) -> tuple:
    return ((model, cond, negative, latent_dict, sigmas),
            (int(seed), int(steps), float(cfg), str(sampler_name), str(scheduler),
             float(denoise), _sig_tuple(sigmas)))


def _key_match(entry: dict, key: tuple) -> bool:
    refs, params = key
    if len(refs) != len(entry["refs"]):
        return False
    for a, b in zip(refs, entry["refs"]):
        if a is not b:
            return False
    return params == entry["params"]


def _run_sampling(model, cond, negative, latent_dict, sigmas, seed, steps, cfg,
                  sampler_name, scheduler, denoise, tag: str) -> dict:
    if negative is None:
        negative = _empty_cond(cond)
    t0 = time.time()
    if sigmas is None:
        out = common_ksampler(model=model, seed=int(seed), steps=int(steps), cfg=float(cfg),
                              sampler_name=sampler_name, scheduler=scheduler,
                              positive=cond, negative=negative, latent=latent_dict,
                              denoise=float(denoise))[0]
        used = int(steps)
    else:
        samples_in = latent_dict["samples"]
        noise = comfy.sample.prepare_noise(samples_in, int(seed), None)
        sampler = comfy.samplers.sampler_object(sampler_name)
        samples = comfy.samplers.sample(
            model, noise, cond, negative, float(cfg),
            comfy.model_management.get_torch_device(), sampler, sigmas,
            model_options=model.model_options if hasattr(model, "model_options") else {},
            latent_image=samples_in, denoise_mask=latent_dict.get("noise_mask"),
            callback=None, disable_pbar=False, seed=int(seed))
        out = dict(latent_dict)
        out["samples"] = samples
        used = max(1, len(sigmas) - 1)
    logger.info("%s %s sampling done in %.2fs | steps=%d cfg=%.2f sampler=%s",
                LOG_PREFIX, tag, time.time() - t0, used, cfg, sampler_name)
    return out


def _decode_tiled(vae, latent, tile_size, overlap, temporal_size, temporal_overlap):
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
    try:
        return vae.decode_tiled(latent, tile_x=tx, tile_y=tx, overlap=ov,
                                tile_t=ts, overlap_t=to)
    except TypeError:
        return vae.decode_tiled(latent, tile_x=tx, tile_y=tx, overlap=ov)


def _decode_audio(audio_vae, audio_latent):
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


def _stats(pixels: torch.Tensor, per_frame: bool = False) -> tuple:
    """Два момента: локальная яркость и локальное усиление.
    Two moments: local brightness and local gain."""
    dims = (1, 2) if per_frame else (0, 1, 2)
    mean = pixels.mean(dim=dims, keepdim=True)
    std = pixels.std(dim=dims, keepdim=True).clamp(min=STATS_EPS)
    return mean, std


def _anchor_seam(images: torch.Tensor, head_frames: int, tail_stats) -> tuple:
    """Стык ровняется по СЫРОМУ декоду с обеих сторон: эталон приходит из
    некорректированной доставки прошлой сцены, поэтому усиление около 1 и не
    может умножаться от звена к звену. Кламп спасает плоскую тёмную голову, у
    которой сигма около нуля и отношение взрывается.
    The seam is matched on the RAW decode on both sides: the reference comes
    from the uncorrected delivery of the previous scene, so the gain stays near
    1 and cannot multiply link after link. The clamp saves a flat dark head
    whose deviation is near zero and whose ratio would explode."""
    if tail_stats is None or head_frames <= 0:
        return images, 1.0, 0.0
    pixels = _to_frames(images)
    n = min(int(head_frames), int(pixels.shape[0]))
    if n < 1:
        return images, 1.0, 0.0
    ref_mean, ref_std = tail_stats
    if int(ref_mean.shape[-1]) != int(pixels.shape[-1]):
        return images, 1.0, 0.0
    mean, std = _stats(pixels[:n])
    gain = (ref_std / std).clamp(1.0 / SEAM_GAIN_LIMIT, SEAM_GAIN_LIMIT)
    shift = (ref_mean - mean * gain).clamp(-SEAM_SHIFT_LIMIT, SEAM_SHIFT_LIMIT)
    out = (pixels * gain + shift).clamp(0.0, 1.0)
    return out, float(gain.mean()), float(shift.mean())


def _pull_to_reference(images: torch.Tensor, color_ref, strength: float,
                       per_frame: bool = False) -> tuple:
    """Ограниченная подтяжка к ЗАМОРОЖЕННОМУ эталону: лечит модельный дрейф,
    который якорь стыка не видит. Усиление и сдвиг клампятся, дрейф ниже порога
    не трогается, сила делает подтяжку частичной, а кадр с изменением выше
    предела безопасности откатывается к источнику — сомневаясь, не вредим.
    A bounded pull towards the FROZEN reference: it treats the model drift the
    seam anchor cannot see. Gain and offset are clamped, a drift below the
    threshold is left alone, strength makes the pull partial, and a frame whose
    change exceeds the safety limit rolls back to the source — when in doubt it
    does nothing rather than harm."""
    if color_ref is None or strength <= 0.0:
        return images, 1.0, 0.0, 0
    pixels = _to_frames(images)
    ref_mean, ref_std = color_ref
    if int(ref_mean.shape[-1]) != int(pixels.shape[-1]):
        return images, 1.0, 0.0, 0
    mean, std = _stats(pixels, per_frame)
    level_drift = float((ref_mean - mean).abs().amax())
    scale_drift = float((ref_std / std - 1.0).abs().amax())
    if level_drift < MIN_DRIFT and scale_drift < MIN_DRIFT:
        return images, 1.0, 0.0, 0
    gain = (ref_std / std).clamp(1.0 / PULL_GAIN_LIMIT, PULL_GAIN_LIMIT)
    shift = (ref_mean - mean * gain).clamp(-PULL_SHIFT_LIMIT, PULL_SHIFT_LIMIT)
    s = float(strength)
    gain = 1.0 + (gain - 1.0) * s
    shift = shift * s
    out = pixels * gain + shift
    change = (out - pixels).abs().amax(dim=(1, 2), keepdim=True)
    keep = change <= MAX_FRAME_CHANGE
    rolled = int((~keep).sum())
    out = torch.where(keep, out, pixels)
    return out.clamp(0.0, 1.0), float(gain.mean()), float(shift.mean()), rolled


def _calc_widgets() -> dict:
    return {
        "mode": (["Preset", "Custom", "Megapixels"], {"default": "Megapixels", "tooltip": _T(
            "Frame size mode; unused widgets hide automatically.",
            "Режим размера кадра; лишние виджеты скрываются автоматически.")}),
        "preset": (PRESET_LIST, {"default": "1280×704 (16:9)", "tooltip": _T(
            "Predefined size, multiples of 32.", "Готовый размер, кратный 32.")}),
        "invert_orientation": ("BOOLEAN", {"default": False, "tooltip": _T(
            "Swaps width and height.", "Меняет ширину и высоту местами.")}),
        "custom_width": ("INT", {"default": 1280, "min": 64, "max": 8192, "step": 32,
                                 "tooltip": _T("Frame width, rounded up to 32.",
                                               "Ширина кадра, округление вверх до 32.")}),
        "custom_height": ("INT", {"default": 704, "min": 64, "max": 8192, "step": 32,
                                  "tooltip": _T("Frame height, rounded up to 32.",
                                                "Высота кадра, округление вверх до 32.")}),
        "megapixels_value": ("FLOAT", {"default": 0.9, "min": 0.01, "max": 8.0, "step": 0.01,
                                       "tooltip": _T("Target area in MP (1 MP = 10^6 px).",
                                                     "Целевая площадь в MP (1 MP = 10^6 px).")}),
        "aspect_ratio": (ASPECT_RATIOS, {"default": "16:9", "tooltip": _T(
            "Aspect ratio for the area.", "Соотношение сторон для площади.")}),
        "frame_count_source": (["Seconds", "Frames"], {"default": "Seconds", "tooltip": _T(
            "How the NEW part length is declared.", "Как задаётся длина НОВОЙ части.")}),
        "length_seconds": ("FLOAT", {"default": 10.0, "min": 0.2, "max": 60.0, "step": 0.1,
                                     "tooltip": _T("NEW content duration; overlap is added on top.",
                                                   "Длительность НОВОГО содержимого; перекрытие сверху.")}),
        "frame_count": ("INT", {"default": 243, "min": 5, "max": 9999, "step": 1,
                                "tooltip": _T("NEW content frames; overlap is added on top.",
                                              "Кадры НОВОГО содержимого; перекрытие сверху.")}),
    }


def _carry_widgets() -> dict:
    return {
        "hold_mode": (["masked", "pinned", "last_frame"], {"default": "masked", "tooltip": _T(
            "masked: the tail is spliced into the latent and locked, nothing is redrawn; the "
            "new part gets a timeline-locked audio keyframe. pinned: native keyframes, the "
            "model redraws them. last_frame: one decoded frame.",
            "masked: хвост вклеивается в латент и запирается, перерисовки нет; новая часть "
            "получает привязанный к таймлайну аудио-кейфрейм. pinned: нативные кейфреймы, "
            "модель их перерисовывает. last_frame: один кадр.")}),
        "overlap_frames": ("INT", {"default": 22, "min": 5, "max": 124, "step": 1, "tooltip": _T(
            "Carried context, snapped to 17k+5 (5/22/39/56...). Trimmed from delivery only; "
            "the latent output stays full because a 5k+2 head cannot be cut off phase.",
            "Переносимый контекст, снап к 17k+5 (5/22/39/56...). Режется только из доставки; "
            "латент остаётся полным, потому что голову 5k+2 нельзя срезать без ухода фазы.")}),
        "geiru_drop": ("BOOLEAN", {"default": False, "tooltip": _T(
            "FILM-LEVEL flag: set it on the FIRST scene. It skips the degraded last 17 frames "
            "of a predecessor AND cuts 17 from this scene's own delivery when ANOTHER SCENE "
            "continues it. An upscaler is not a continuation. Every link inherits the value "
            "through chain_base, so the chain cannot disagree with itself.",
            "Флаг УРОВНЯ ФИЛЬМА: ставьте на ПЕРВОЙ сцене. Пропускает деградированные 17 "
            "кадров предыдущей сцены И режет 17 из собственной доставки, когда её продолжает "
            "ДРУГАЯ СЦЕНА. Апскейлер продолжением не является. Каждое звено наследует "
            "значение по chain_base, поэтому цепь не может рассогласоваться.")}),
        "audio_mode": (["hard", "soft 100 ms", "soft 200 ms", "off"], {"default": "hard",
                                                                      "tooltip": _T(
            "hard locks the carried sound; soft regenerates its last 100/200 ms; off frees "
            "it. Read in masked and pinned modes alike.",
            "hard запирает перенесённый звук; soft перегенерирует последние 100/200 мс; "
            "off освобождает его. Читается и в masked, и в pinned.")}),
        "sound_release_ms": ("INT", {"default": 0, "min": 0, "max": 300, "step": 10,
                                     "tooltip": _T(
            "Ramp the last held audio steps open so the handover does not pop.",
            "Плавно открывает последние удержанные аудио-шаги, чтобы передача не щёлкала.")}),
    }


def _sampler_widgets() -> dict:
    return {
        "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff,
                         "control_after_generate": True, "tooltip": _T(
                             "Noise seed. Always per-scene: the bus never carries it.",
                             "Сид шума. Всегда свой на сцену: шина его не несёт.")}),
        "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "tooltip": _T(
            "Steps, unless sigmas provide their own.", "Шаги, если сигмы не задали свои.")}),
        "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 100.0, "step": 0.1, "round": 0.01,
                          "tooltip": _T("CFG scale. Usually 1.0 for H3.",
                                        "Масштаб CFG. Обычно 1.0 для H3.")}),
        "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"tooltip": _T(
            "Sampling algorithm.", "Алгоритм семплирования.")}),
        "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"tooltip": _T(
            "Noise scheduler.", "Планировщик шума.")}),
        "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                              "tooltip": _T("Denoise, only without custom sigmas.",
                                            "Денойз, только без своих сигм.")}),
        "decode_mode": (["tiled", "standard", "off"], {"default": "standard", "tooltip": _T(
            "Built-in decode: tiled (low VRAM), standard (faster), off (latent only).",
            "Встроенный декод: tiled (мало VRAM), standard (быстрее), off (только латент).")}),
        "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 32, "tooltip": _T(
            "Tiled decode tile size in pixels.", "Размер плитки tiled-декода в пикселях.")}),
        "overlap": ("INT", {"default": 64, "min": 0, "max": 4096, "step": 32, "tooltip": _T(
            "Tiled decode tile overlap in pixels.", "Перекрытие плиток tiled-декода в пикселях.")}),
        "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4, "tooltip": _T(
            "Video VAE frames per pass.", "Кадров видео-VAE за проход.")}),
        "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4, "tooltip": _T(
            "Video VAE temporal overlap.", "Временное перекрытие видео-VAE.")}),
    }


def _tail_widgets() -> dict:
    """Рефы, цвет (режим + сила рядом), контекст — логический порядок.
    Refs, colour (mode + strength adjacent), context — logical order."""
    return {
        "ref_image_size": (["match", "max"], {"default": "match", "tooltip": _T(
            "LOCAL reference sizing, used only when this scene encodes its own refs. With "
            "chain_refs linked the refs arrive already encoded with the master's setting; "
            "info reports both values so a mismatch is visible.",
            "ЛОКАЛЬНЫЙ размер рефов, используется только когда сцена кодирует свои рефы. "
            "При подключённой chain_refs рефы приходят уже закодированными с настройкой "
            "мастера; info показывает оба значения, чтобы расхождение было видно.")}),
        "refs_policy": (["every_scene", "first_scene"], {"default": "every_scene", "tooltip": _T(
            "every_scene injects refs into each scene; first_scene only into scene 1.",
            "every_scene вводит рефы в каждую сцену; first_scene только в сцену 1.")}),
        "color_stabilize": (["seam", "mean_std", "per_frame", "off"], {"default": "seam",
                                                                      "tooltip": _T(
            "seam = raw-to-raw join match PLUS a bounded pull to the frozen scene-1 "
            "reference, which is what actually stops the slow overcooking down a chain. "
            "mean_std / per_frame = only the bounded pull (whole-scene or per-frame stats). "
            "off = raw decode. The pull strength is color_strength below.",
            "seam = стык по сырому декоду ПЛЮС ограниченная подтяжка к замороженному "
            "эталону сцены 1 — именно она останавливает медленную прожарку по цепи. "
            "mean_std / per_frame = только подтяжка (статистики по сцене или по кадру). "
            "off = сырой декод. Сила подтяжки — color_strength ниже.")}),
        "color_strength": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                     "tooltip": _T(
            "Strength of the bounded pull towards the frozen scene-1 palette reference. "
            "0 = off, 1 = the full bounded correction. Gain is limited to 1.08, offset to "
            "0.040, a drift below 0.008 is ignored, and any frame changing more than "
            "0.060 rolls back to the source. 0.5 eases a long chain without flattening "
            "the intended lighting of a scene.",
            "Сила ограниченной подтяжки к замороженному эталону палитры сцены 1. "
            "0 = выключено, 1 = полная ограниченная коррекция. Усиление ограничено 1.08, "
            "сдвиг 0.040, дрейф ниже 0.008 игнорируется, а кадр с изменением больше "
            "0.060 откатывается к источнику. 0.5 выравнивает длинную цепь, не убивая "
            "задуманный свет сцены.")}),
        "context_frames": ("INT", {"default": 22, "min": 1, "max": 124, "step": 1,
                                   "tooltip": _T("Last N delivered frames for context_images.",
                                                 "Последние N доставленных кадров в context_images.")}),
    }


def _guide_widgets() -> dict:
    out = {
        "number_of_guides": ("INT", {"default": 0, "min": 0, "max": MAX_GUIDES, "step": 1,
                                     "tooltip": _T("How many guide slots are active.",
                                                   "Сколько слотов гайдов активно.")}),
        "position_mode": (["Seconds", "Frames"], {"default": "Seconds", "tooltip": _T(
            "Guide position source.", "Источник позиции гайдов.")}),
    }
    for i in range(1, MAX_GUIDES + 1):
        out[f"seconds_{i}"] = ("FLOAT", {"default": 0.0, "min": -1.0, "max": 3600.0,
                                         "step": 0.05, "tooltip": _T(
            f"Position of guide #{i} in seconds, -1 = last frame.",
            f"Позиция гайда #{i} в секундах, -1 = последний кадр.")})
        out[f"frames_{i}"] = ("INT", {"default": 0, "min": -9999, "max": 9999, "step": 1,
                                      "tooltip": _T(
            f"Position of guide #{i} in frames; negatives count from the end.",
            f"Позиция гайда #{i} в кадрах; отрицательные считаются с конца.")})
    return out


class AGSoftH3Ref2VMovieScene:
    """🎬 Одна сцена фильма H3; цепочка одинаковых нод = фильм.
    One scene of an H3 movie; a chain of identical nodes is the film."""

    CATEGORY = "AGSoft/MiniMaxH3"
    FUNCTION = "main"
    WEB_DIRECTORY = "./web"
    DESCRIPTION = (
        "One scene of a MiniMax H3 Ref2V movie. Five optional buses carry the model, encoded "
        "refs, sampler/decode params, resources with the film timeline and the seam anchor, "
        "and the previous scene latent. Duration is the NEW part: the window adds the carried "
        "overlap and the geiru tail only when ANOTHER SCENE continues this one. geiru_drop is "
        "a film-level flag set on the first scene and inherited through chain_base. The film "
        "timeline is counted in whole delivered frames, so the song cannot drift against the "
        "picture. The previous tail is carried bit-exactly; in masked mode the new part "
        "receives a timeline-locked audio keyframe where the held sound ends. Colour cannot "
        "ratchet: the seam anchor compares RAW decode on both sides, and a bounded pull "
        "towards the FROZEN scene-1 reference treats the model drift with clamped gain and "
        "offset, a drift gate, partial strength and a per-frame rollback. Only the delivery "
        "is trimmed: the latent output is always the full window. Trim an upscaled scene in "
        "H3 Movie Assemble. stitched_audio is universal: the song cut to the film length when "
        "source_audio is linked, otherwise the accumulated generated soundtrack. The info "
        "output dumps every widget value, the effective value, its source and the connected "
        "sockets.\n"
        "---\n"
        "Одна сцена фильма MiniMax H3 Ref2V. Пять опциональных шин несут модель, "
        "закодированные рефы, параметры семплера/декода, ресурсы с таймлайном фильма и якорем "
        "стыка и латент предыдущей сцены. Длительность — НОВАЯ часть: окно добавляет "
        "перенесённое перекрытие и geiru-хвост только когда эту сцену продолжает ДРУГАЯ "
        "СЦЕНА. geiru_drop — флаг уровня фильма, ставится на первой сцене и наследуется по "
        "chain_base. Таймлайн фильма считается в целых доставленных кадрах, поэтому песня не "
        "может уплыть относительно картинки. Хвост прошлой сцены переносится побитово; в "
        "masked-режиме новая часть получает привязанный к таймлайну аудио-кейфрейм там, где "
        "заканчивается запертый звук. Цвет не уходит в храповик: якорь стыка сравнивает "
        "СЫРОЙ декод с обеих сторон, а ограниченная подтяжка к ЗАМОРОЖЕННОМУ эталону сцены 1 "
        "лечит модельный дрейф клампами усиления и сдвига, порогом дрейфа, частичной силой и "
        "покадровым откатом. Режется только доставка: выход latent всегда полное окно. "
        "Апскейленную сцену режьте в H3 Movie Assemble. stitched_audio универсален: срез "
        "песни по длине фильма при подключённом source_audio, иначе накопленный "
        "сгенерированный звук. Выход info отдаёт все значения виджетов, применённые значения, "
        "их источник и подключённые сокеты."
    )

    @classmethod
    def INPUT_TYPES(cls):
        required = {}
        required.update(_calc_widgets())
        required.update({
            "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 120.0, "step": 0.5,
                              "tooltip": _T("Movie fps: converts guide seconds; H3 timeline is 24.",
                                            "FPS фильма: переводит секунды гайдов; таймлайн H3 — 24.")}),
            "source_audio_start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0,
                                                     "step": 0.001, "tooltip": _T(
                "Start inside the source track for scene 1.",
                "Старт внутри исходной дорожки для сцены 1.")}),
        })
        required.update(_carry_widgets())
        required.update(_sampler_widgets())
        required.update(_tail_widgets())
        required.update(_guide_widgets())
        required["prompt"] = ("STRING", {"default": "", "multiline": True, "tooltip": _T(
            "Scene prompt; refs addressed as <Picture i>, <Video k>, <Audio j>.",
            "Промпт сцены; рефы адресуются как <Picture i>, <Video k>, <Audio j>.")})
        optional = {
            "chain_model": (MODEL_BUS, {"tooltip": _T(
                "Model bus; a local model input overrides it for this scene.",
                "Шина модели; локальный вход model переопределяет её на сцену.")}),
            "chain_refs": (REFS_BUS, {"tooltip": _T(
                "Refs bus: references encoded once for the film with the master's "
                "ref_image_size; the local ref_image_size widget is then unused.",
                "Шина рефов: рефы, закодированные один раз на фильм с ref_image_size "
                "мастера; локальный виджет ref_image_size тогда не используется.")}),
            "chain_advanced": (ADV_BUS, {"tooltip": _T(
                "Sampler/decode bus: when linked its values drive this scene. Seed is never "
                "carried: it stays per-scene.",
                "Шина семплера/декода: при подключении сцена живёт на её значениях. Сид "
                "никогда не несётся: он остаётся своим на сцену.")}),
            "chain_base": (BASE_BUS, {"tooltip": _T(
                "Base bus: clip, VAEs, size, fps, film timeline, seam anchor, film-level "
                "geiru_drop, scene number.",
                "Базовая шина: clip, VAE, размер, fps, таймлайн фильма, якорь стыка, "
                "geiru_drop уровня фильма, номер сцены.")}),
            "chain_latent": (LATENT_BUS, {"tooltip": _T(
                "Previous scene FULL latent; linking it enables continuation.",
                "ПОЛНЫЙ латент предыдущей сцены; подключение включает продолжение.")}),
            "model": ("MODEL", {"tooltip": _T(
                "Local model for this scene (own LoRA stack).",
                "Локальная модель сцены (своя связка LoRA).")}),
            "clip": ("CLIP", {"tooltip": _T(
                "Text encoder; required unless it arrives through chain_base.",
                "Текст-энкодер; обязателен, если не приходит через chain_base.")}),
            "vae": ("VAE", {"tooltip": _T("Video VAE; also enables decode.",
                                          "Видео-VAE; включает и декод.")}),
            "audio_vae": ("VAE", {"tooltip": _T("Audio VAE for refs and generated sound.",
                                                "Аудио-VAE для рефов и сгенерированного звука.")}),
            "negative": ("CONDITIONING", {"tooltip": _T("Optional negative conditioning.",
                                                        "Опциональный негатив.")}),
            "sigmas": ("SIGMAS", {"tooltip": _T("Custom sigmas override steps/scheduler/denoise.",
                                                "Свои сигмы перекрывают steps/scheduler/denoise.")}),
            "source_audio": ("AUDIO", {"tooltip": _T(
                "Song for lip sync: cut by whole film frames, feeds the scene audio ref, the "
                "new-part audio keyframe and per-guide cuts.",
                "Песня для липсинка: режется по целым кадрам фильма, идёт в аудио-реф сцены, "
                "аудио-кейфрейм новой части и отрезки гайдов.")}),
            "latent": ("LATENT", {"tooltip": _T(
                "External previous latent instead of the bus.",
                "Внешний прошлый латент вместо шины.")}),
        }
        for i in range(MAX_REF_IMAGES):
            optional[f"ref_image_{i}"] = ("IMAGE", {"tooltip": _T(
                f"Reference image #{i + 1} -> <Picture {i + 1}>.",
                f"Референс-изображение #{i + 1} -> <Picture {i + 1}>.")})
        for i in range(MAX_REF_VIDEOS):
            optional[f"ref_video_{i}"] = ("IMAGE", {"tooltip": _T(
                f"Reference video #{i + 1} as frame stream -> <Video {i + 1}>.",
                f"Референс-видео #{i + 1} потоком кадров -> <Video {i + 1}>.")})
            optional[f"ref_video_audio_{i}"] = ("AUDIO", {"tooltip": _T(
                f"Soundtrack paired with ref_video_{i}.",
                f"Дорожка, парная с ref_video_{i}.")})
        for i in range(MAX_REF_AUDIOS):
            optional[f"ref_audio_{i}"] = ("AUDIO", {"tooltip": _T(
                f"Standalone reference audio #{i + 1}.",
                f"Отдельный референс-аудио #{i + 1}.")})
        for i in range(1, MAX_GUIDES + 1):
            optional[f"image_{i}"] = ("IMAGE", {"tooltip": _T(
                f"Guide image/clip #{i}; batches >=5 frames become 17k+5 clips.",
                f"Направляющее изображение/клип #{i}; батчи >=5 кадров становятся клипами 17k+5.")})
            optional[f"audio_{i}"] = ("AUDIO", {"tooltip": _T(
                f"Guide audio #{i}; the song cut replaces it when source_audio is linked.",
                f"Аудио гайда #{i}; при подключённой песне его заменяет отрезок дорожки.")})
        # Ключ hidden не должен совпадать с именем виджета: граф перекроет текст.
        # The hidden key must not match a widget name: the graph would shadow it.
        return {"required": required, "optional": optional,
                "hidden": {"prompt_graph": "PROMPT", "unique_id": "UNIQUE_ID"}}

    RETURN_TYPES = (MODEL_BUS, REFS_BUS, ADV_BUS, BASE_BUS, LATENT_BUS,
                    "CONDITIONING", "LATENT", "IMAGE", "AUDIO", "AUDIO", "AUDIO",
                    "IMAGE", "IMAGE", "INT", "INT", "INT", "FLOAT", "INT", "FLOAT",
                    "INT", "STRING")
    RETURN_NAMES = ("chain_model", "chain_refs", "chain_advanced", "chain_base", "chain_latent",
                    "conditioning", "latent", "images", "audio", "source_audio_cut",
                    "stitched_audio", "last_frame", "context_images",
                    "width", "height", "fps_int", "fps_float", "total_frames",
                    "duration_seconds", "trim_frames", "info")
    OUTPUT_TOOLTIPS = (
        _T("Effective model of this scene.", "Фактическая модель этой сцены."),
        _T("Encoded reference presentation and the sizing it was encoded with.",
           "Закодированная презентация рефов и размер, с которым она закодирована."),
        _T("Effective sampler and decode params.", "Фактические параметры семплера и декода."),
        _T("Resources, film timeline, seam anchor, film-level geiru_drop.",
           "Ресурсы, таймлайн фильма, якорь стыка, geiru_drop уровня фильма."),
        _T("FULL scene latent for the next scene, never trimmed.",
           "ПОЛНЫЙ латент сцены для следующей, никогда не обрезается."),
        _T("Scene conditioning with refs and guides.", "Conditioning сцены с рефами и гайдами."),
        _T("FULL window latent for an upscaler; trim the upscaled pixels in H3 Movie Assemble.",
           "ПОЛНОЕ окно латента для апскейлера; обрезайте апскейленные пиксели в Movie Assemble."),
        _T("Delivered frames: warm, seam-anchored, pulled to the reference, trimmed.",
           "Доставленные кадры: тёплые, по стыку, подтянутые к эталону, обрезанные."),
        _T("Generated soundtrack of the delivered part.", "Саундтрек доставленной части."),
        _T("Delivered song piece of this scene (silence without source).",
           "Доставленный кусок песни этой сцены (тишина без источника)."),
        _T("UNIVERSAL film soundtrack up to this node: the song cut to the film length when "
           "source_audio is linked, otherwise the accumulated generated audio.",
           "УНИВЕРСАЛЬНЫЙ саундтрек фильма до этой ноды: срез песни по длине фильма при "
           "подключённом source_audio, иначе накопленное сгенерированное аудио."),
        _T("The very last delivered frame.", "Самый последний доставленный кадр."),
        _T("Last N delivered frames.", "Последние N доставленных кадров."),
        _T("Frame width.", "Ширина кадра."),
        _T("Frame height.", "Высота кадра."),
        _T("Movie fps as int.", "FPS фильма целым."),
        _T("Movie fps as float.", "FPS фильма дробным."),
        _T("Delivered frame count.", "Число доставленных кадров."),
        _T("Delivered duration at 24 fps.", "Доставленная длительность при 24 fps."),
        _T("Frames cut from the head of this scene.", "Кадров срезано с головы сцены."),
        _T("JSON: every widget value, effective values, their source, connected sockets, "
           "and the scene accounting.",
           "JSON: все значения виджетов, применённые значения, их источник, подключённые "
           "сокеты и бухгалтерия сцены."),
    )

    def main(self, mode, preset, invert_orientation, custom_width, custom_height,
             megapixels_value, aspect_ratio, frame_count_source, length_seconds,
             frame_count, fps, source_audio_start_seconds, hold_mode, overlap_frames,
             geiru_drop, audio_mode, sound_release_ms, seed, steps, cfg, sampler_name,
             scheduler, denoise, decode_mode, tile_size, overlap, temporal_size,
             temporal_overlap, ref_image_size, refs_policy, color_stabilize, color_strength,
             context_frames, number_of_guides, position_mode, prompt,
             chain_model=None, chain_refs=None, chain_advanced=None, chain_base=None,
             chain_latent=None, model=None, clip=None, vae=None, audio_vae=None,
             negative=None, sigmas=None, source_audio=None, latent=None,
             prompt_graph=None, unique_id=None, **slots) -> tuple:
        base = chain_base if isinstance(chain_base, dict) else {}
        adv = chain_advanced if isinstance(chain_advanced, dict) else None
        refs_bus_in = chain_refs if isinstance(chain_refs, dict) else None
        uid = str(unique_id) if unique_id is not None else None
        scene_index = int(base.get("scene_count", 0)) + 1
        tag = f"[scene{scene_index}]"

        # Сырые значения виджетов снимаются ДО подмеса шин: иначе info показал бы
        # применённые значения вместо выставленных, и расхождение не увидеть.
        # Raw widget values are captured BEFORE the bus mix: otherwise info would
        # show the applied values instead of the set ones and hide a mismatch.
        raw_widgets = {
            "mode": mode, "preset": preset, "invert_orientation": bool(invert_orientation),
            "custom_width": int(custom_width), "custom_height": int(custom_height),
            "megapixels_value": float(megapixels_value), "aspect_ratio": aspect_ratio,
            "frame_count_source": frame_count_source, "length_seconds": float(length_seconds),
            "frame_count": int(frame_count), "fps": float(fps),
            "source_audio_start_seconds": float(source_audio_start_seconds),
            "hold_mode": hold_mode, "overlap_frames": int(overlap_frames),
            "geiru_drop": bool(geiru_drop), "audio_mode": audio_mode,
            "sound_release_ms": int(sound_release_ms),
            "seed": int(seed), "steps": int(steps), "cfg": float(cfg),
            "sampler_name": sampler_name, "scheduler": scheduler, "denoise": float(denoise),
            "decode_mode": decode_mode, "tile_size": int(tile_size), "overlap": int(overlap),
            "temporal_size": int(temporal_size), "temporal_overlap": int(temporal_overlap),
            "ref_image_size": ref_image_size, "refs_policy": refs_policy,
            "color_stabilize": color_stabilize, "color_strength": float(color_strength),
            "context_frames": int(context_frames),
            "number_of_guides": int(number_of_guides), "position_mode": position_mode,
        }
        for i in range(1, MAX_GUIDES + 1):
            raw_widgets[f"seconds_{i}"] = float(slots.get(f"seconds_{i}") or 0.0)
            raw_widgets[f"frames_{i}"] = int(slots.get(f"frames_{i}") or 0)
        local_links = {
            "model": model is not None, "clip": clip is not None,
            "vae": vae is not None, "audio_vae": audio_vae is not None,
            "negative": negative is not None, "sigmas": sigmas is not None,
            "source_audio": source_audio is not None, "latent": latent is not None,
        }

        clip = clip if clip is not None else base.get("clip")
        if clip is None:
            raise ValueError("clip is not connected and chain_base carries none / "
                             "вход clip не подключён и chain_base его не несёт")
        vae, audio_vae = _sort_vaes(vae if vae is not None else base.get("vae"),
                                    audio_vae if audio_vae is not None else base.get("audio_vae"))
        model_source = "local" if model is not None else ("bus" if isinstance(chain_model, dict)
                                                          else "none")
        if model is None and isinstance(chain_model, dict):
            model = chain_model.get("model")
        sampler_source = "bus" if adv is not None else "widget"
        if adv is not None:
            steps = int(adv.get("steps", steps))
            cfg = float(adv.get("cfg", cfg))
            sampler_name = str(adv.get("sampler_name", sampler_name))
            scheduler = str(adv.get("scheduler", scheduler))
            denoise = float(adv.get("denoise", denoise))
            decode_mode = str(adv.get("decode_mode", decode_mode))
            tile_size = int(adv.get("tile_size", tile_size))
            overlap = int(adv.get("overlap", overlap))
            temporal_size = int(adv.get("temporal_size", temporal_size))
            temporal_overlap = int(adv.get("temporal_overlap", temporal_overlap))

        # Флаг уровня фильма: решение сцены 1 обязательно для всех звеньев.
        # A film-level flag: the scene-1 decision binds every link.
        geiru_own = bool(geiru_drop)
        geiru_eff = bool(base["geiru_drop"]) if "geiru_drop" in base else geiru_own
        geiru_source = "bus" if "geiru_drop" in base else "widget"
        size_source = "bus" if base else "widget"
        if base:
            width, height = int(base["width"]), int(base["height"])
            fps_eff = float(base.get("fps", fps))
        else:
            width, height = _calc_size(mode, preset, invert_orientation, custom_width,
                                       custom_height, megapixels_value, aspect_ratio)
            fps_eff = float(fps)

        prev = chain_latent if isinstance(chain_latent, dict) else None
        prev_source = "bus" if prev is not None else "none"
        if prev is None and isinstance(latent, dict):
            prev = latent
            prev_source = "local"
        prev_video, prev_audio = (None, None)
        if prev is not None:
            prev_video, prev_audio = _split_av(prev, "chain_latent")
            prev_video = _validate_video(prev_video, "chain_latent")
            if (int(prev_video.shape[3]) != height // 16
                    or int(prev_video.shape[4]) != width // 16):
                raise ValueError(
                    f"previous latent is {prev_video.shape[4] * 16}x{prev_video.shape[3] * 16} "
                    f"but this scene is {width}x{height}. A latent cannot be resized.\n---\n"
                    f"прошлый латент {prev_video.shape[4] * 16}x{prev_video.shape[3] * 16}, "
                    f"а сцена {width}x{height}. Латент не ресайзится.")

        # Продолжение — только другая СЦЕНА: апскейлер не резервирует geiru-хвост.
        # Continuation is another SCENE only: an upscaler reserves no geiru tail.
        continued = _continued_by_scene(prompt_graph, uid)
        geiru_tail = GEIRU_FRAMES if (geiru_eff and continued) else 0

        need_lat = 0
        if prev_video is not None and hold_mode in ("masked", "pinned"):
            need_lat = _carry_steps(overlap_frames)
        overlap_eff = _pixel_frames(need_lat) if need_lat > 0 else 0

        if frame_count_source == "Frames":
            new_frames = int(frame_count)
        else:
            new_frames = int(round(float(length_seconds) * FPS))
        window = align_frames(new_frames + overlap_eff + geiru_tail)

        # Таймлайн фильма в целых кадрах: секунды нигде не накапливаются.
        # The film timeline in whole frames: seconds never accumulate.
        film_frames = int(base.get("film_frames", 0))
        wave = base.get("wave")
        sr = int(base.get("sr", 0))
        song_offset = int(base.get("song_offset", 0))
        if source_audio is not None:
            sr = int(source_audio.get("sample_rate", 44100))
            wave = _norm_waveform(source_audio["waveform"])
            song_offset = int(round(float(source_audio_start_seconds) * sr))
        elif sr <= 0:
            vae_sr = audio_vae.audio_sample_rate if hasattr(audio_vae, "audio_sample_rate") else None
            sr = int(vae_sr) if vae_sr else DEFAULT_AUDIO_SAMPLE_RATE

        latent_dict = _empty_av(width, height, window)
        video, audio_tok = _split_av(latent_dict, "latent")
        keyframes = []
        held_video, held_audio, trim_head = (None, None, 0)
        held_steps = 0
        soft_steps = {"soft 100 ms": 4, "soft 200 ms": 8}.get(audio_mode, 0)
        release_steps = int(round(float(sound_release_ms) / 1000.0 * AUDIO_LATENT_FPS))

        if prev_video is not None and hold_mode in ("masked", "pinned") and need_lat > 0:
            tail_v, tail_a, carried, used_steps = _carry_tail(prev_video, prev_audio,
                                                              need_lat, geiru_eff)
            if used_steps != need_lat:
                logger.warning("%s %s carry reduced to %d steps: predecessor too short",
                               LOG_PREFIX, tag, used_steps)
            overlap_eff = carried
            if hold_mode == "masked":
                head_lat = int(tail_v.shape[2])
                video = video.clone()
                video[:, :, :head_lat] = tail_v.to(dtype=video.dtype, device=video.device)
                held_video = tail_v
                if audio_mode != "off" and tail_a is not None:
                    held_steps = min(int(tail_a.shape[-1]), int(audio_tok.shape[-1]))
                    audio_tok = audio_tok.clone()
                    audio_tok[..., :held_steps] = tail_a[..., :held_steps].to(
                        dtype=audio_tok.dtype, device=audio_tok.device)
                    held_audio = tail_a[..., :held_steps]
                mv, ma = _hold_masks(video, audio_tok, head_lat, held_steps,
                                     soft_steps, release_steps)
                latent_dict = {
                    "samples": comfy.nested_tensor.NestedTensor((video, audio_tok)),
                    "noise_mask": comfy.nested_tensor.NestedTensor((mv, ma)),
                }
                trim_head = carried
            else:
                kf = {"resolved_frame_index": 0, "latent": tail_v}
                if tail_a is not None and audio_mode != "off":
                    room = int(audio_tok.shape[-1])
                    kf["audio_latent"] = tail_a[..., :room] if tail_a.shape[-1] > room else tail_a
                keyframes.append(kf)
                trim_head = carried
        elif prev_video is not None and hold_mode == "last_frame":
            if vae is None:
                raise ValueError("last_frame continuation needs the video VAE / "
                                 "продолжение last_frame требует видео-VAE")
            # При geiru последний кадр деградирован: берём кадр до отброшенного хвоста.
            # With geiru the last frame is degraded: take the frame before the dropped tail.
            t_prev = int(prev_video.shape[2])
            stop = t_prev - (CYCLE_LATENTS if geiru_eff else 0)
            if stop < 2:
                stop = t_prev
            lead_start = max(0, stop - LEADIN_LATENTS - 1)
            px = _to_frames(_decode_tiled(vae, prev_video[:, :, lead_start:stop].contiguous(),
                                          tile_size, overlap, temporal_size, temporal_overlap))
            resized = _resize(px[-1:].clamp(0.0, 1.0), width, height, "center")
            keyframes.append({"resolved_frame_index": 0, "latent": _video_latent(vae, resized)})
            del px

        trim_tail = geiru_tail
        delivered_frames = max(1, window - trim_head - trim_tail)
        film_end = film_frames + delivered_frames

        # Окно читает песню от кадра фильма, где начинается перенесённая голова.
        # The window reads the song from the film frame where the carried head starts.
        win_start_film = max(0, film_frames - trim_head)
        piece, padded = (None, False)
        if wave is not None:
            piece, padded = _wave_slice(wave, song_offset + _samples_at(win_start_film, sr),
                                        _samples_at(window, sr))
            if padded:
                logger.warning("%s %s song shorter than the scene window", LOG_PREFIX, tag)
        win_len = _samples_at(window, sr)
        window_audio = _audio_dict(piece if piece is not None else torch.zeros(1, 1, win_len), sr)
        if wave is not None:
            del_piece, _dp = _wave_slice(wave, song_offset + _samples_at(film_frames, sr),
                                         _samples_at(delivered_frames, sr))
            source_out = _audio_dict(del_piece, sr)
        else:
            source_out = _silence(_samples_at(delivered_frames, sr), sr)

        # Рефы из шины уже закодированы настройкой мастера: локальный виджет тогда
        # не участвует, и info обязан показать оба значения, а не подменять одно.
        # Bus refs are already encoded with the master's setting: the local widget
        # takes no part then, and info must show both values instead of faking one.
        refs_source = "bus" if refs_bus_in is not None and refs_bus_in.get("ref_items") is not None \
            else "local"
        if refs_source == "bus":
            ref_items = list(refs_bus_in["ref_items"])
            ref_blocks = list(refs_bus_in["ref_blocks"])
            ref_size_eff = str(refs_bus_in.get("ref_image_size", ref_image_size))
        else:
            ref_items, ref_blocks = _build_refs(width, height, vae, audio_vae, slots,
                                                ref_image_size, window)
            ref_size_eff = str(ref_image_size)
        if refs_policy == "first_scene" and scene_index > 1:
            scene_items, scene_blocks = [], []
        else:
            scene_items, scene_blocks = list(ref_items), list(ref_blocks)
        if piece is not None and audio_vae is not None:
            z, rt = _encode_ref_audio(audio_vae, window_audio)
            scene_items = scene_items + [{"type": "audio"}]
            scene_blocks = scene_blocks + [{"kind": "audio", "ref_audio_t": rt, "audio_latent": z}]

        tokens = clip.tokenize(prompt, minimax_ref_items=scene_items)
        cond = clip.encode_from_tokens_scheduled(tokens)
        if scene_blocks:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_refs": scene_blocks})

        audio_t = int(audio_tok.shape[-1])
        for i in range(1, int(number_of_guides) + 1):
            img = slots.get(f"image_{i}")
            aud = slots.get(f"audio_{i}")
            if img is None and aud is None:
                continue
            if position_mode == "Seconds":
                value = float(slots.get(f"seconds_{i}") or 0.0)
                fi = -1 if value < 0 else int(round(value * fps_eff))
            else:
                fi = int(slots.get(f"frames_{i}") or 0)
            resolved = fi if fi >= 0 else window + fi
            gf = _guide_frames(img) if img is not None else 1
            if resolved < 0 or resolved + gf > window:
                raise ValueError(f"guide #{i}: frame {resolved} + {gf} outside {window} / "
                                 f"гайд #{i}: кадр {resolved} + {gf} вне {window}")
            if hold_mode == "masked" and resolved < trim_head:
                logger.warning("%s guide #%d at frame %d dropped: the held head owns it",
                               LOG_PREFIX, i, resolved)
                continue
            kf = {"resolved_frame_index": resolved}
            if img is not None:
                if vae is None:
                    raise ValueError(f"guide #{i}: image needs the video VAE / "
                                     f"гайд #{i}: изображению нужен видео-VAE")
                kf["latent"] = _video_latent(vae, _resize(img[:gf], width, height, "center"))
            if piece is not None:
                a0 = _samples_at(resolved, sr)
                sub = _fit_len(piece[..., min(a0, int(piece.shape[-1])):], max(1, win_len - a0))
                aud = _audio_dict(sub, sr)
            if aud is not None:
                if audio_vae is None:
                    raise ValueError(f"guide #{i}: audio needs the audio VAE / "
                                     f"гайд #{i}: аудио требует аудио-VAE")
                z, rt = _encode_ref_audio(audio_vae, aud)
                max_rt = math.floor(audio_t - FRAME_RESCALE * resolved)
                if max_rt < 1:
                    raise ValueError(f"guide #{i}: frame {resolved} past the audio track end / "
                                     f"гайд #{i}: кадр {resolved} за концом аудиодорожки")
                kf["audio_latent"] = z[..., :max_rt].clone() if rt > max_rt else z
            keyframes.append(kf)

        lip_anchor = None
        if piece is not None and audio_vae is not None:
            if hold_mode == "masked":
                # Новая часть без своего аудио-якоря звучит как кавер: реф не держит время.
                # A new part without its own audio anchor sounds like a cover: a ref has no timing.
                anchor_steps = held_steps
                user_audio = any("audio_latent" in k and
                                 float(k.get("resolved_frame_index", 0)) >= trim_head - 0.5
                                 for k in keyframes)
                if user_audio:
                    logger.info("%s %s new-part audio owned by user guides", LOG_PREFIX, tag)
                elif anchor_steps < audio_t:
                    a0 = int(round(anchor_steps * sr / AUDIO_LATENT_FPS))
                    sub = _fit_len(piece[..., min(a0, int(piece.shape[-1])):],
                                   max(1, win_len - a0))
                    z, rt = _encode_ref_audio(audio_vae, _audio_dict(sub, sr))
                    room = audio_t - anchor_steps
                    lip_anchor = anchor_steps / FRAME_RESCALE
                    keyframes.append({
                        "resolved_frame_index": lip_anchor,
                        "audio_latent": z[..., :room].clone() if rt > room else z,
                    })
            elif not any(k.get("resolved_frame_index") == 0 and "audio_latent" in k
                         for k in keyframes):
                z, rt = _encode_ref_audio(audio_vae, window_audio)
                room = max(1, audio_t)
                keyframes.append({"resolved_frame_index": 0,
                                  "audio_latent": z[..., :room].clone() if rt > room else z})
                lip_anchor = 0.0
        if keyframes:
            cond = node_helpers.conditioning_set_values(cond, {"minimax_keyframes": keyframes})

        pbar = comfy.utils.ProgressBar(3)
        sampled = None
        if model is None:
            logger.info("%s %s sampling skipped: no model", LOG_PREFIX, tag)
            latent_out = latent_dict
        else:
            key = _sampling_key(model, cond, negative, latent_dict, sigmas, seed, steps, cfg,
                                sampler_name, scheduler, denoise)
            entry = _SAMPLE_CACHE.get(uid) if uid is not None else None
            if entry is not None and _key_match(entry, key):
                logger.info("%s %s CACHE HIT: sampling skipped, decode re-run only",
                            LOG_PREFIX, tag)
                latent_out = entry["latent"]
            else:
                latent_out = _run_sampling(model, cond, negative, latent_dict, sigmas, seed,
                                           steps, cfg, sampler_name, scheduler, denoise, tag)
                if uid is not None:
                    _SAMPLE_CACHE[uid] = {"refs": key[0], "params": key[1], "latent": latent_out}
                    while len(_SAMPLE_CACHE) > CACHE_LIMIT:
                        _SAMPLE_CACHE.pop(next(iter(_SAMPLE_CACHE)))
            sampled = latent_out
        pbar.update(1)

        out_video, out_audio = _split_av(latent_out, "latent_out")
        if sampled is not None and held_video is not None:
            # Маска держит голову, но аудио проходит через audio_scale: фиксируем побитово.
            # The mask holds the head, but audio passes audio_scale: fix it bit-exactly.
            n = int(held_video.shape[2])
            out_video = out_video.clone()
            out_video[:, :, :n] = held_video.to(dtype=out_video.dtype, device=out_video.device)
            if held_audio is not None and out_audio is not None:
                m = int(held_audio.shape[-1])
                out_audio = out_audio.clone()
                out_audio[..., :m] = held_audio.to(dtype=out_audio.dtype, device=out_audio.device)
            latent_out = {"samples": comfy.nested_tensor.NestedTensor((out_video, out_audio))}

        images = _placeholder_image()
        decoded = False
        if vae is not None and str(decode_mode) != "off":
            lead_frames = 0
            decode_in = out_video
            if prev_video is not None and held_video is not None:
                need = LEADIN_LATENTS + int(held_video.shape[2])
                if int(prev_video.shape[2]) >= need:
                    lead = prev_video[:, :, -need:-int(held_video.shape[2])]
                    decode_in = torch.cat([lead.to(dtype=out_video.dtype,
                                                   device=out_video.device), out_video], dim=2)
                    lead_frames = _pixel_frames(LEADIN_LATENTS)
            if str(decode_mode) == "standard":
                pixels = _to_frames(vae.decode(decode_in.contiguous()))
            else:
                pixels = _to_frames(_decode_tiled(vae, decode_in.contiguous(), tile_size,
                                                  overlap, temporal_size, temporal_overlap))
            images = pixels[lead_frames:].detach().cpu().clamp(0.0, 1.0)
            decoded = True
            del pixels, decode_in
        else:
            logger.info("%s %s decode skipped (mode=%s)", LOG_PREFIX, tag, decode_mode)
        pbar.update(1)

        total_px = int(images.shape[0])
        end_px = max(1, total_px - trim_tail)
        start_px = min(trim_head, end_px - 1)
        stats_frames = max(int(context_frames), int(overlap_frames), 1)

        # Оба эталона берутся от СЫРОГО декода: эталон от исправленной доставки
        # умножал бы коррекцию от звена к звену и выжигал кадр.
        # Both references come from the RAW decode: a reference taken from the
        # corrected delivery multiplies the correction link after link.
        color_ref = base.get("color_ref")
        tail_stats = base.get("tail_stats")
        if decoded:
            raw_pixels = _to_frames(images)
            if color_ref is None:
                color_ref = _stats(raw_pixels)
            tail_from = max(start_px, end_px - stats_frames)
            raw_tail = raw_pixels[tail_from:end_px]
            new_tail_stats = _stats(raw_tail) if int(raw_tail.shape[0]) > 0 else tail_stats
            del raw_pixels, raw_tail
        else:
            new_tail_stats = tail_stats

        seam_done = False
        seam_gain, seam_shift = 1.0, 0.0
        pull_gain, pull_shift, pull_rolled = 1.0, 0.0, 0
        if decoded:
            mode_c = str(color_stabilize)
            if mode_c == "seam" and tail_stats is not None and trim_head > 0:
                images, seam_gain, seam_shift = _anchor_seam(images, trim_head, tail_stats)
                seam_done = True
            # Якорь стыка не видит модельный дрейф: его лечит подтяжка к эталону.
            # The seam anchor cannot see the model drift: the pull treats it.
            if mode_c in ("seam", "mean_std", "per_frame"):
                images, pull_gain, pull_shift, pull_rolled = _pull_to_reference(
                    images, color_ref, float(color_strength), mode_c == "per_frame")

        delivered = images[start_px:end_px]
        if delivered.shape[0] < 1:
            delivered = images[-1:]

        gen_audio = _gen_audio_silence(audio_vae)
        gen_wave = base.get("gen_wave")
        if audio_vae is not None and out_audio is not None:
            a_head = int(round(trim_head * FRAME_RESCALE))
            a_tail = int(round(trim_tail * FRAME_RESCALE))
            a_end = max(a_head + 1, int(out_audio.shape[-1]) - a_tail)
            decoded_audio = _decode_audio(audio_vae, out_audio[..., a_head:a_end])
            if decoded_audio is not None:
                gen_audio = decoded_audio
                want = _samples_at(delivered_frames, sr)
                gw = _norm_waveform(decoded_audio["waveform"])
                gw = _resample(gw, int(decoded_audio["sample_rate"]), sr)
                gw = _fit_len(gw, want)
                gen_wave = gw if gen_wave is None else torch.cat([gen_wave, gw], dim=-1)
        if gen_wave is None:
            gen_wave = torch.zeros(1, 1, _samples_at(film_end, sr))

        # Универсальный саундтрек фильма: песня важнее генерации, если она подключена.
        # Universal film soundtrack: the song wins over generation when it is linked.
        if wave is not None:
            film_wave, film_pad = _wave_slice(wave, song_offset, _samples_at(film_end, sr))
            track_kind = "source"
            if film_pad:
                logger.warning("%s %s song shorter than the film so far", LOG_PREFIX, tag)
        else:
            film_wave = _fit_len(gen_wave, _samples_at(film_end, sr))
            track_kind = "generated"
        stitched = _audio_dict(film_wave, sr)

        last_out = delivered[-1:].clone()
        ctx = min(int(context_frames), int(delivered.shape[0]))
        context_out = delivered[-ctx:].clone()
        pbar.update(1)

        model_bus = {"model": model}
        refs_bus = {"ref_items": ref_items, "ref_blocks": ref_blocks,
                    "ref_image_size": ref_size_eff}
        adv_bus = {"steps": int(steps), "cfg": float(cfg), "sampler_name": str(sampler_name),
                   "scheduler": str(scheduler), "denoise": float(denoise),
                   "decode_mode": str(decode_mode), "tile_size": int(tile_size),
                   "overlap": int(overlap), "temporal_size": int(temporal_size),
                   "temporal_overlap": int(temporal_overlap)}
        new_base = dict(base)
        new_base.update({"clip": clip, "vae": vae, "audio_vae": audio_vae,
                         "width": width, "height": height, "fps": fps_eff,
                         "wave": wave, "sr": sr, "song_offset": song_offset,
                         "film_frames": film_end, "gen_wave": gen_wave,
                         "scene_count": scene_index, "geiru_drop": geiru_eff,
                         "color_ref": color_ref, "tail_stats": new_tail_stats})
        latent_bus = {"samples": latent_out["samples"], "scene_index": scene_index,
                      "geiru_drop": geiru_eff, "overlap_frames": int(overlap_eff)}

        effective = {
            "width": width, "height": height, "fps": fps_eff,
            "steps": int(steps), "cfg": float(cfg), "sampler_name": str(sampler_name),
            "scheduler": str(scheduler), "denoise": float(denoise),
            "decode_mode": str(decode_mode), "tile_size": int(tile_size),
            "overlap": int(overlap), "temporal_size": int(temporal_size),
            "temporal_overlap": int(temporal_overlap),
            "ref_image_size": ref_size_eff, "refs_policy": refs_policy,
            "geiru_drop": geiru_eff, "overlap_frames": overlap_eff,
            "color_stabilize": str(color_stabilize), "color_strength": float(color_strength),
            "sigmas_override": sigmas is not None,
        }
        sources = {
            "size": size_source, "fps": size_source, "sampler": sampler_source,
            "decode": sampler_source, "refs": refs_source, "geiru_drop": geiru_source,
            "model": model_source, "previous_latent": prev_source,
            "seed": "widget", "prompt": "widget", "duration": "widget",
        }
        links = dict(local_links)
        links.update({
            "chain_model": isinstance(chain_model, dict), "chain_refs": refs_bus_in is not None,
            "chain_advanced": adv is not None, "chain_base": bool(base),
            "chain_latent": isinstance(chain_latent, dict),
            "ref_images": sum(1 for i in range(MAX_REF_IMAGES)
                              if slots.get(f"ref_image_{i}") is not None),
            "ref_videos": sum(1 for i in range(MAX_REF_VIDEOS)
                              if slots.get(f"ref_video_{i}") is not None),
            "ref_video_audios": sum(1 for i in range(MAX_REF_VIDEOS)
                                    if slots.get(f"ref_video_audio_{i}") is not None),
            "ref_audios": sum(1 for i in range(MAX_REF_AUDIOS)
                              if slots.get(f"ref_audio_{i}") is not None),
            "guide_images": sum(1 for i in range(1, MAX_GUIDES + 1)
                                if slots.get(f"image_{i}") is not None),
            "guide_audios": sum(1 for i in range(1, MAX_GUIDES + 1)
                                if slots.get(f"audio_{i}") is not None),
        })
        info = {
            "scene": scene_index, "size": [width, height], "window_frames": window,
            "new_requested": new_frames, "overlap": overlap_eff, "hold": hold_mode,
            "geiru_drop": geiru_eff, "geiru_source": geiru_source, "continued": continued,
            "trim_head": trim_head, "trim_tail": trim_tail,
            "delivered_frames": delivered_frames, "film_frames": film_end,
            "film_seconds": film_end / float(FPS), "track": track_kind,
            "latent_frames": _pixel_frames(int(out_video.shape[2])),
            "song_offset_samples": song_offset, "sample_rate": sr,
            "lip_anchor_frame": lip_anchor, "held_audio_steps": held_steps,
            "audio_mode": audio_mode, "seam_anchor": seam_done,
            "seam_gain": round(seam_gain, 4), "seam_shift": round(seam_shift, 4),
            "color_mode": str(color_stabilize), "color_strength": float(color_strength),
            "pull_gain": round(pull_gain, 4), "pull_shift": round(pull_shift, 4),
            "pull_rollback": pull_rolled, "ref_items": len(scene_items),
            "ref_blocks": len(scene_blocks), "guides": len(keyframes), "decode": decoded,
            "widgets": raw_widgets, "effective": effective, "sources": sources, "links": links,
        }
        logger.info("%s %s %dx%d window=%df carry=%df trim=%d/%d delivered=%df film=%df "
                    "geiru=%d(%s) continued=%d refs=%s(%s) track=%s lip=%s seam=%d "
                    "gain=%.3f pull=%.3f rollback=%d",
                    LOG_PREFIX, tag, width, height, window, overlap_eff, trim_head,
                    trim_tail, delivered_frames, film_end, int(geiru_eff), geiru_source,
                    int(continued), refs_source, ref_size_eff, track_kind,
                    "none" if lip_anchor is None else f"{lip_anchor:.2f}",
                    int(seam_done), seam_gain, pull_gain, pull_rolled)

        return (model_bus, refs_bus, adv_bus, new_base, latent_bus, cond, latent_out,
                delivered, gen_audio, source_out, stitched, last_out, context_out,
                width, height, int(round(fps_eff)), fps_eff, delivered_frames,
                delivered_frames / float(FPS), trim_head, json.dumps(info, ensure_ascii=False))


NODE_CLASS_MAPPINGS = {
    "AGSoftH3Ref2VMovieScene": AGSoftH3Ref2VMovieScene,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftH3Ref2VMovieScene": "🎬AGSoft H3 Ref2V Movie Scene",
}
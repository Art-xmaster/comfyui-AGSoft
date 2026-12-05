"""
==============================================================================
AGSoft_Kandinsky_Image_SR_Upscale.py
==============================================================================
Нода / Node:         🖼️✨ AGSoft Kandinsky Image SR Upscale
Класс / Class:       AGSoftKandinskyImageSRUpscale
Категория / Category: AGSoft/Image
Версия / Version:    v12.05.6

------------------------------------------------------------------------------
ОПИСАНИЕ / DESCRIPTION
------------------------------------------------------------------------------
    Апскейл изображений диффузионной моделью Kandinsky ImageSR 2.0 (Kandinsky
    Lab): трансформер на 5B параметров, один шаг, без текстового энкодера,
    работает в латентах FLUX.1 VAE. Всё в одном файле: рантайм модели (DiT,
    fused-кернелы, быстрый путь VAE, тайлинг) и сама нода с загрузкой модели
    и VAE внутри, поиском моделей по метаданным, плавной креативностью,
    seed/denoise, fidelity, color fix, sharpen и регулировкой перекрытия
    тайлов. При denoise = 0 результат детерминирован: один вход — один выход.
    ---
    Image upscaling with the Kandinsky ImageSR 2.0 diffusion model (Kandinsky
    Lab): a 5B one-step transformer without a text encoder, running in FLUX.1
    VAE latents. Everything in one file: the model runtime (DiT, fused
    kernels, fast VAE path, tiling) and the node itself with in-node model
    and VAE loading, metadata-based model discovery, smooth creativity,
    seed/denoise, fidelity, color fix, sharpen and tile overlap control.
    With denoise = 0 the result is deterministic: one input, one output.

------------------------------------------------------------------------------
ВОЗМОЖНОСТИ / FEATURES
------------------------------------------------------------------------------
    ⚡ Модель и VAE грузятся внутри ноды, отдельные загрузчики не нужны
      Model and VAE load inside the node, no separate loaders needed
    ⚡ Поиск модели по метаданным safetensors: любая вложенность, любое имя
      Metadata-based model discovery: any nesting, any file name
    ⚡ Обе упаковки модели: конвертированная и single-file, результат идентичен
      Both model packagings: converted and single-file, identical result
    ⚡ Плавная креативность 0.0-8.0 вместо девяти ступеней на масштаб
      Smooth creativity 0.0-8.0 instead of nine steps per scale
    ⚡ Режимы 2x, 4x, двойной прогон 2x+2x и суперсэмпл 4x->2x
      Modes 2x, 4x, double pass 2x+2x and supersample 4x->2x
    ⚡ Seed + denoise: управляемые вариации поверх детерминированного шага
      Seed + denoise: controlled variations on top of the deterministic step
    ⚡ Верность оригиналу: fidelity, color fix (wavelet / adain), sharpen
      Fidelity to the input: fidelity blend, color fix (wavelet / adain), sharpen
    ⚡ Перекрытие тайлов 0.05-0.75: ручка «швы против скорости»
      Tile overlap 0.05-0.75: the seams-versus-speed knob
    ⚡ Fused-кернелы Triton и быстрый путь VAE с автооткатом на точный путь
      Triton fused kernels and fast VAE path with automatic exact fallback
    ⚡ Кэш модели и VAE по пути и времени изменения файла
      Model and VAE cache keyed by path and file modification time

------------------------------------------------------------------------------
КАК ЭТО РАБОТАЕТ / HOW IT WORKS
------------------------------------------------------------------------------
    1. Кадр режется на тайлы: сторона LQ-тайла = 1024 / factor,
       шаг сетки = сторона * (1 - overlap); мелкие кадры дополняются по краю.
    2. Тайл увеличивается bicubic до 1024 px и кодируется FLUX.1 VAE в латент.
    3. При denoise > 0 в латент подмешивается шум: генератор CPU, свой на тайл,
       поэтому один сид даёт один результат на любой видеокарте.
    4. Один шаг трансформера: corrected = lq - t * prediction. При дробной
       креативности — два вызова на соседних запечённых t и линейное смешивание.
    5. Латент декодируется VAE, тайлы собираются окном Ханна с плоскими
       половинами на границах кадра.
    6. Для режима 4x->2x — даунскейл до 2x (bicubic с antialias).
    7. Постобработка в порядке: color fix -> fidelity -> sharpen.
    ---
    1. The frame is cut into tiles: LQ tile side = 1024 / factor, grid stride =
       side * (1 - overlap); small frames are padded at the border.
    2. Each tile is bicubic-upscaled to 1024 px and encoded by the FLUX.1 VAE.
    3. With denoise > 0 noise is mixed into the latent: a CPU generator per
       tile, so one seed gives one result on any GPU.
    4. One transformer step: corrected = lq - t * prediction. Fractional
       creativity uses two calls at neighbouring baked t and a linear blend.
    5. The latent is decoded by the VAE and tiles are merged with a Hann
       window whose halves are flat at the frame borders.
    6. In 4x->2x mode the result is downscaled to 2x (bicubic with antialias).
    7. Post-processing order: color fix -> fidelity -> sharpen.

------------------------------------------------------------------------------
РЕЖИМЫ МАСШТАБА / SCALE MODES
------------------------------------------------------------------------------
    2x      один проход factor 2, выход 2x
            one pass at factor 2, output 2x
    4x      один проход factor 4, выход 4x
            one pass at factor 4, output 4x
    2x+2x   два прохода factor 2, выход 4x; чище на очень мелких входах
            two passes at factor 2, output 4x; cleaner on very small inputs
    4x->2x  проход factor 4 и даунскейл до 2x; суперсэмпл, резче нативного 2x
            factor 4 pass then downscale to 2x; supersample, sharper than native 2x

------------------------------------------------------------------------------
ПАРАМЕТРЫ / PARAMETERS
------------------------------------------------------------------------------
    image           IMAGE   вход / input
    model           combo   трансформер / transformer
    vae             combo   FLUX.1 VAE (ae.safetensors)
    scale           combo   2x | 4x | 2x+2x | 4x->2x                  [2x]
    creativity      FLOAT   0.0 ... 8.0,  шаг / step 0.05             [4.0]
        Сколько деталей модель дорисовывает. Целые значения — пресеты релиза
        (2x: t 0.07...0.30, 4x: t 0.17...0.38), дробные смешивают соседние.
        How much detail the model invents. Integers are the release presets
        (2x: t 0.07...0.30, 4x: t 0.17...0.38), fractions blend neighbours.
    seed            INT     0 ... 2^64-1                              [42]
        Сид вводимого шума, работает только при denoise > 0.
        Seed of the injected noise, used only when denoise > 0.
    denoise         FLOAT   0.0 ... 1.0,  шаг / step 0.01             [0.0]
        Экспериментально: доля шума в латенте перед шагом. 0 — точное поведение
        релиза, выше — вариации по сиду. Модель без шума не тренировалась.
        Experimental: noise share in the latent before the step. 0 is the exact
        release behavior, higher gives seed-driven variations.
    fidelity        FLOAT   0.0 ... 1.0,  шаг / step 0.01             [1.0]
        Смешивание с увеличенным входом: 1 — полный SR, 0 — обычный апскейл.
        Blend with the upscaled input: 1 is full SR, 0 is a plain upscale.
    color_fix       combo   none | wavelet | adain                    [none]
        Перенос цвета и тона от входа: wavelet отдаёт входу низкие частоты и
        сохраняет детали SR, adain выравнивает среднее и разброс по каналам.
        Color and tone transfer from the input: wavelet takes low frequencies
        from the input and keeps SR detail, adain matches channel mean and std.
    sharpen         FLOAT   0.0 ... 2.0,  шаг / step 0.05             [0.0]
        Сила нерезкого маскирования после апскейла.
        Unsharp mask amount after upscaling.
    overlap         FLOAT   0.05 ... 0.75, шаг / step 0.05            [0.25]
        Общая доля соседних тайлов. Больше — глаже швы и чище края тайлов,
        но больше тайлов и дольше счёт. 0.25 — значение релиза.
        Shared fraction of neighbouring tiles. More means smoother seams and
        cleaner tile edges, but more tiles and longer runs. 0.25 is the release value.
    tile_batch_size INT     1 ... 16                                  [1]
        Тайлов на вызов модели: больше — больше расход видеопамяти.
        Tiles per model call: more uses more video memory.
    kernels         combo   fast | exact                              [fast]
        fast — fused-кернелы трансформера и fp16-декод VAE; exact — арифметика
        референса. Без CUDA sm80+ и Triton автоматически берётся exact.
        fast uses fused transformer kernels and fp16 VAE decode; exact is the
        reference arithmetic. Without CUDA sm80+ and Triton exact is used.

------------------------------------------------------------------------------
МОДЕЛИ / MODELS
------------------------------------------------------------------------------
    Трансформер кладётся в models/diffusion_models, VAE — в models/vae;
    вложенность и имя файла произвольные, поиск идёт по метаданным заголовка.
    Принимаются две упаковки с одинаковыми весами и таблицами шагов:
      • конвертированная: model = kandinsky_image_sr_2.0 (bf16 или int8_convrot)
      • single-file:      format = kandinsky_image_sr_single_file
    Читается только JSON-заголовок safetensors (килобайты, не веса), результат
    кэшируется по времени изменения и размеру файла.
    ---
    The transformer goes to models/diffusion_models and the VAE to models/vae;
    nesting and file name are arbitrary, discovery reads header metadata.
    Two packagings with identical weights and step tables are accepted:
      • converted:  model = kandinsky_image_sr_2.0 (bf16 or int8_convrot)
      • single-file: format = kandinsky_image_sr_single_file
    Only the safetensors JSON header is read (kilobytes, not weights) and the
    result is cached by file modification time and size.

------------------------------------------------------------------------------
ТРЕБОВАНИЯ / REQUIREMENTS
------------------------------------------------------------------------------
    • ComfyUI с ядром Kandinsky 5 (comfy.ldm.kandinsky5) и prefetch моделей
      ComfyUI with the Kandinsky 5 core (comfy.ldm.kandinsky5) and model prefetch
    • FLUX.1 VAE (ae.safetensors, 16 латентных каналов), проверяется при запуске
      FLUX.1 VAE (ae.safetensors, 16 latent channels), checked at run time
    • Веса bf16 около 10 ГБ; для kernels = fast нужны CUDA sm80+ и Triton
      bf16 weights about 10 GB; kernels = fast needs CUDA sm80+ and Triton

------------------------------------------------------------------------------
ВЫХОДЫ / OUTPUTS
------------------------------------------------------------------------------
    image   IMAGE   увеличенное изображение или батч / upscaled image or batch
    info    STRING  размеры, режим, итоговый t, тайлы, время, видеопамять, имя
                    модели / sizes, mode, effective t, tiles, time, video memory,
                    model name

------------------------------------------------------------------------------
ЗАМЕТКИ / NOTES
------------------------------------------------------------------------------
    • При denoise = 0 и целой креативности результат совпадает с референсом.
      With denoise = 0 and integer creativity the result matches the reference.
    • Дробная креативность стоит двух вызовов трансформера, кодирование и
      декодирование остаются однократными.
      Fractional creativity costs two transformer calls; encode and decode stay single.
    • Высокая креативность может как добавить, так и убрать мелкую текстуру —
      это зависит от содержимого кадра.
      High creativity can add or remove fine texture depending on the content.
    • Апскейл уже больших сгенерированных изображений способен усилить
      латентную сетку в видимую штриховку: помогает снижение креативности
      или лёгкое размытие входа перед нодой.
      Upscaling already large generated images can amplify the latent grid into
      visible cross-hatch: lower creativity or a slight pre-blur helps.
    • Мелкий текст может стать правдоподобным, но неверным — это ограничение
      генеративного апскейла, а не ноды.
      Small text may become plausible but wrong: a generative upscaling limit.
    • Превью и DOM-виджетов нет: результат смотрится отдельными нодами,
      статистика выводится на выходе info.
      No preview or DOM widgets: view results with separate nodes, stats on info.

------------------------------------------------------------------------------
ЛИЦЕНЗИЯ / LICENSE
------------------------------------------------------------------------------
    GPL-3.0. Части кода портированы из ComfyUI-KandinskySR (c) Pedro Marinho
    (github.com/PedroMarinhoDev/ComfyUI-KandinskySR) и изменены AGSoft.
    Веса модели — MIT, Kandinsky Lab. VAE FLUX.1 — Apache-2.0, Black Forest Labs.
    ---
    GPL-3.0. Portions ported from ComfyUI-KandinskySR (c) Pedro Marinho
    (github.com/PedroMarinhoDev/ComfyUI-KandinskySR) and modified by AGSoft.
    Model weights are MIT, Kandinsky Lab. FLUX.1 VAE is Apache-2.0, Black Forest Labs.

Автор / Author: AGSoft
Дата / Date:    05.12.2026
==============================================================================
"""

import os
import json
import math
import copy
import time
import logging
import functools
from typing import Any, Dict

import torch
from torch import nn
import torch.nn.functional as F

import folder_paths
import comfy.ops
import comfy.sd
import comfy.utils
import comfy.model_patcher
import comfy.model_management

try:
    import comfy.model_prefetch
    from comfy.ldm.kandinsky5 import model as k5
    from comfy.ldm.modules.attention import AttentionTensorContainer
except ImportError as e:
    raise ImportError(
        "ComfyUI core with Kandinsky 5 layers is required (update ComfyUI). "
        "--- Нужен ComfyUI с ядром Kandinsky 5 (обнови ComfyUI)."
    ) from e

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

# print("[AGSoft Kandinsky Image SR] v12.05.6 loaded (single file, both packagings, overlap control)")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_TAG = "kandinsky_image_sr_2.0"
UNOFFICIAL_TAG = "kandinsky_image_sr_single_file"
SCALES = {"2x": (2, 1, 2), "4x": (4, 1, 4), "2x+2x": (2, 2, 4), "4x->2x": (4, 1, 2)}
CREATIVITY_TIMESTEPS = {
    2: (0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30),
    4: (0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38),
}
RMS_EPS = torch.finfo(torch.float32).eps
_HEADER_CACHE: Dict[str, Any] = {}
_SCAN_CACHE: Dict[str, Any] = {"sig": None, "files": []}
_MODEL_CACHE: Dict[Any, Any] = {}
_VAE_CACHE: Dict[Any, Any] = {}


# ============================================================================
# Fused kernels / Fused-кернелы (Triton, CUDA sm80+; иначе exact-путь)
# ============================================================================
@functools.cache
def _supported(index):
    return torch.cuda.get_device_capability(index) >= (8, 0)


def available(device):
    """CUDA sm80+ and Triton importable. --- CUDA sm80+ и доступный Triton."""
    device = torch.device(device)
    if triton is None or device.type != "cuda":
        return False
    return _supported(device.index if device.index is not None else torch.cuda.current_device())


if triton is not None:
    @triton.jit
    def _norm_mod(x, shift, scale, cols, D: tl.constexpr, eps):
        valid = cols < D
        mean = tl.sum(tl.where(valid, x, 0.0), 0) / D
        centred = tl.where(valid, x - mean, 0.0)
        var = tl.sum(centred * centred, 0) / D
        y = centred * tl.math.rsqrt(var + eps)
        return shift + y * (scale + 1.0)

    @triton.jit
    def _adaln(X, SHIFT, SCALE, OUT, rows_per_batch, D: tl.constexpr, BD: tl.constexpr, eps):
        row = tl.program_id(0).to(tl.int64)
        b = row // rows_per_batch
        cols = tl.arange(0, BD)
        valid = cols < D
        x = tl.load(X + row * D + cols, mask=valid, other=0.0).to(tl.float32)
        shift = tl.load(SHIFT + b * D + cols, mask=valid, other=0.0).to(tl.float32)
        scale = tl.load(SCALE + b * D + cols, mask=valid, other=0.0).to(tl.float32)
        out = _norm_mod(x, shift, scale, cols, D, eps)
        tl.store(OUT + row * D + cols, out.to(OUT.dtype.element_ty), mask=valid)

    @triton.jit
    def _residual_adaln(X, GATE, O, BIAS, SHIFT, SCALE, XOUT, OUT, rows_per_batch,
                        D: tl.constexpr, BD: tl.constexpr, eps, HAS_BIAS: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        b = row // rows_per_batch
        cols = tl.arange(0, BD)
        valid = cols < D
        x = tl.load(X + row * D + cols, mask=valid, other=0.0).to(tl.float32)
        gate = tl.load(GATE + b * D + cols, mask=valid, other=0.0).to(tl.float32)
        o = tl.load(O + row * D + cols, mask=valid, other=0.0).to(tl.float32)
        x = (x + gate * o).to(XOUT.dtype.element_ty)
        if HAS_BIAS:
            bias = tl.load(BIAS + cols, mask=valid, other=0.0).to(tl.float32)
            x = (x.to(tl.float32) + bias).to(XOUT.dtype.element_ty)
        tl.store(XOUT + row * D + cols, x, mask=valid)
        shift = tl.load(SHIFT + b * D + cols, mask=valid, other=0.0).to(tl.float32)
        scale = tl.load(SCALE + b * D + cols, mask=valid, other=0.0).to(tl.float32)
        out = _norm_mod(x.to(tl.float32), shift, scale, cols, D, eps)
        tl.store(OUT + row * D + cols, out.to(OUT.dtype.element_ty), mask=valid)

    @triton.jit
    def _rms_rope(X, W, F, OUT, heads, S, eps, DH: tl.constexpr, HB: tl.constexpr):
        token = tl.program_id(0).to(tl.int64)
        h0 = tl.program_id(1) * HB
        s = token % S
        h = h0 + tl.arange(0, HB)
        i = tl.arange(0, DH // 2)
        hv = (h < heads)[:, None]
        base = X + token * heads * DH + h[:, None] * DH + 2 * i[None, :]
        x0 = tl.load(base, mask=hv, other=0.0).to(tl.float32)
        x1 = tl.load(base + 1, mask=hv, other=0.0).to(tl.float32)
        ms = (tl.sum(x0 * x0, 1) + tl.sum(x1 * x1, 1)) / DH
        r = tl.math.rsqrt(ms + eps)[:, None]
        w0 = tl.load(W + 2 * i).to(tl.float32)[None, :]
        w1 = tl.load(W + 2 * i + 1).to(tl.float32)[None, :]
        x0 = ((x0 * r) * w0).to(OUT.dtype.element_ty).to(tl.float32)
        x1 = ((x1 * r) * w1).to(OUT.dtype.element_ty).to(tl.float32)
        f = F + s * (DH // 2) * 4 + i * 4
        f00 = tl.load(f)[None, :]
        f01 = tl.load(f + 1)[None, :]
        f10 = tl.load(f + 2)[None, :]
        f11 = tl.load(f + 3)[None, :]
        out = OUT + token * heads * DH + h[:, None] * DH + 2 * i[None, :]
        tl.store(out, (f00 * x0 + f01 * x1).to(OUT.dtype.element_ty), mask=hv)
        tl.store(out + 1, (f10 * x0 + f11 * x1).to(OUT.dtype.element_ty), mask=hv)


def _rows(x, shift):
    d = x.shape[-1]
    rows = x.numel() // d
    batches = shift.numel() // d
    return d, rows, rows // batches


def adaln(x, shift, scale, out_dtype, eps=1e-5):
    """LayerNorm(x)*(scale+1)+shift in one pass. --- Adaln за один проход."""
    d, rows, per_batch = _rows(x, shift)
    out = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    _adaln[(rows,)](
        x.contiguous(), shift.contiguous(), scale.contiguous(), out, per_batch,
        D=d, BD=triton.next_power_of_2(d), eps=eps, num_warps=8, enable_fp_fusion=False,
    )
    return out


def residual_adaln(x, gate, out, shift, scale, out_dtype, bias=None, eps=1e-5):
    """Gated residual (+ optional bias) and next adaln in one pass.
    --- Гейт-резидуал (+ опциональный bias) и следующий adaln за один проход."""
    d, rows, per_batch = _rows(x, shift)
    new_x = torch.empty_like(x)
    normed = torch.empty(x.shape, device=x.device, dtype=out_dtype)
    _residual_adaln[(rows,)](
        x.contiguous(), gate.contiguous(), out.contiguous(),
        x if bias is None else bias.contiguous(),
        shift.contiguous(), scale.contiguous(), new_x, normed, per_batch,
        D=d, BD=triton.next_power_of_2(d), eps=eps, HAS_BIAS=bias is not None,
        num_warps=8, enable_fp_fusion=False,
    )
    return new_x, normed


def rms_rope(x, weight, freqs, eps):
    """Per-head RMSNorm + RoPE on adjacent pairs. --- RMSNorm по головам + RoPE."""
    b, s, heads, dh = x.shape
    out = torch.empty_like(x)
    hb = 4
    _rms_rope[(b * s, triton.cdiv(heads, hb))](
        x.contiguous(), weight.contiguous(), freqs.contiguous(), out, heads, s, eps,
        DH=dh, HB=hb, num_warps=4, enable_fp_fusion=False,
    )
    return out


# ============================================================================
# Fast FLUX VAE path / Быстрый путь FLUX VAE (веса не модифицируются)
# ============================================================================
def _fused_view(module):
    view = copy.copy(module)
    view._modules = {name: None if child is None else _fused_view(child)
                     for name, child in module._modules.items()}
    if "fused_norm" in view.__dict__:
        view.fused_norm = True
    if hasattr(view, "comfy_cast_weights"):
        view.comfy_cast_weights = True
    return view


def vae_encode_fast(vae, pixels):
    """pixels [B,3,H,W] in [0,1] -> raw latents float32, stock arithmetic.
    --- Пиксели [B,3,H,W] в [0,1] -> сырые латенты float32, штатная арифметика."""
    return vae.first_stage_model.encode((pixels * 2.0 - 1.0).to(vae.vae_dtype)).float()


def vae_decode_fast(vae, latent):
    """raw latents [B,16,h,w] -> pixels [B,3,H,W] float32 in [0,1], fp16 path.
    --- Сырые латенты -> пиксели float32 в [0,1], fp16-путь."""
    decoder = _fused_view(vae.first_stage_model.decoder)
    accumulation = torch.backends.cuda.matmul.allow_fp16_accumulation
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    try:
        return ((decoder(latent.to(torch.float16)).float() + 1.0) / 2.0).clamp_(0.0, 1.0)
    finally:
        torch.backends.cuda.matmul.allow_fp16_accumulation = accumulation


# ============================================================================
# DiT model / Модель DiT (float32 norms, остальное в compute dtype)
# ============================================================================
def modulated_norm(norm, x, shift, scale):
    return (norm(x.float()) * (scale.float() + 1.0) + shift.float()).type_as(x)


def modulation(mod, time_embed, dtype):
    # silu in float32, linear in compute dtype (reference bf16 autocast).
    # silu во float32, linear в compute dtype (bf16 autocast референса).
    return mod.out_layer(mod.activation(time_embed).to(dtype))


def gated_sum(x, out, gate):
    return (x.float() + gate.float() * out.float()).type_as(x)


def rope(x, freqs):
    # two products summed in float32 (reference rotation).
    # два произведения суммируются во float32 (вращение референса).
    return (freqs * x.float().unflatten(-1, (-1, 1, 2))).sum(-1).flatten(-2).type_as(x)


class SelfAttention(k5.SelfAttention):
    def _compute_qk(self, x, freqs, proj_fn, norm_fn):
        result = proj_fn(x).view(*x.shape[:-1], self.num_heads, -1)
        return rope(norm_fn(result.float()).type_as(result), freqs)

    def forward_fused(self, x, freqs, transformer_options={}):
        """q/k RMSNorm and RoPE in one kernel (kernels=fast).
        --- q/k RMSNorm и RoPE в одном кернеле (kernels=fast)."""
        heads = self.num_heads
        wq = comfy.model_management.cast_to(self.query_norm.weight, dtype=torch.float32, device=x.device)
        wk = comfy.model_management.cast_to(self.key_norm.weight, dtype=torch.float32, device=x.device)
        q = rms_rope(self.to_query(x).view(*x.shape[:-1], heads, -1), wq, freqs, RMS_EPS)
        k = rms_rope(self.to_key(x).view(*x.shape[:-1], heads, -1), wk, freqs, RMS_EPS)
        v = self.to_value(x).view(*x.shape[:-1], heads, -1)
        q, k, v = AttentionTensorContainer(q), AttentionTensorContainer(k), AttentionTensorContainer(v)
        attn = k5.attention(q, k, v, heads, preferred_attention=self.comfy_attention,
                            transformer_options=transformer_options)
        return self.out_layer(attn)


class Block(nn.Module):
    def __init__(self, model_dim, time_dim, ff_dim, head_dim, num_timesteps, operation_settings):
        super().__init__()
        operations, device, dtype = (operation_settings.get(k) for k in ("operations", "device", "dtype"))
        self.visual_modulation = k5.Modulation(time_dim, model_dim, 9, operation_settings=operation_settings)
        self.self_attention_norm = operations.LayerNorm(model_dim, elementwise_affine=False,
                                                        device=device, dtype=dtype)
        self.self_attention = SelfAttention(model_dim, head_dim, operation_settings=operation_settings)
        self.feed_forward_norm = operations.LayerNorm(model_dim, elementwise_affine=False,
                                                      device=device, dtype=dtype)
        self.feed_forward = k5.FeedForward(model_dim, ff_dim, operation_settings=operation_settings)
        self.xattn_bias_table = nn.Parameter(
            torch.empty(num_timesteps, model_dim, device=device, dtype=torch.float32),
            requires_grad=False)

    def forward(self, x, time_embed, freqs, t_index, fast=False, transformer_options={}):
        attn, _, ff = modulation(self.visual_modulation, time_embed, x.dtype).unsqueeze(1).chunk(3, dim=-1)
        shift, scale, gate = attn.chunk(3, dim=-1)
        ff_shift, ff_scale, ff_gate = ff.chunk(3, dim=-1)
        bias = comfy.model_management.cast_to(self.xattn_bias_table[t_index],
                                              dtype=torch.float32, device=x.device)
        if fast:
            out = self.self_attention.forward_fused(
                adaln(x, shift, scale, x.dtype), freqs, transformer_options=transformer_options)
            x, out = residual_adaln(x, gate, out, ff_shift, ff_scale, x.dtype, bias=bias)
            return gated_sum(x, self.feed_forward(out), ff_gate)
        out = self.self_attention(modulated_norm(self.self_attention_norm, x, shift, scale),
                                  freqs, transformer_options=transformer_options)
        x = gated_sum(x, out, gate)
        x = (x.float() + bias).type_as(x)
        out = self.feed_forward(modulated_norm(self.feed_forward_norm, x, ff_shift, ff_scale))
        return gated_sum(x, out, ff_gate)


class OutLayer(k5.OutLayer):
    def forward(self, x, time_embed, grid):
        shift, scale = modulation(self.modulation, time_embed, x.dtype).unsqueeze(1).chunk(2, dim=-1)
        x = self.out_layer(modulated_norm(self.norm, x, shift, scale))
        B, (H, W), (ph, pw) = x.shape[0], grid, self.patch_size[1:]
        return x.view(B, H, W, -1, ph, pw).permute(0, 3, 1, 4, 2, 5).reshape(B, -1, H * ph, W * pw)


def rope_freqs(axes_dims, grid, device):
    """3D RoPE (one frame) as rotation matrices [1, h*w, 1, head_dim/2, 2, 2].
    --- 3D RoPE (один кадр) как матрицы вращения."""
    h, w = grid
    args = []
    for axis, (dim, n) in enumerate(zip(axes_dims, (1, h, w))):
        # frequencies built on CPU: exp differs there in the last bit (reference).
        # частоты строятся на CPU: exp отличается в последнем бите (референс).
        freq = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, dtype=torch.float32) / (dim // 2))
        freq = freq.to(device)
        a = torch.outer(torch.arange(n, dtype=torch.float32, device=device), freq)
        shape = [1, 1, 1, dim // 2]
        shape[axis] = n
        args.append(a.view(shape).expand(1, h, w, dim // 2))
    args = torch.cat(args, dim=-1).reshape(1, h * w, 1, -1)
    cos, sin = torch.cos(args), torch.sin(args)
    return torch.stack([cos, -sin, sin, cos], dim=-1).view(*args.shape, 2, 2)


class KandinskyImageSR(nn.Module):
    def __init__(self, in_visual_dim=16, out_visual_dim=16, time_dim=512, patch_size=(1, 2, 2),
                 model_dim=2560, ff_dim=10240, num_visual_blocks=50, axes_dims=(32, 48, 48),
                 num_timesteps=19, device=None, dtype=None, operations=None):
        super().__init__()
        operation_settings = {"operations": operations, "device": device, "dtype": dtype}
        self.patch_size = tuple(patch_size)
        self.axes_dims = tuple(axes_dims)
        self.dtype = dtype
        self.visual_embeddings = k5.VisualEmbeddings(
            math.prod(patch_size) * in_visual_dim, model_dim, self.patch_size,
            operation_settings=operation_settings)
        self.visual_transformer_blocks = nn.ModuleList([
            Block(model_dim, time_dim, ff_dim, sum(axes_dims), num_timesteps, operation_settings)
            for _ in range(num_visual_blocks)])
        self.out_layer = OutLayer(model_dim, time_dim, out_visual_dim, self.patch_size,
                                  operation_settings=operation_settings)
        self.time_embed_table = nn.Parameter(
            torch.empty(num_timesteps, time_dim, device=device, dtype=torch.float32),
            requires_grad=False)

    def forward(self, x, t_index, fast=False, transformer_options={}):
        """x: scaled latents [B,16,H,W]; t_index: baked table row; returns flow prediction.
        --- x: масштабированные латенты; t_index: строка таблицы; возврат — flow prediction."""
        B, _, H, W = x.shape
        grid = (H // self.patch_size[1], W // self.patch_size[2])
        time_embed = comfy.model_management.cast_to(
            self.time_embed_table[t_index], dtype=torch.float32, device=x.device).expand(B, -1)
        freqs = rope_freqs(self.axes_dims, grid, x.device)
        x = self.visual_embeddings(x.unsqueeze(2)).flatten(1, 3)
        blocks = self.visual_transformer_blocks
        prefetch_queue = comfy.model_prefetch.make_prefetch_queue(list(blocks), x.device, transformer_options)
        for i, block in enumerate(blocks):
            comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, block, x.dtype)
            transformer_options["block_index"] = i
            x = block(x, time_embed, freqs, t_index, fast, transformer_options=transformer_options)
        comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, x.device, None)
        return self.out_layer(x, time_embed, grid)


# ============================================================================
# Weight loader / Загрузчик весов (обе упаковки модели)
# ============================================================================
class _OpsConfig:
    def __init__(self, quant_config):
        self.quant_config = quant_config


class ImageSR:
    """Loaded transformer in its patcher + release settings from file metadata.
    --- Загруженный трансформер в патчере + настройки релиза из метаданных файла."""

    def __init__(self, patcher, metadata):
        self.patcher = patcher
        self.baked_timesteps = json.loads(metadata["baked_timesteps"])
        self.default_timesteps = {int(k): v for k, v in json.loads(metadata["default_timesteps"]).items()}
        self.tile_size = int(metadata["tile_size"])
        self.overlap = float(metadata["overlap"])
        self.scaling_factor = float(metadata["vae_scaling_factor"])

    def timestep_index(self, timestep):
        for i, t in enumerate(self.baked_timesteps):
            if abs(t - timestep) <= 1e-6:
                return i
        raise ValueError(f"timestep {timestep} is not baked into this model; "
                         f"available: {self.baked_timesteps}")


def _is_kandinsky(meta: dict) -> bool:
    """Recognize both packagings by their metadata tags.
    --- Распознавание обеих упаковок по тегам метаданных."""
    return meta.get("model") == MODEL_TAG or meta.get("format") == UNOFFICIAL_TAG


def _unofficial_metadata(meta: dict) -> dict:
    """Translate the single-file packaging config into the converted metadata shape.
    --- Трансляция конфига single-file упаковки в формат метаданных конвертированной."""
    config = json.loads(meta["transformer_config"])
    pipeline = json.loads(meta["model_index"]) if "model_index" in meta else {}
    vae = json.loads(meta["vae_config"]) if "vae_config" in meta else {}
    defaults = (
        ("in_visual_dim", 16), ("out_visual_dim", 16), ("time_dim", 512),
        ("patch_size", (1, 2, 2)), ("model_dim", 2560), ("ff_dim", 10240),
        ("num_visual_blocks", 50), ("axes_dims", (32, 48, 48)),
        ("visual_cond", False), ("baked_latent_size", 128),
    )
    arch = {k: config.get(k, d) for k, d in defaults}
    return {
        "model": MODEL_TAG,
        "architecture": json.dumps(arch),
        "baked_timesteps": json.dumps(config["baked_timesteps"]),
        "default_timesteps": json.dumps(pipeline.get("one_step_t_by_factor", {})),
        "tile_size": str(pipeline.get("tile_size", 1024)),
        "overlap": str(pipeline.get("overlap", 0.25)),
        "vae_scaling_factor": str(vae.get("scaling_factor", 0.3611)),
    }


def load(path, dtype=torch.bfloat16):
    """Load either packaging of Kandinsky ImageSR 2.0 into a ModelPatcher.
    --- Загрузка любой упаковки Kandinsky ImageSR 2.0 в ModelPatcher."""
    load_device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    state_dict, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    metadata = metadata or {}
    if metadata.get("format") == UNOFFICIAL_TAG:
        metadata = _unofficial_metadata(metadata)
        if any(k.startswith("transformer.") for k in state_dict):
            state_dict = {k[len("transformer."):]: v for k, v in state_dict.items()
                          if k.startswith("transformer.")}
    if metadata.get("model") != MODEL_TAG:
        raise ValueError(f"{os.path.basename(path)} is not a Kandinsky ImageSR 2.0 file. "
                         f"--- {os.path.basename(path)} не является файлом Kandinsky ImageSR 2.0.")
    arch = json.loads(metadata["architecture"])
    if arch.pop("visual_cond"):
        raise ValueError("visual_cond checkpoints are not supported. "
                         "--- Чекпоинты visual_cond не поддерживаются.")
    arch.pop("baked_latent_size")
    operations = comfy.ops.manual_cast
    quant_config = comfy.utils.detect_layer_quantization(state_dict, "")
    if quant_config is not None:
        operations = comfy.ops.pick_operations(dtype, dtype, load_device=load_device,
                                               model_config=_OpsConfig(quant_config))
    model = KandinskyImageSR(**arch, num_timesteps=len(json.loads(metadata["baked_timesteps"])),
                             device=offload_device, dtype=dtype, operations=operations)
    comfy.model_management.archive_model_dtypes(model)
    patcher = comfy.model_patcher.CoreModelPatcher(model, load_device=load_device,
                                                   offload_device=offload_device)
    model.load_state_dict(state_dict, strict=True, assign=patcher.is_dynamic())
    logger.info("[AGSoft Kandinsky SR] loaded %s (%.1f GB)", os.path.basename(path),
                sum(t.numel() * t.element_size() for t in state_dict.values()) / 2 ** 30)
    return ImageSR(patcher, metadata)


# ============================================================================
# Tiled helpers / Тайловые helpers
# ============================================================================
def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def tile_grid(height, width, factor, tile_size=1024, overlap=0.25):
    """LQ tile side and tile tops/lefts on the padded image.
    --- Сторона LQ-тайла и позиции тайлов на дополненном изображении."""
    lq_tile = tile_size // factor
    stride = max(1, int(lq_tile * (1.0 - overlap)))
    return (lq_tile, tile_positions(max(height, lq_tile), lq_tile, stride),
            tile_positions(max(width, lq_tile), lq_tile, stride))


def hann(length, start, end, device):
    w = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(length, device=device) / length)
    if start:
        w[: length // 2] = 1.0
    if end:
        w[length // 2:] = 1.0
    return w


def window(size, top, bottom, left, right, device):
    """Boundary-aware Hann window (flat halves at the image border).
    --- Окно Ханна с плоскими половинами на границах изображения."""
    return hann(size, top, bottom, device)[:, None] * hann(size, left, right, device)[None, :]


def estimate_memory(tile_batch, tile_size=1024):
    """Peak activation memory of one bf16 transformer call + latents room.
    --- Пик активаций одного bf16-вызова трансформера + запас под латенты."""
    return tile_batch * (tile_size // 16) ** 2 * 62 * 1024 + 256 * 2 ** 20


@functools.cache
def fast_available(device):
    if not available(device):
        logger.warning("[AGSoft Kandinsky SR] kernels=fast needs CUDA sm80+ and Triton; "
                       "running exact ops on %s", device)
        return False
    return True


# ============================================================================
# Node helpers / Хелперы ноды
# ============================================================================
def _read_header(path: str) -> dict:
    """Only the safetensors JSON header is read (kilobytes), never the weights.
    --- Читается только JSON-заголовок safetensors (килобайты), не веса."""
    try:
        st = os.stat(path)
        key = (st.st_mtime_ns, st.st_size)
        hit = _HEADER_CACHE.get(path)
        if hit is not None and hit[0] == key:
            return hit[1]
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if n <= 0 or n > 64 * 1024 * 1024:
                meta = {}
            else:
                head = json.loads(f.read(n))
                meta = head.get("__metadata__", {})
                if not isinstance(meta, dict):
                    meta = {}
        _HEADER_CACHE[path] = (key, meta)
        return meta
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def _model_files() -> list:
    """Recursive diffusion_models list + metadata filter: any nesting, any name.
    --- Рекурсивный список diffusion_models + фильтр по метаданным: любая вложенность."""
    names = folder_paths.get_filename_list("diffusion_models")
    sig = tuple(names)
    if _SCAN_CACHE["sig"] == sig:
        return _SCAN_CACHE["files"]
    found = []
    for name in names:
        if not name.lower().endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path("diffusion_models", name)
        if path and _is_kandinsky(_read_header(path)):
            found.append(name)
    _SCAN_CACHE["sig"] = sig
    _SCAN_CACHE["files"] = found
    return found


def _load_model(name: str):
    path = folder_paths.get_full_path("diffusion_models", name)
    if not path:
        raise ValueError(f"Model not found: {name} --- Модель не найдена: {name}")
    real = os.path.realpath(path)
    st = os.stat(real)
    key = (real, st.st_mtime_ns, st.st_size)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE.clear()
        _MODEL_CACHE[key] = load(real)
        logger.info("[AGSoft Kandinsky SR] model loaded: %s", name)
    return _MODEL_CACHE[key]


def _load_vae(name: str):
    path = folder_paths.get_full_path("vae", name)
    if not path:
        raise ValueError(f"VAE not found: {name} --- VAE не найдена: {name}")
    real = os.path.realpath(path)
    st = os.stat(real)
    key = (real, st.st_mtime_ns, st.st_size)
    if key not in _VAE_CACHE:
        sd = comfy.utils.load_torch_file(real)
        _VAE_CACHE.clear()
        _VAE_CACHE[key] = comfy.sd.VAE(sd=sd)
        logger.info("[AGSoft Kandinsky SR] VAE loaded: %s", name)
    return _VAE_CACHE[key]


def _creativity_pair(factor: int, creativity: float):
    """Neighbouring baked timesteps and the blend fraction.
    --- Соседние запечённые timestep'ы и доля смешивания."""
    ts = CREATIVITY_TIMESTEPS[factor]
    i = min(int(math.floor(creativity)), len(ts) - 1)
    j = min(i + 1, len(ts) - 1)
    return i, j, creativity - i, ts[i], ts[j]


def _gauss_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable gaussian for color fix / sharpen.
    --- Разделимый гаусс для color fix / sharpen."""
    r = max(1, int(math.ceil(sigma * 3)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-t * t / (2 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    kx = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), kx, groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), ky, groups=c)


def _post_process(out, ref, color_fix, fidelity, sharpen, ratio):
    """Color transfer, fidelity blend and unsharp on the final image.
    --- Перенос цвета, fidelity-бленд и нерезкое маскирование на финале."""
    if color_fix == "wavelet":
        sigma = 4.0 * ratio
        out = out - _gauss_blur(out, sigma) + _gauss_blur(ref, sigma)
    elif color_fix == "adain":
        om = out.mean(dim=(2, 3), keepdim=True)
        osd = out.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        rm = ref.mean(dim=(2, 3), keepdim=True)
        rsd = ref.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        out = (out - om) / osd * rsd + rm
    if fidelity < 1.0:
        out = ref * (1.0 - fidelity) + out * fidelity
    if sharpen > 0.0:
        out = out + sharpen * (out - _gauss_blur(out, 1.0))
    return out.clamp(0.0, 1.0)


def _upscale_pass(handle, vae, image, factor, creativity, seed, denoise,
                  tile_batch, kernels, overlap, progress, cell_offset):
    """One tiled one-step pass: fractional creativity + optional seeded noise.
    --- Один тайловый проход: дробная креативность + опциональный шум по сиду."""
    device = handle.patcher.load_device
    fast = kernels == "fast" and fast_available(device)
    dit = handle.patcher.model
    i, j, frac, t_i, t_j = _creativity_pair(factor, creativity)
    idx_i = handle.timestep_index(t_i)
    idx_j = handle.timestep_index(t_j) if frac > 0 else idx_i
    tile_size, scaling = handle.tile_size, handle.scaling_factor
    height, width = image.shape[:2]

    pixels = image.movedim(-1, 0).unsqueeze(0).float().clamp(0.0, 1.0).contiguous()
    lq_tile, tops, lefts = tile_grid(height, width, factor, tile_size, overlap)
    pad_h, pad_w = max(0, lq_tile - height), max(0, lq_tile - width)
    if pad_h or pad_w:
        pixels = F.pad(pixels, (0, pad_w, 0, pad_h), mode="replicate")
    out_h, out_w = pixels.shape[-2] * factor, pixels.shape[-1] * factor
    accumulator = torch.zeros(1, 3, out_h, out_w, device=device)
    weights = torch.zeros(1, 1, out_h, out_w, device=device)
    cells = [(r, c) for r in range(len(tops)) for c in range(len(lefts))]
    transformer_options = {"prefetch_dynamic_vbars": handle.patcher.is_dynamic()}
    vae_decode = vae.memory_used_decode(
        (tile_batch, 16, tile_size // 8, tile_size // 8), vae.vae_dtype)
    comfy.model_management.load_models_gpu(
        [handle.patcher, vae.patcher],
        memory_required=max(estimate_memory(tile_batch, tile_size), vae_decode),
    )

    for start in range(0, len(cells), tile_batch):
        comfy.model_management.throw_exception_if_processing_interrupted()
        chunk = cells[start:start + tile_batch]
        tiles = [F.interpolate(
            pixels[:, :, tops[r]:tops[r] + lq_tile, lefts[c]:lefts[c] + lq_tile],
            size=(tile_size, tile_size), mode="bicubic", align_corners=False,
        ) for r, c in chunk]
        tiles = torch.cat(tiles).clamp(0.0, 1.0)
        if fast:
            lq = vae_encode_fast(vae, tiles.to(vae.device)).to(device) * scaling
        else:
            lq = vae.encode(tiles.movedim(1, -1)).to(device).float() * scaling
        if denoise > 0.0:
            # CPU generator per tile: one seed gives one result on any card.
            # CPU-генератор на тайл: один сид даёт один результат на любой карте.
            for k in range(lq.shape[0]):
                gen = torch.Generator(device="cpu").manual_seed(
                    (seed + cell_offset + start + k) % (2 ** 63))
                eps = torch.randn(lq[k].shape, generator=gen, dtype=torch.float32).to(device)
                lq[k] = (1.0 - denoise) * lq[k] + denoise * eps
        with comfy.model_management.cuda_device_context(device):
            pred_i = dit(lq.to(dit.dtype), idx_i, fast,
                         transformer_options=transformer_options).float()
            corrected = lq - t_i * pred_i
            if frac > 0:
                pred_j = dit(lq.to(dit.dtype), idx_j, fast,
                             transformer_options=transformer_options).float()
                corrected = corrected * (1.0 - frac) + (lq - t_j * pred_j) * frac
        if fast:
            decoded = vae_decode_fast(vae, (corrected / scaling).to(vae.device)).to(device)
        else:
            decoded = vae.decode(corrected / scaling).to(device).movedim(-1, 1)
        for k, (r, c) in enumerate(chunk):
            w = window(tile_size, r == 0, r == len(tops) - 1,
                       c == 0, c == len(lefts) - 1, device)[None, None]
            top, left = tops[r] * factor, lefts[c] * factor
            accumulator[:, :, top:top + tile_size, left:left + tile_size] += decoded[k:k + 1] * w
            weights[:, :, top:top + tile_size, left:left + tile_size] += w
        if progress is not None:
            progress.update(len(chunk))

    out = (accumulator / weights.clamp_min(1e-6))[:, :, :height * factor, :width * factor]
    del accumulator, weights
    return out, cell_offset + len(cells)


class AGSoftKandinskyImageSRUpscale:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        models = _model_files() or [" "]
        vaes = folder_paths.get_filename_list("vae") or [" "]
        model_default = next((m for m in models if m.endswith("_bf16.safetensors")), models[0])
        vae_default = next((v for v in vaes if os.path.basename(v) == "ae.safetensors"), vaes[0])
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input image(s). --- Входное изображение (или батч).",
                }),
                "model": (models, {
                    "default": model_default,
                    "tooltip": "Kandinsky ImageSR 2.0 transformer (converted or single-file packaging), "
                               "found by metadata in any nested diffusion_models subfolder; file name "
                               "does not matter. --- Трансформер Kandinsky ImageSR 2.0 (конвертированная "
                               "или single-file упаковка), ищется по метаданным в любой вложенной папке "
                               "diffusion_models; имя файла не важно.",
                }),
                "vae": (vaes, {
                    "default": vae_default,
                    "tooltip": "FLUX.1 VAE (ae.safetensors), any nested vae subfolder. "
                               "--- FLUX.1 VAE (ae.safetensors), любая вложенная папка vae.",
                }),
                "scale": (list(SCALES), {
                    "default": "2x",
                    "tooltip": "2x / 4x native; 2x+2x double pass (cleaner on tiny inputs); "
                               "4x->2x supersample (sharper 2x). --- 2x / 4x нативно; 2x+2x двойной "
                               "прогон (чище на мелких входах); 4x->2x суперсэмпл (резче 2x).",
                }),
                "creativity": ("FLOAT", {
                    "default": 4.0, "min": 0.0, "max": 8.0, "step": 0.05,
                    "tooltip": "How much detail the model invents; fractional values blend between "
                               "baked timesteps (integers match the release exactly). "
                               "--- Сколько деталей модель дорисовывает; дробные значения смешивают "
                               "запечённые timestep'ы (целые совпадают с релизом точно).",
                }),
            },
            "optional": {
                "seed": ("INT", {
                    "default": 42, "min": 0, "max": 0xffffffffffffffff,
                    "control_after_generate": True,
                    "tooltip": "Seed of the injected noise (used only when denoise > 0). "
                               "--- Сид вводимого шума (работает только при denoise > 0).",
                }),
                "denoise": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "EXPERIMENTAL: noise added to the latent before the step; 0 = exact "
                               "release behavior, higher = seed-driven variations. "
                               "--- ЭКСПЕРИМЕНТАЛЬНО: шум в латент перед шагом; 0 = точное поведение "
                               "релиза, выше = вариации по сиду.",
                }),
                "fidelity": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Blend with the upscaled input: 1 = full SR, 0 = plain upscale. "
                               "--- Смешивание с увеличенным входом: 1 = полный SR, 0 = обычный апскейл.",
                }),
                "color_fix": (["none", "wavelet", "adain"], {
                    "default": "none",
                    "tooltip": "Transfer color/tone from the input: wavelet keeps SR detail, "
                               "adain matches channel statistics. --- Перенос цвета/тона от входа: "
                               "wavelet сохраняет детали SR, adain выравнивает статистики каналов.",
                }),
                "sharpen": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 2.0, "step": 0.05,
                    "tooltip": "Unsharp mask amount after upscaling. --- Сила нерезкого маскирования "
                               "после апскейла.",
                }),
                "overlap": ("FLOAT", {
                    "default": 0.25, "min": 0.05, "max": 0.75, "step": 0.05,
                    "tooltip": "Shared fraction of neighbouring tiles: more = smoother seams and "
                               "better tile edges, but more tiles (slower); 0.25 is the release "
                               "default. --- Общая доля соседних тайлов: больше = глаже швы и чище "
                               "края тайлов, но больше тайлов (медленнее); 0.25 — дефолт релиза.",
                }),
                "tile_batch_size": ("INT", {
                    "default": 1, "min": 1, "max": 16,
                    "tooltip": "Tiles per model call; more uses more VRAM. "
                               "--- Тайлов на вызов модели; больше = больше VRAM.",
                }),
                "kernels": (["fast", "exact"], {
                    "default": "fast",
                    "tooltip": "fast: fused kernels (CUDA + Triton); exact: reference arithmetic. "
                               "--- fast: fused-кернелы (CUDA + Triton); exact: арифметика референса.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    OUTPUT_TOOLTIPS = (
        "Upscaled image(s). --- Увеличенное изображение (батч).",
        "Run statistics: sizes, timestep, tiles, time, VRAM. --- Статистика прогона: размеры, "
        "timestep, тайлы, время, VRAM.",
    )
    FUNCTION = "upscale"
    CATEGORY = "AGSoft/Image"
    DESCRIPTION = (
        "Kandinsky ImageSR 2.0 upscale with in-node model/VAE loading, metadata-based discovery, "
        "smooth creativity, seed/denoise, fidelity, color fix, sharpen. "
        "--- Апскейл Kandinsky ImageSR 2.0 с загрузкой модели/VAE внутри ноды, поиском по метаданным, "
        "плавной креативностью, seed/denoise, fidelity, color fix, sharpen."
    )

    @classmethod
    def VALIDATE_INPUTS(cls, model=None, vae=None, **kwargs):
        if model == " ":
            return ("No Kandinsky ImageSR models found in diffusion_models. "
                    "--- Модели Kandinsky ImageSR не найдены в diffusion_models.")
        if model and not folder_paths.get_full_path("diffusion_models", model):
            return f"Model not found: {model} --- Модель не найдена: {model}"
        if vae and vae != " " and not folder_paths.get_full_path("vae", vae):
            return f"VAE not found: {vae} --- VAE не найдена: {vae}"
        return True

    @classmethod
    def IS_CHANGED(cls, model=None, vae=None, **kwargs):
        sig = []
        for folder, name in (("diffusion_models", model), ("vae", vae)):
            path = folder_paths.get_full_path(folder, name) if name else None
            if path and os.path.exists(path):
                st = os.stat(path)
                sig.append((st.st_mtime_ns, st.st_size))
        return tuple(sig) if sig else float("nan")

    def upscale(self, image, model, vae, scale, creativity, seed=42, denoise=0.0,
                fidelity=1.0, color_fix="none", sharpen=0.0, overlap=0.25,
                tile_batch_size=1, kernels="fast") -> tuple:
        handle = _load_model(model)
        vae_handle = _load_vae(vae)
        if hasattr(vae_handle, "latent_channels") and vae_handle.latent_channels != 16:
            raise ValueError(
                "This node needs the FLUX.1 VAE (ae.safetensors, 16 latent channels). "
                "--- Нужна FLUX.1 VAE (ae.safetensors, 16 латентных каналов)."
            )
        factor, passes, out_scale = SCALES[scale]
        device = handle.patcher.load_device
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()

        total_tiles = 0
        for img in image:
            h, w = img.shape[:2]
            for p in range(passes):
                ph, pw = (h, w) if p == 0 else (h * factor, w * factor)
                _, tops, lefts = tile_grid(ph, pw, factor, handle.tile_size, overlap)
                total_tiles += len(tops) * len(lefts)
        progress = comfy.utils.ProgressBar(max(1, total_tiles))

        results = []
        for img in image:
            in_h, in_w = img.shape[:2]
            src = img.movedim(-1, 0).unsqueeze(0).float().clamp(0.0, 1.0)
            cur = img
            offset = 0
            for p in range(passes):
                out, offset = _upscale_pass(
                    handle, vae_handle, cur, factor, creativity, seed, denoise,
                    tile_batch_size, kernels, overlap, progress, offset,
                )
                if p < passes - 1:
                    cur = out[0].movedim(0, -1).cpu()
            final_h, final_w = in_h * out_scale, in_w * out_scale
            if out.shape[-2] != final_h or out.shape[-1] != final_w:
                out = F.interpolate(out, size=(final_h, final_w), mode="bicubic",
                                    align_corners=False, antialias=True)
            if color_fix != "none" or fidelity < 1.0 or sharpen > 0.0:
                ref_up = F.interpolate(src.to(device), size=(final_h, final_w),
                                       mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                out = _post_process(out, ref_up, color_fix, fidelity, sharpen, out_scale)
                del ref_up
            results.append(out[0].movedim(0, -1).cpu())
            del out

        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == "cuda" else 0.0
        out_img = torch.stack(results)
        _, _, frac, t_i, t_j = _creativity_pair(factor, creativity)
        t_eff = t_i + frac * (t_j - t_i)
        info = (f"{in_w}x{in_h} -> {out_img.shape[2]}x{out_img.shape[1]} | {scale} | "
                f"t={t_eff:.3f} | tiles={total_tiles} | {elapsed:.1f}s | "
                f"VRAM {peak:.1f}GB | {os.path.basename(model)}")
        logger.info("[AGSoft Kandinsky SR] %s", info)
        return (out_img, info)


NODE_CLASS_MAPPINGS = {
    "AGSoftKandinskyImageSRUpscale": AGSoftKandinskyImageSRUpscale,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftKandinskyImageSRUpscale": "🖼️✨AGSoft Kandinsky Image SR Upscale",
}
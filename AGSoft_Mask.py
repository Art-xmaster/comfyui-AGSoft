"""
==============================================================================
 AGSoft_Mask.py
==============================================================================
 Нода / Node: 🎭AGSoft Mask Preview · 🎭AGSoft Mask Preview Plus ·
              🖼️🎭AGSoft Image / Mask Overlay
 Версия / Version: v12.29r10
 Автор / Author: AGSoft
 Дата / Date: 29.12.2026
------------------------------------------------------------------------------
 Описание / Description:
 EN:
   Three nodes with PASS-THROUGH outputs. Delivery copies the proven
   AGSoft_Inpaint pipeline: the server keeps per-node state (token + stamp +
   meta) and serves the PNGs through its own /agsoft/mask/file route; the
   panel polls /agsoft/mask/state once per second and also refreshes on the
   executed event, so the preview survives a page reload without a rerun.
   Mask Preview Plus has TWO outputs: mask is the normalized input passed
   through unchanged; mask_processed applies the panel edits (binary cut at
   threshold, then invert) to the full batch at full resolution. The edits
   live in real widgets (invert, binary, threshold) hidden by the panel, so
   they are graph inputs: the core cache key covers them and IS_CHANGED is
   NOT overridden. The binary compare runs on the 8-bit scale exactly like
   the client preview, so the viewport and mask_processed match pixel for
   pixel. The preview PNG stays the RAW mask; the panel renders the edits
   live and shows a Queue hint until the next run catches the output up.
   Image / Mask Overlay (class name AGSoftImageMaskPreview is frozen for old
   workflows) is ONE picture with the mask painted over it. Its tint widgets
   (overlay_enabled, overlay_color, overlay_opacity) drive both the viewport
   and the third output overlay_image: the full-resolution, full-batch image
   blended in the selected colour at the selected opacity. The server bakes
   the preview overlay with the same tint. Palette row mirrors Outpaint.
   Masks are written as OPAQUE "L" PNGs exactly like Inpaint; the client
   rebuilds ALPHA from RED with the Inpaint loop. PNGs are capped on the long
   side, written atomically into temp/agsoft_mask_preview/<run_key> and
   reused via a content-addressed cache (tensor fingerprint + tint where it
   changes bytes + version salt) with LRU trim.
 RU:
   Три ноды со СКВОЗНЫМИ выходами. Доставка копирует проверенный конвейер
   AGSoft_Inpaint: сервер хранит состояние по id ноды (token + stamp + meta)
   и отдаёт PNG собственным роутом /agsoft/mask/file; панель опрашивает
   /agsoft/mask/state раз в секунду и обновляется по событию executed,
   поэтому превью переживает перезагрузку страницы без повторного прогона.
   У Mask Preview Plus ДВА выхода: mask — нормализованный вход без изменений;
   mask_processed применяет правки панели (бинарный срез по порогу, затем
   инверсия) ко всему батчу в полном разрешении. Правки живут в настоящих
   виджетах (invert, binary, threshold), скрытых панелью, то есть являются
   входами графа: ключ кэша ядра их учитывает, IS_CHANGED НЕ переопределяется.
   Бинарное сравнение идёт по 8-битной шкале точь-в-точь как в клиентском
   превью, поэтому viewport и mask_processed совпадают пиксель в пиксель.
   Превью-PNG остаётся СЫРОЙ маской; панель рисует правки живьём и показывает
   подсказку Queue, пока следующий прогон не догонит выход.
   Image / Mask Overlay (имя класса AGSoftImageMaskPreview заморожено для
   старых воркфлоу) — ОДНА картинка с маской поверх. Виджеты тинта
   (overlay_enabled, overlay_color, overlay_opacity) управляют и viewport,
   и третьим выходом overlay_image: изображение в полном разрешении и полном
   батче, смешанное выбранным цветом с выбранной прозрачностью. Сервер
   запекает превью-overlay тем же тинтом. Ряд палитры повторяет Outpaint.
   Маски пишутся НЕпрозрачными «L» PNG точь-в-точь как Inpaint; клиент
   восстанавливает ALPHA из RED циклом Inpaint. PNG ограничиваются по
   длинной стороне, пишутся атомарно в temp/agsoft_mask_preview/<run_key>
   и переиспользуются контентным кэшем (отпечаток тензора + тинт там, где он
   меняет байты + соль версии) с LRU-тримом.
 Возможности / Features:
 ⚡ Plus dual outputs: raw pass-through + processed (binary cut, then invert)
 ⚡ Два выхода Plus: сырой сквозной + обработанный (срез, затем инверсия)
 ⚡ Hidden Plus widgets are graph inputs: deterministic cache, WYSIWYG output
 ⚡ Скрытые виджеты Plus — входы графа: детерминированный кэш, WYSIWYG-выход
 ⚡ overlay_image output baked with the selected tint; Outpaint-style palette
 ⚡ Выход overlay_image выбранным тинтом; палитра как в Outpaint
 ⚡ Inpaint-style delivery: per-node state, own file route, 1 s poll + event
 ⚡ Доставка как в Inpaint: состояние по ноде, свой роут файлов, poll + событие
 ⚡ Temp content cache + LRU, atomic PNG, stats and 256-bin histograms
 ⚡ Контентный temp-кэш + LRU, атомарные PNG, статистика и гистограммы
==============================================================================
"""

import asyncio
import hashlib
import logging
import os
import shutil
import time
import uuid
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import folder_paths

try:
    from aiohttp import web
    from server import PromptServer
except ImportError:
    web = None
    PromptServer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# print("[AGSoft Mask] v12.29r10 loaded (Image/Mask Overlay rename, Plus dual outputs, hidden Plus widgets)")

VERSION_SALT = "agsoft-mask-12.29r10"
NAMESPACE = "agsoft_mask_preview"
PREVIEW_MAX_SIDE = 1600
MAX_PREVIEW_FRAMES = 64
MAX_CACHE_RUNS = 24
FP_CACHE_LIMIT = 32
CHUNK = 8 * 1024 * 1024
FILE_CHUNK = 1024 * 1024
SOFT_LO = 5
SOFT_HI = 250
OVERLAY_ALPHA = 0.45
OVERLAY_COLOR = "#ff2626"

_FP_CACHE: "OrderedDict[Tuple, str]" = OrderedDict()
_STATE: Dict[str, Dict[str, Any]] = {}

_server = None
if PromptServer is not None and hasattr(PromptServer, "instance"):
    _server = PromptServer.instance


def _T(en: str, ru: str) -> str:
    return en + "\n---\n" + ru


def _hex_norm(text: str) -> str:
    """#rgb / #rrggbb -> lowercase #rrggbb; invalid input falls back to the default.
    ---
    #rgb / #rrggbb -> нижний регистр #rrggbb; невалидное значение откатывается к дефолту."""
    s = str(text or "").strip().lstrip("#").lower()
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6 or any(ch not in "0123456789abcdef" for ch in s):
        return OVERLAY_COLOR
    return "#" + s


def _hex_rgb(text: str) -> Tuple[float, float, float]:
    """Normalized hex -> 0..1 triple. / Нормализованный hex -> тройка 0..1."""
    s = _hex_norm(text)[1:]
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


def _tensor_fp(t: torch.Tensor) -> str:
    """Chunked content fingerprint; a sampled edge guard defeats id/ptr reuse.
    ---
    Чанковый отпечаток содержимого; выборка по краям защищает от id/ptr reuse."""
    flat = t.contiguous().reshape(-1)
    n = int(flat.numel())
    edge = flat[:32].tolist() + flat[max(0, n - 32):].tolist()
    key = (id(t), tuple(t.shape), str(t.dtype), t.data_ptr(), n, tuple(edge))
    hit = _FP_CACHE.get(key)
    if hit is not None:
        _FP_CACHE.move_to_end(key)
        return hit
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{tuple(t.shape)}|{t.dtype}".encode("utf-8"))
    raw = flat.view(torch.uint8) if flat.dtype != torch.uint8 else flat
    mv = memoryview(raw.numpy())
    for i in range(0, len(mv), CHUNK):
        h.update(mv[i:i + CHUNK])
    digest = h.hexdigest()
    _FP_CACHE[key] = digest
    while len(_FP_CACHE) > FP_CACHE_LIMIT:
        _FP_CACHE.popitem(last=False)
    return digest


def _run_dir(run_key: str) -> str:
    base = os.path.realpath(os.path.join(folder_paths.get_temp_directory(), NAMESPACE))
    path = os.path.realpath(os.path.join(base, os.path.basename(str(run_key))))
    try:
        inside = os.path.commonpath([path, base]) == base
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(_T("Run directory escapes temp", "Каталог запуска вне temp"))
    os.makedirs(path, exist_ok=True)
    return path


def _within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _lru_trim() -> None:
    base = os.path.realpath(os.path.join(folder_paths.get_temp_directory(), NAMESPACE))
    try:
        entries = [e for e in os.scandir(base) if e.is_dir()]
        entries.sort(key=lambda e: e.stat().st_mtime)
        excess = len(entries) - MAX_CACHE_RUNS
        for e in entries[:excess] if excess > 0 else []:
            shutil.rmtree(e.path, ignore_errors=True)
    except OSError as err:
        logger.debug("[AGSoft Mask] LRU trim skipped: %s", err)


def _atomic_png(arr: np.ndarray, path: str, mode: str) -> None:
    tmp = path + ".part"
    try:
        Image.fromarray(arr, mode).save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError as err:
                logger.debug("[AGSoft Mask] part cleanup: %s", err)


def _norm_mask(t: torch.Tensor) -> torch.Tensor:
    """Normalize any mask-like tensor to float32 [B,H,W] 0..1 on CPU.
    ---
    Приводит маскоподобный тензор к float32 [B,H,W] 0..1 на CPU."""
    if not isinstance(t, torch.Tensor):
        raise ValueError(_T("MASK input must be a tensor", "Вход MASK должен быть тензором"))
    m = t.detach().cpu()
    if m.dtype != torch.float32:
        m = m.float()
    if m.dim() == 2:
        m = m.unsqueeze(0)
    elif m.dim() == 4:
        if m.shape[1] <= 4 and m.shape[-1] > 4:
            m = m[:, 0] if m.shape[1] == 1 else m.mean(dim=1)
        else:
            m = m[..., 0] if m.shape[-1] == 1 else m.mean(dim=-1)
    elif m.dim() != 3:
        raise ValueError(_T("Unsupported MASK dims", "Неподдерживаемая размерность MASK")
                         + f": {tuple(t.shape)}")
    if m.numel() == 0 or m.shape[0] == 0:
        logger.warning("[AGSoft Mask] empty MASK batch, black fallback / пустой батч MASK, чёрный фолбэк")
        m = torch.zeros((1, 64, 64), dtype=torch.float32)
    if float(m.max()) > 1.5:
        m = m / 255.0
    return m.clamp(0.0, 1.0).contiguous()


def _norm_image(t: torch.Tensor) -> torch.Tensor:
    """Normalize any image-like tensor to float32 [N,H,W,3] 0..1 on CPU.
    ---
    Приводит изображенческий тензор к float32 [N,H,W,3] 0..1 на CPU."""
    if not isinstance(t, torch.Tensor):
        raise ValueError(_T("IMAGE input must be a tensor", "Вход IMAGE должен быть тензором"))
    v = t.detach().cpu()
    if v.dtype != torch.float32:
        v = v.float()
    if v.dim() == 2:
        v = v.unsqueeze(0).unsqueeze(-1)
    elif v.dim() == 3:
        if v.shape[0] <= 4 and v.shape[-1] > 4:
            v = v.permute(1, 2, 0).unsqueeze(0)
        else:
            v = v.unsqueeze(0)
    elif v.dim() == 5:
        v = v.reshape(-1, v.shape[-3], v.shape[-2], v.shape[-1])
    elif v.dim() != 4:
        raise ValueError(_T("Unsupported IMAGE dims", "Неподдерживаемая размерность IMAGE")
                         + f": {tuple(t.shape)}")
    c = v.shape[-1]
    if c == 1:
        v = v.repeat(1, 1, 1, 3)
    elif c == 2:
        v = torch.cat([v[..., :1].repeat(1, 1, 1, 3), v[..., 1:2]], dim=-1)
    elif c > 3:
        v = v[..., :3]
    if v.numel() == 0 or v.shape[0] == 0:
        logger.warning("[AGSoft Mask] empty IMAGE batch, black fallback / пустой батч IMAGE, чёрный фолбэк")
        v = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    if float(v.max()) > 1.5:
        v = v / 255.0
    return v.clamp(0.0, 1.0).contiguous()


def _mask_u8(m: torch.Tensor) -> np.ndarray:
    return (m.contiguous().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


def _process_mask(m: torch.Tensor, invert: bool, binary: bool, threshold: float) -> torch.Tensor:
    """Binary cut THEN invert, on the 8-bit scale so the client preview matches 1:1.
    ---
    Срез, ЗАТЕМ инверсия, по 8-битной шкале — клиентское превью совпадает 1:1."""
    out = m
    if binary:
        thr = int(round(float(threshold) * 255.0))
        out = ((m * 255.0).round() >= thr).to(torch.float32)
    if invert:
        out = 1.0 - out
    return out.clamp(0.0, 1.0).contiguous()


def _cap_size(w: int, h: int) -> Tuple[int, int]:
    scale = min(1.0, PREVIEW_MAX_SIDE / float(max(w, h)))
    return max(1, round(w * scale)), max(1, round(h * scale))


def _resize_arr(arr: np.ndarray, size: Tuple[int, int], nearest: bool) -> np.ndarray:
    if arr.shape[0] == size[1] and arr.shape[1] == size[0]:
        return arr
    mode = "L" if arr.ndim == 2 else ("RGBA" if arr.shape[2] == 4 else "RGB")
    img = Image.fromarray(arr, mode).resize(size, Image.NEAREST if nearest else Image.LANCZOS)
    return np.asarray(img)


def _blend_overlay(img_u8: np.ndarray, mask_u8: np.ndarray,
                   rgb: Tuple[float, float, float], alpha: float) -> np.ndarray:
    """Inpaint _tint_preview blend with the SELECTED colour, baked to RGB.
    ---
    Смешение Inpaint _tint_preview ВЫБРАННЫМ цветом, запечённое в RGB."""
    w = (mask_u8.astype(np.float32) / 255.0) * float(alpha)
    col = np.array(rgb, dtype=np.float32) * 255.0
    base = img_u8.astype(np.float32)
    out = base * (1.0 - w[..., None]) + col * w[..., None]
    return out.round().clip(0, 255).astype(np.uint8)


def _file_entry(key: str, name: str) -> Dict[str, str]:
    return {"filename": name, "subfolder": NAMESPACE + "/" + key, "type": "temp"}


def _frame_stats(frame: torch.Tensor, u8: np.ndarray) -> Tuple[Dict[str, float], List[int], float]:
    hist = np.bincount(u8.reshape(-1), minlength=256).tolist()
    soft = float(np.mean((u8 > SOFT_LO) & (u8 < SOFT_HI)))
    rec = {"min": float(frame.min()), "max": float(frame.max()), "mean": float(frame.mean())}
    return rec, hist, soft


def _publish(uid: str, kind: str, key: str, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Per-node state like Inpaint: token + stamp + meta, served by the route.
    ---
    Состояние по ноде как в Inpaint: token + stamp + meta, отдаётся роутом."""
    token = uuid.uuid4().hex[:12]
    meta["stamp"] = int(time.time() * 1000)
    meta["token"] = token
    meta["node"] = uid
    if uid:
        _STATE[uid] = {"kind": kind, "key": key, "token": token,
                       "stamp": meta["stamp"], "meta": meta}
    os.utime(_run_dir(key), None)
    _lru_trim()
    return meta


def _mask_run(mask: torch.Tensor, kind: str, with_stats: bool, uid: str,
              invert: bool = False, binary: bool = False,
              threshold: float = 0.5) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    m = _norm_mask(mask)
    total = int(m.shape[0])
    truncated = total > MAX_PREVIEW_FRAMES
    prev = m[:MAX_PREVIEW_FRAMES]
    b, h, w = (int(x) for x in prev.shape)
    # The preview PNG is the RAW mask: edit widgets change the graph output,
    # not these bytes, so they stay out of the artifact key (§10.2).
    # Превью-PNG — СЫРАЯ маска: виджеты правок меняют выход графа, а не эти
    # байты, поэтому в ключ артефакта не входят (§10.2).
    key = hashlib.blake2b(
        (VERSION_SALT + "|mask|" + kind + "|" + _tensor_fp(prev)).encode("utf-8"), digest_size=16
    ).hexdigest()
    rd = _run_dir(key)
    pw, ph = _cap_size(w, h)
    mask_files: List[Dict[str, str]] = []
    stats: List[Dict[str, float]] = []
    hist: List[List[int]] = []
    softs: List[float] = []
    for i in range(b):
        frame = prev[i]
        u8 = _mask_u8(frame)
        name = f"mask_{i:03d}.png"
        path = os.path.join(rd, name)
        if not os.path.isfile(path):
            _atomic_png(_resize_arr(u8, (pw, ph), True), path, "L")
        mask_files.append(_file_entry(key, name))
        if with_stats:
            rec, hg, soft = _frame_stats(frame, u8)
            stats.append(rec)
            hist.append(hg)
            softs.append(soft)
    meta: Dict[str, Any] = {
        "kind": kind, "display": f"{w} × {h}", "count": b, "mask_count": b,
        "width": w, "height": h, "preview": [pw, ph],
        "scaled": (pw != w or ph != h), "truncated": truncated, "total": total,
        "mask_files": mask_files, "has_overlay": False,
    }
    if with_stats:
        meta["stats"] = stats
        meta["hist"] = hist
        meta["soft"] = softs
    if kind == "plus":
        meta["invert"] = bool(invert)
        meta["binary"] = bool(binary)
        meta["threshold"] = float(threshold)
    meta = _publish(uid, kind, key, meta)
    processed = _process_mask(m, invert, binary, threshold) if kind == "plus" else m
    return {"images": mask_files, "agsoft_mask": meta}, m, processed


def _combo_run(image: torch.Tensor, mask: Optional[torch.Tensor], uid: str,
               overlay_enabled: bool, overlay_color: str,
               overlay_opacity: float) -> Tuple[Dict[str, Any], torch.Tensor,
                                               torch.Tensor, torch.Tensor]:
    v = _norm_image(image)
    n, h, w = int(v.shape[0]), int(v.shape[1]), int(v.shape[2])
    m = _norm_mask(mask) if mask is not None else None
    hexv = _hex_norm(overlay_color)
    rgb = _hex_rgb(hexv)
    alpha = float(min(1.0, max(0.0, float(overlay_opacity))))
    enabled = bool(overlay_enabled)
    mask_w = mask_h = mask_total = 0
    mismatch = False
    expanded = False
    mask_fp = "none"
    if m is not None:
        mask_h, mask_w = int(m.shape[1]), int(m.shape[2])
        mask_fp = _tensor_fp(m)
        if m.shape[0] == 1 and n > 1:
            m = m.expand(n, -1, -1)
            expanded = True
        mask_total = int(m.shape[0])
        mismatch = mask_total != n
    pairs = min(n, mask_total) if m is not None else n
    truncated = pairs > MAX_PREVIEW_FRAMES
    pairs = min(pairs, MAX_PREVIEW_FRAMES)
    vp = v[:pairs]
    mp = m[:pairs] if m is not None else None
    # Tint changes the baked overlay bytes, so it belongs in the artifact key.
    # Тинт меняет байты запечённого overlay, поэтому входит в ключ артефактов.
    fp = (VERSION_SALT + "|combo|" + _tensor_fp(vp) + "|" + mask_fp
          + f"|{n}|{pairs}|{int(expanded)}|{hexv}|{alpha:.4f}|{int(enabled)}")
    key = hashlib.blake2b(fp.encode("utf-8"), digest_size=16).hexdigest()
    rd = _run_dir(key)
    pw, ph = _cap_size(w, h)
    image_files: List[Dict[str, str]] = []
    mask_files: List[Dict[str, str]] = []
    overlay_files: List[Dict[str, str]] = []
    for i in range(pairs):
        u8 = (vp[i].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        img_arr = _resize_arr(u8, (pw, ph), False)
        name = f"image_{i:03d}.png"
        path = os.path.join(rd, name)
        if not os.path.isfile(path):
            _atomic_png(img_arr, path, "RGB")
        image_files.append(_file_entry(key, name))
        if mp is not None:
            m_arr = _resize_arr(_mask_u8(mp[i]), (pw, ph), True)
            mname = f"mask_{i:03d}.png"
            mpath = os.path.join(rd, mname)
            if not os.path.isfile(mpath):
                _atomic_png(m_arr, mpath, "L")
            mask_files.append(_file_entry(key, mname))
            oname = f"overlay_{i:03d}.png"
            opath = os.path.join(rd, oname)
            if not os.path.isfile(opath):
                _atomic_png(_blend_overlay(img_arr, m_arr, rgb, alpha), opath, "RGB")
            overlay_files.append(_file_entry(key, oname))
    meta: Dict[str, Any] = {
        "kind": "combo", "display": f"{w} × {h}", "count": pairs,
        "mask_count": pairs if mp is not None else 0,
        "width": w, "height": h, "preview": [pw, ph],
        "scaled": (pw != w or ph != h),
        "mask_width": mask_w, "mask_height": mask_h,
        "mask_resized": mp is not None and (mask_w != w or mask_h != h),
        "batch_mismatch": mismatch, "image_total": n, "mask_total": mask_total,
        "truncated": truncated,
        "image_files": image_files, "mask_files": mask_files,
        "overlay_files": overlay_files, "has_overlay": mp is not None,
        "overlay_color": hexv, "overlay_alpha": alpha, "overlay_enabled": enabled,
    }
    meta = _publish(uid, "combo", key, meta)
    out_mask = m if m is not None else torch.zeros((n, h, w), dtype=torch.float32)
    # Full-res, full-batch blend; tail frames reuse the last mask (Inpaint rule).
    # Полное разрешение, полный батч; хвостовые кадры повторяют последнюю маску.
    if m is None or not enabled or alpha <= 0.0:
        overlay_out = v
    else:
        mm = m
        if int(mm.shape[1]) != h or int(mm.shape[2]) != w:
            mm = F.interpolate(mm.unsqueeze(1), size=(h, w), mode="nearest").squeeze(1)
        idx = torch.arange(n).clamp(max=int(mm.shape[0]) - 1)
        a = (mm[idx] * alpha).unsqueeze(-1)
        col = torch.tensor(rgb, dtype=torch.float32).view(1, 1, 1, 3)
        overlay_out = (v * (1.0 - a) + col * a).clamp(0.0, 1.0).contiguous()
    return {"images": image_files + mask_files, "agsoft_mask": meta}, v, out_mask, overlay_out


def _read_chunk(path: str, offset: int, size: int) -> bytes:
    """Blocking read for to_thread; seek plus read, never sendfile.
    ---
    Блокирующее чтение для to_thread; seek плюс read, без sendfile."""
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(size)


if _server is not None and web is not None and not hasattr(_server, "_agsoft_mask_routes"):
    try:
        @_server.routes.get("/agsoft/mask/state")
        async def agsoft_mask_state(request: web.Request) -> web.Response:
            uid = str(request.query.get("node_id", ""))
            return web.json_response(dict(_STATE.get(uid, {})),
                                     headers={"Cache-Control": "no-store"})

        @_server.routes.get("/agsoft/mask/file")
        async def agsoft_mask_file(request: web.Request) -> web.Response:
            uid = str(request.query.get("node_id", ""))
            kind = str(request.query.get("kind", "mask"))
            token = str(request.query.get("token", ""))
            state = _STATE.get(uid)
            if not state or token != str(state.get("token", "")):
                return web.json_response({"error": "unknown source"}, status=404)
            if kind not in ("image", "mask", "overlay"):
                return web.json_response({"error": "bad kind"}, status=400)
            try:
                index = int(request.query.get("index", "0"))
            except ValueError:
                index = -1
            if index < 0 or index >= MAX_PREVIEW_FRAMES:
                return web.json_response({"error": "bad index"}, status=400)
            base = os.path.realpath(_run_dir(str(state["key"])))
            real = os.path.realpath(os.path.join(base, f"{kind}_{index:03d}.png"))
            if not _within(real, base) or not os.path.isfile(real):
                return web.json_response({"error": "no file"}, status=404)
            size = os.path.getsize(real)
            resp = web.StreamResponse(headers={
                "Content-Type": "image/png", "Content-Length": str(size),
                "Cache-Control": "no-store",
            })
            await resp.prepare(request)
            offset = 0
            try:
                while offset < size:
                    chunk = await asyncio.to_thread(_read_chunk, real, offset, FILE_CHUNK)
                    if not chunk:
                        break
                    await resp.write(chunk)
                    offset += len(chunk)
                await resp.write_eof()
            except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError) as exc:
                logger.debug("[AGSoft Mask] client dropped preview: %s", exc)
            return resp

        _server._agsoft_mask_routes = True
    except Exception as exc:
        logger.error("[AGSoft Mask] route registration failed: %s", exc)


class AGSoftMaskPreview:
    """Minimal mask viewer with pass-through / Минимальный вьювер маски со сквозным выходом."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {"mask": ("MASK", {"tooltip": _T(
                "Mask batch to preview. Values are clamped to 0..1; arrows or Left/Right browse frames.",
                "Батч масок для просмотра. Значения приводятся к 0..1; стрелки или Left/Right листают кадры.",
            )})},
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("mask",)
    OUTPUT_TOOLTIPS = (_T("The input mask, normalized, passed through unchanged.",
                          "Входная маска, нормализованная, без изменений."),)
    FUNCTION = "run"
    CATEGORY = "AGSoft/Mask"
    OUTPUT_NODE = True
    WEB_DIRECTORY = "./web/js"
    DESCRIPTION = _T(
        "Simple mask preview with a pass-through MASK output: fit-to-view, batch arrows, size status.",
        "Простое превью маски со сквозным выходом MASK: вписка, стрелки батча, статус размера.",
    )

    def run(self, mask: torch.Tensor, unique_id: Any = None) -> Dict[str, Any]:
        uid = str(unique_id) if unique_id is not None else ""
        ui, out, _ = _mask_run(mask, "mask", False, uid)
        return {"ui": ui, "result": (out,)}


class AGSoftMaskPreviewPlus:
    """Inspector with raw + processed outputs / Инспектор с сырым и обработанным выходами."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "mask": ("MASK", {"tooltip": _T(
                    "Mask batch to inspect. Wheel zoom, drag pan, Space/F fit, 1 actual pixels, "
                    "B binary, I invert, T threshold with live histogram and coverage.",
                    "Батч масок для инспекции. Колесо зум, драг пан, Space/F вписка, 1 реальные пиксели, "
                    "B бинарный, I инверсия, T порог с живой гистограммой и coverage.",
                )}),
                "invert": ("BOOLEAN", {"default": False, "tooltip": _T(
                    "Invert the view AND the mask_processed output: white becomes black. "
                    "Applied AFTER the binary cut. The panel Inv button writes this field.",
                    "Инвертировать вид И выход mask_processed: белое становится чёрным. "
                    "Применяется ПОСЛЕ бинарного среза. Кнопка Inv панели пишет это поле.",
                )}),
                "binary": ("BOOLEAN", {"default": False, "tooltip": _T(
                    "Hard-cut the view AND mask_processed at the threshold: values >= T become 1, "
                    "below become 0. Off = soft grayscale. The panel Bin button writes this field.",
                    "Жёсткий срез вида И mask_processed по порогу: значения >= T становятся 1, "
                    "ниже — 0. Выкл = мягкие полутона. Кнопка Bin панели пишет это поле.",
                )}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                                        "tooltip": _T(
                    "Cut level 0..1 for the binary mode; the panel T slider writes this field. "
                    "Compared on the 8-bit scale exactly like the preview, so view = output.",
                    "Уровень среза 0..1 для бинарного режима; ползунок T панели пишет это поле. "
                    "Сравнение по 8-битной шкале точь-в-точь как в превью: вид = выход.",
                )}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MASK", "MASK")
    RETURN_NAMES = ("mask", "mask_processed")
    OUTPUT_TOOLTIPS = (
        _T("The input mask, normalized, passed through unchanged.",
           "Входная маска, нормализованная, без изменений."),
        _T("The mask after the panel edits: binary cut at the threshold, then invert. "
           "Equals the first output when both edits are off. Matches the viewport pixel for pixel.",
           "Маска после правок панели: бинарный срез по порогу, затем инверсия. "
           "Равна первому выходу, когда обе правки выключены. Совпадает с viewport пиксель в пиксель."),
    )
    FUNCTION = "run"
    CATEGORY = "AGSoft/Mask"
    OUTPUT_NODE = True
    WEB_DIRECTORY = "./web/js"
    DESCRIPTION = _T(
        "Mask inspector with TWO outputs: raw pass-through MASK plus mask_processed reflecting the "
        "panel edits (Bin/T/Inv, hidden widgets). Zoom/pan, histogram with live coverage, batch arrows. "
        "Press Queue after changing the edits to refresh mask_processed.",
        "Инспектор масок с ДВУМЯ выходами: сквозной сырой MASK плюс mask_processed с правками панели "
        "(Bin/T/Inv, скрытые виджеты). Зум/пан, гистограмма с live-coverage, стрелки батча. "
        "После смены правок нажмите Queue, чтобы обновить mask_processed.",
    )

    def run(self, mask: torch.Tensor, invert: bool = False, binary: bool = False,
            threshold: float = 0.5, unique_id: Any = None) -> Dict[str, Any]:
        uid = str(unique_id) if unique_id is not None else ""
        ui, raw, processed = _mask_run(mask, "plus", True, uid, invert, binary, threshold)
        return {"ui": ui, "result": (raw, processed)}


class AGSoftImageMaskPreview:
    """Single-picture overlay compositor / Композитор одной картинки с overlay."""

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": _T(
                    "Image batch to preview. The mask is painted over this single picture.",
                    "Батч изображений для просмотра. Маска рисуется поверх этой единственной картинки.",
                )}),
                "overlay_enabled": ("BOOLEAN", {"default": True, "tooltip": _T(
                    "Paint the mask over the image. Controls the panel overlay AND the "
                    "overlay_image output; off = overlay_image equals image.",
                    "Рисовать маску поверх картинки. Управляет overlay в панели И выходом "
                    "overlay_image; выкл = overlay_image равен image.",
                )}),
                "overlay_color": ("STRING", {"default": OVERLAY_COLOR, "tooltip": _T(
                    "Mask tint colour, #rgb or #rrggbb. The panel palette writes this field; "
                    "type a custom hex here. Used by the viewport AND overlay_image.",
                    "Цвет тинта маски, #rgb или #rrggbb. Палитра панели пишет это поле; "
                    "свой hex можно вписать вручную. Используется viewport И overlay_image.",
                )}),
                "overlay_opacity": ("FLOAT", {"default": OVERLAY_ALPHA, "min": 0.0, "max": 1.0,
                                              "step": 0.01, "tooltip": _T(
                    "Mask tint opacity 0..1. The Op slider writes this field. "
                    "Used by the viewport AND overlay_image.",
                    "Прозрачность тинта маски 0..1. Ползунок Op пишет это поле. "
                    "Используется viewport И overlay_image.",
                )}),
            },
            "optional": {"mask": ("MASK", {"tooltip": _T(
                "Optional mask painted over the image. Batch 1 expands; different sizes are "
                "NEAREST-resized. Tail image frames reuse the last mask in overlay_image.",
                "Опциональная маска поверх картинки. Батч 1 расширяется; разные размеры "
                "подгоняются NEAREST. Хвостовые кадры в overlay_image повторяют последнюю маску.",
            )})},
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "overlay_image")
    OUTPUT_TOOLTIPS = (
        _T("The input image, normalized, passed through.",
           "Входное изображение, нормализованное, сквозное."),
        _T("The connected mask, or zeros when absent.",
           "Подключённая маска, либо нули при её отсутствии."),
        _T("The image with the mask painted in the selected colour at the selected opacity, "
           "full resolution and full batch. Equals image when the overlay is off, no mask is "
           "connected or opacity is zero.",
           "Изображение с маской, нарисованной выбранным цветом с выбранной прозрачностью, "
           "полное разрешение и полный батч. Равно image при выключенном overlay, без маски "
           "или при нулевой прозрачности."),
    )
    FUNCTION = "run"
    CATEGORY = "AGSoft/Mask"
    OUTPUT_NODE = True
    WEB_DIRECTORY = "./web/js"
    DESCRIPTION = _T(
        "One picture with the mask painted over it: Outpaint-style palette + hex field, opacity "
        "slider, batch arrows. Outputs pass-through IMAGE/MASK plus overlay_image baked with the "
        "selected tint. Press Queue after changing the tint to refresh overlay_image.",
        "Одна картинка с маской поверх: палитра как в Outpaint + hex-поле, ползунок прозрачности, "
        "стрелки батча. Выходы: сквозные IMAGE/MASK плюс overlay_image, запечённый выбранным "
        "тинтом. После смены тинта нажмите Queue, чтобы обновить overlay_image.",
    )

    def run(self, image: torch.Tensor, overlay_enabled: bool = True,
            overlay_color: str = OVERLAY_COLOR, overlay_opacity: float = OVERLAY_ALPHA,
            mask: Optional[torch.Tensor] = None, unique_id: Any = None) -> Dict[str, Any]:
        uid = str(unique_id) if unique_id is not None else ""
        ui, out_img, out_mask, overlay_out = _combo_run(
            image, mask, uid, overlay_enabled, overlay_color, overlay_opacity)
        return {"ui": ui, "result": (out_img, out_mask, overlay_out)}


NODE_CLASS_MAPPINGS = {
    "AGSoftMaskPreview": AGSoftMaskPreview,
    "AGSoftMaskPreviewPlus": AGSoftMaskPreviewPlus,
    "AGSoftImageMaskPreview": AGSoftImageMaskPreview,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoftMaskPreview": "🎭AGSoft Mask Preview",
    "AGSoftMaskPreviewPlus": "🎭AGSoft Mask Preview Plus",
    "AGSoftImageMaskPreview": "🖼️🎭AGSoft Image / Mask Overlay",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
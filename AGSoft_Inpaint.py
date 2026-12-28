"""
AGSoft_Inpaint.py
Ноды / Nodes:
🖼️✂️AGSoft Inpaint Crop   — подготовка области к inpaint / outpaint.
🖼️↔️AGSoft Outpaint      — расширение холста вокруг изображения.
🖼️🧵AGSoft Inpaint Stitch — склейка результата с оригиналом без потери пикселей.
Версия / Version: v12.25r3
Автор / Author: AGSoft
Дата / Date: 25.12.2026
Описание / Description:
EN:
    Crop takes an optional IMAGE plus an optional MASK and context MASK. The
    picture can also come from the node itself: image_name picks a file from the
    input folder and carries its own upload row, custom_path takes an absolute
    path. Priority is connected tensor > custom_path > image_name, so a dropped
    or uploaded file feeds the node directly and no upstream Load Image is
    required.
    The source is oriented before any geometry: rotate (angle_degrees or a
    rotation_preset) then flip (horizontal / vertical). The input mask and the
    context mask follow the same transform, so the box, the canvas and the
    stitcher all live in one oriented space.
    The panel preview is published UNORIENTED together with the angle and flip
    that the run used: the client owns the orientation and applies it exactly
    once, so a reset to 0 immediately shows the straight picture instead of a
    stale rotated frame. The paint mask is published in the oriented space and
    is labelled with its own orientation.
    The mask can be painted inside the node; the strokes live on the server per
    node id and replace the connected mask until cleared. That painted mask is
    not a graph input, so IS_CHANGED folds its fingerprint into the cache key,
    together with the file stamp.
    Outpaint is a dedicated canvas node: it expands the picture into a larger
    canvas by margins, by a typed canvas size with an anchor, or by an aspect
    preset, and the on-canvas frame is dragged with the mouse on the multiple_of
    grid. It emits the canvas image, the matching mask and a stitcher: wiring
    that stitcher into Inpaint Stitch with output_size = extended puts the
    ORIGINAL pixels back pixel for pixel.
    The server also lists input and output images for the thumbnail picker,
    generates small cached WebP thumbnails in temp, imports a picture from
    output/temp into input, and makes an external custom_path viewable.
RU:
    Crop принимает опциональный IMAGE и опциональные MASK и context MASK.
    Картинку можно взять и в самой ноде: image_name выбирает файл из папки input
    и имеет собственный ряд загрузки, custom_path принимает абсолютный путь.
    Приоритет: подключённый тензор > custom_path > image_name, поэтому
    перетащенный или загруженный файл кормит ноду напрямую и вышестоящий
    Load Image не нужен.
    Источник ориентируется до всякой геометрии: поворот (angle_degrees или
    rotation_preset), затем отражение (horizontal / vertical). Входная маска и
    context mask идут тем же преобразованием, поэтому кадр, холст и stitcher
    живут в одном ориентированном пространстве.
    Превью панели публикуется НЕориентированным вместе с углом и отражением,
    которые использовал прогон: ориентацией владеет клиент и применяет её ровно
    один раз, поэтому сброс в 0 сразу показывает ровную картинку, а не залипший
    повёрнутый кадр. Маска покраски публикуется в ориентированном пространстве
    и помечена своей ориентацией.
    Маску можно рисовать прямо в ноде; штрихи хранятся на сервере по id ноды и
    заменяют подключённую маску, пока их не очистят. Нарисованная маска не
    является входом графа, поэтому IS_CHANGED подмешивает её отпечаток в ключ
    кэша вместе с меткой файла.
    Outpaint — отдельная нода холста: расширяет изображение в больший холст
    отступами, заданным размером холста с якорем или готовым соотношением сторон,
    а рамка на холсте перетаскивается мышью по сетке multiple_of. На выходе —
    изображение холста, маска того же размера и stitcher: если подать его в
    Inpaint Stitch с output_size = extended, исходные пиксели вернутся пиксель в
    пиксель.
    Сервер также отдаёт списки изображений input и output для окна эскизов,
    генерирует уменьшенные WebP-эскизы с кэшем в temp, импортирует картинку из
    output/temp в input и делает внешний custom_path доступным для просмотра.
Возможности / Features:
⚡ Unoriented preview + angle/flip in the state: the client rotates exactly once.
   Неориентированное превью + угол/отражение в состоянии: клиент крутит один раз.
⚡ Rotate + flip before geometry: image, mask and context stay in sync.
   Поворот + отражение до геометрии: картинка, маска и контекст не расходятся.
⚡ Upload row on image_name: pick a file from disk without leaving the node.
   Ряд загрузки у image_name: выбрать файл с диска, не выходя из ноды.
⚡ Thumbnail picker backend: input/output listing, cached WebP, import to input.
   Бэкенд эскизов: списки input/output, кэш WebP, импорт в input.
⚡ Own image source: connected tensor > custom_path > image_name combo.
   Свой источник картинки: подключённый тензор > custom_path > комбо image_name.
⚡ One grid multiple_of 1..256 (default 8) for parameter arrows and frame handles.
   Единая сетка multiple_of 1..256 (по умолчанию 8) для стрелок параметров и ручек рамки.
⚡ Every IMAGE output is a real tensor: a cached graph cannot crash Save Image.
   Каждый IMAGE-выход — настоящий тензор: кэш графа не роняет Save Image.
"""

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import shutil
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

import folder_paths
import node_helpers

try:
    import cv2
except Exception:
    cv2 = None

try:
    from scipy import ndimage as _ndi
except Exception:
    _ndi = None

try:
    from comfy import model_management
except Exception:
    model_management = None

try:
    from aiohttp import web
    from server import PromptServer
except Exception:
    web = None
    PromptServer = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# print("[AGSoft Inpaint] v12.25r4 loaded (recursive input list + permissive source validation)")

NAMESPACE = "agsoft_inpaint"
ALGO_SALT = "ags-inpaint-9"
PAUSE_TIMEOUT = 300
PAUSE_SLEEP = 0.1
PREVIEW_MAX_SIDE = 1400
STITCH_PREVIEW_SIDE = 768
PAINT_MAX_B64 = 12 * 1024 * 1024
PAINT_MAX_PIXELS = 40 * 1024 * 1024
MAX_MODEL_SIDE = 8192
MAX_CANVAS_SIDE = 16384
MAX_MORPH = 512
MAX_MARGIN = 4096
FILE_CHUNK = 1024 * 1024
LOOPBACK = ("127.0.0.1", "::1", "localhost")

PREVIEW_PREFIX = "agsoft_inpaint_preview_"
THUMB_DIR = "agsoft_inpaint_thumbs"
THUMB_SIZES = (128, 256, 384)
THUMB_TTL = 7 * 24 * 3600
THUMB_CLEAN_EVERY = 600.0
THUMBS_LIMIT = 6000
THUMBS_SCAN_LIMIT = 20000
THUMBS_DEPTH = 4
THUMBS_TTL = 5.0
INPUT_LIST_TTL = 5.0

IMAGE_EXTS = (
    ".png", ".jpg", ".jpeg", ".jfif", ".webp", ".gif",
    ".bmp", ".tif", ".tiff", ".ico", ".avif",
)
PIL_EXT_MAP = {
    "png": ".png", "jpeg": ".jpg", "jpg": ".jpg", "gif": ".gif",
    "webp": ".webp", "bmp": ".bmp", "tiff": ".tiff", "tif": ".tiff",
    "ico": ".ico", "mpo": ".jpg", "avif": ".avif",
}

RATIOS: Dict[str, Tuple[int, int]] = {
    "1:1": (1, 1), "3:2": (3, 2), "2:3": (2, 3), "4:3": (4, 3), "3:4": (3, 4),
    "16:9": (16, 9), "9:16": (9, 16), "21:9": (21, 9), "9:21": (9, 21),
}
FILL_MODES = ["color", "edge", "reflect", "mirror", "edge_average", "blur"]
METHODS = ["lanczos", "bicubic", "bilinear", "area", "nearest"]
MULTIPLES = ["1", "2", "4", "8", "16", "32", "64", "128", "256"]
REGION_MODES = ["mask", "frame"]
CROP_SCOPES = ["region", "canvas"]
ANCHORS = ["center", "left", "right", "top", "bottom",
           "top-left", "top-right", "bottom-left", "bottom-right"]
UPSCALE_MODES = ["disabled", "to_size", "scale_by", "fit_to_width", "fit_to_height", "megapixels"]
FLIP_MODES = ["none", "horizontal", "vertical"]
ROTATION_PRESETS = ["none", "90", "180", "270", "360"]

HELP: Dict[str, Any] = {
    "crop": {
        "title": "AGSoft Inpaint Crop",
        "sections": [
            {
                "h": "What it does / Что делает",
                "en": "Cuts out the area the model has to repaint, adds context around it, can expand "
                      "the canvas beyond the picture, aligns the size to the model grid and rescales "
                      "it. Outputs the cut-out image, a mask of the same size and a stitcher that "
                      "remembers how to put the result back.",
                "ru": "Вырезает область, которую модель должна перерисовать, добавляет вокруг неё "
                      "контекст, умеет расширять холст за пределы изображения, выравнивает размер под "
                      "сетку модели и масштабирует. На выходе — вырезанное изображение, маска того же "
                      "размера и stitcher, который помнит, как вернуть результат обратно.",
            },
            {
                "h": "Image source / Источник изображения",
                "en": "The image input is optional. Priority: connected tensor > custom_path > "
                      "image_name. Use the upload row under image_name to take a file from disk, drop "
                      "a file onto the node, or click the middle of the combo to open the thumbnail "
                      "picker. Clicking the left or right edge of the combo steps through files. "
                      "custom_path takes an absolute path and wins over the combo; its preview is "
                      "prepared right away. Picking or uploading a file clears custom_path.",
                "ru": "Вход image опционален. Приоритет: подключённый тензор > custom_path > "
                      "image_name. Ряд загрузки под image_name берёт файл с диска, файл можно "
                      "перетащить на ноду, а клик по середине комбо открывает окно эскизов. Клик по "
                      "левому или правому краю комбо листает файлы. custom_path принимает абсолютный "
                      "путь и важнее комбо; превью для него готовится сразу. Выбор или загрузка файла "
                      "очищает custom_path.",
            },
            {
                "h": "Upload and thumbnails / Загрузка и эскизы",
                "en": "The upload row sends the file into the ComfyUI input folder and selects it "
                      "immediately, so the preview and the next Queue use it. The picker lists input "
                      "and output with subfolders and search: arrows move the cursor, Enter picks, "
                      "Escape closes. A file chosen from output is copied into input first. "
                      "Thumbnails are small cached WebP files in the temp folder.",
                "ru": "Ряд загрузки отправляет файл в папку input ComfyUI и сразу выбирает его, "
                      "поэтому превью и следующий Queue работают с ним. Окно эскизов показывает "
                      "input и output с подпапками и поиском: стрелки двигают курсор, Enter выбирает, "
                      "Escape закрывает. Файл из output сначала копируется в input. Эскизы — "
                      "маленькие WebP с кэшем во временной папке.",
            },
            {
                "h": "Rotate and flip / Поворот и отражение",
                "en": "Drag the round handle above the picture to straighten it: 1 degree steps, "
                      "Shift snaps to 15, right angles are magnetic within 2 degrees (Alt disables "
                      "the magnet). angle_degrees rotates counter-clockwise, rotation_preset "
                      "overrides it with a quick 90 / 180 / 270 / 360, flip_mode mirrors. The order "
                      "is rotate then flip, applied before any geometry, so the frame, the canvas "
                      "and the stitcher all match. Q rotates by 90, H cycles the flip.",
                "ru": "Тяните круглую ручку над картинкой, чтобы выровнять её: шаг 1 градус, Shift "
                      "привязывает к 15, прямые углы намагничены в пределах 2 градусов (Alt "
                      "отключает магнит). angle_degrees крутит против часовой, rotation_preset "
                      "перебивает его быстрыми 90 / 180 / 270 / 360, flip_mode отражает. Порядок: "
                      "поворот, затем отражение, до всякой геометрии, поэтому рамка, холст и "
                      "stitcher совпадают. Q поворачивает на 90, H переключает отражение.",
            },
            {
                "h": "Preview and reset / Превью и сброс",
                "en": "The server sends the UNROTATED frame plus the angle and flip of the run, and "
                      "the node applies them once. Setting the angle back to 0 straightens the "
                      "preview immediately - no stale rotated picture and no need to re-upload the "
                      "file. The mask preview is re-projected to the current orientation, so it "
                      "never lags behind the picture.",
                "ru": "Сервер отдаёт НЕповёрнутый кадр плюс угол и отражение прогона, а нода "
                      "применяет их один раз. Возврат угла в 0 сразу выпрямляет превью — без "
                      "залипшей повёрнутой картинки и без повторной загрузки файла. Превью маски "
                      "перепроецируется в текущую ориентацию и не отстаёт от картинки.",
            },
            {
                "h": "Canvas mode / Режим холста",
                "en": "Turn on outpaint and set crop_scope = canvas. The blue frame on the preview IS "
                      "the output canvas: drag a corner or an edge to resize it, drag the middle to "
                      "move the picture inside. The badges show the growth per side and the final "
                      "size; extend_left/right/top/bottom update live. Grabbing a handle first "
                      "freezes the current geometry into the margins, so the frame no longer jumps "
                      "when a ratio preset or a typed size was active.",
                "ru": "Включите outpaint и выберите crop_scope = canvas. Синяя рамка на превью — это и "
                      "есть выходной холст: тяните угол или грань, чтобы изменить размер, тяните "
                      "середину, чтобы переместить картинку внутри. Бейджи показывают прирост по "
                      "сторонам и итоговый размер; параметры extend_left/right/top/bottom обновляются "
                      "на лету. Захват ручки сначала фиксирует текущую геометрию в отступах, поэтому "
                      "рамка больше не прыгает после пресета пропорций или заданного размера.",
            },
            {
                "h": "One grid: multiple_of / Единая сетка: multiple_of",
                "en": "multiple_of offers 1, 2, 4, 8, 16, 32, 64, 128, 256 (default 8). Every margin is "
                      "rounded to it: the parameter arrows step by the multiplier, the frame handles "
                      "snap to the same grid, and the arrow keys over the preview move by one step "
                      "(Shift = ten steps).",
                "ru": "multiple_of предлагает значения 1, 2, 4, 8, 16, 32, 64, 128, 256 (по умолчанию "
                      "8). Все отступы округляются по этой сетке: стрелки параметров шагают на "
                      "множитель, ручки рамки привязываются к ней же, а клавиши-стрелки над превью "
                      "сдвигают на один шаг (Shift — десять шагов).",
            },
            {
                "h": "Ratios and snap / Пропорции и привязка",
                "en": "The button rows under the panel: ratios pad the canvas to a preset aspect, snap "
                      "aligns the picture to an edge (center / top / bottom / left / right) or "
                      "collapses an excess margin (fit W / fit H). Dragging the frame turns the chosen "
                      "ratio off without changing the size you already see.",
                "ru": "Ряды кнопок под панелью: пропорции подгоняют холст под выбранное соотношение "
                      "сторон, привязка выравнивает картинку по краю (по центру / сверху / снизу / "
                      "слева / справа) или убирает лишнее поле (fit W / fit H). Перетаскивание рамки "
                      "отключает выбранное соотношение, не меняя уже видимый размер.",
            },
            {
                "h": "Fill and palette / Заливка и палитра",
                "en": "fill_mode defaults to color: the new margins get a flat colour, which most "
                      "outpaint LoRAs expect (black by default). Pick a swatch in the panel or type a "
                      "hex into fill_color. Other modes: edge stretches the border pixels, reflect "
                      "and mirror continue the structure, edge_average uses the mean colour of each "
                      "side, blur stretches and blurs the border.",
                "ru": "fill_mode по умолчанию color: новые поля заливаются ровным цветом — этого ждёт "
                      "большинство outpaint-LoRA (по умолчанию чёрный). Выберите образец в панели "
                      "или впишите hex в fill_color. Другие режимы: edge растягивает крайние "
                      "пиксели, reflect и mirror продолжают структуру, edge_average берёт средний цвет "
                      "каждой стороны, blur растягивает и размывает край.",
            },
            {
                "h": "Two region modes / Два режима области",
                "en": "mask - the mask defines what is repainted and the cut-out is built around it "
                      "with padding. frame - the drawn frame is the cut-out window; the whole frame is "
                      "repainted, or only the mask inside it when a mask exists. In region scope the "
                      "cyan frame is edited, in canvas scope the blue canvas frame is edited. The "
                      "green badge always shows the ALIGNED cut-out size, the same number as the "
                      "status line.",
                "ru": "mask — маска задаёт, что перерисовывать, а кадр обрезки строится вокруг неё с "
                      "отступом. frame — нарисованная рамка служит окном обрезки; перерисовывается вся "
                      "рамка, а при наличии маски — только маска внутри неё. В режиме region правится "
                      "голубая рамка, в режиме canvas — синяя рамка холста. Зелёный бейдж всегда "
                      "показывает ВЫРОВНЕННЫЙ размер кадра — то же число, что в строке статуса.",
            },
            {
                "h": "Mask highlight / Подсветка маски",
                "en": "The round button toggles a red highlight of the mask INSIDE the picture. It is "
                      "on by default here, because the mask defines the cut-out. The new canvas "
                      "margins are never covered by the highlight - they are already visible as the "
                      "fill colour. While the brush is active the highlight turns on by itself so the "
                      "stroke is visible.",
                "ru": "Круглая кнопка включает красную подсветку маски ВНУТРИ изображения. Здесь она "
                      "включена по умолчанию, потому что по маске строится кадр обрезки. Новые поля "
                      "холста подсветкой не закрываются — они и так видны цветом заливки. Пока "
                      "работает кисть, подсветка включается сама, чтобы штрих был виден.",
            },
            {
                "h": "Painting and rotation / Рисование и поворот",
                "en": "Brush button: left drag paints, right drag or Alt erases, SIZE and SOFT are the "
                      "sliders, wheel with Alt changes size, [ and ] size, - and = softness, Ctrl+Z "
                      "undo, the bin clears. Strokes remember the orientation they were painted in "
                      "and are re-projected when you rotate or flip, so the mask turns WITH the "
                      "picture instead of stretching. Press Queue after painting: the mask is part "
                      "of the cache key.",
                "ru": "Кнопка кисти: левая кнопка рисует, правая или Alt стирает, SIZE и SOFT — "
                      "ползунки размера и мягкости, колесо с Alt меняет размер, [ и ] — размер, - и = "
                      "— мягкость, Ctrl+Z — отмена, корзина очищает. Штрихи помнят ориентацию, в "
                      "которой нарисованы, и перепроецируются при повороте или отражении, поэтому "
                      "маска поворачивается ВМЕСТЕ с картинкой, а не растягивается. После рисования "
                      "нажмите Queue: маска входит в ключ кэша.",
            },
            {
                "h": "Size / Размер",
                "en": "In region scope the cut-out is rounded UP to multiple_of and centered. In canvas "
                      "scope it is rounded DOWN to fit the canvas. Then upscale_mode sets the model "
                      "resolution (to_size / scale_by / fit_to_width / fit_to_height / megapixels, "
                      "1 MP = 1 000 000 px).",
                "ru": "В режиме region кадр обрезки округляется ВВЕРХ по multiple_of и центрируется. В "
                      "режиме canvas он округляется ВНИЗ, чтобы поместиться в холсте. Затем "
                      "upscale_mode задаёт разрешение для модели (to_size / scale_by / fit_to_width / "
                      "fit_to_height / megapixels, 1 Мп = 1 000 000 px).",
            },
            {
                "h": "Outputs / Выходы",
                "en": "stitcher - data for the stitch node; cropped_image and cropped_mask always share "
                      "one size; width and height - model resolution; original - the untouched oriented "
                      "source frames; crop_box - cut-out geometry in JSON; preview_image - the model "
                      "input with the mask highlighted, a visual check; report - a text summary.",
                "ru": "stitcher — данные для склейки; cropped_image и cropped_mask всегда одного "
                      "размера; width и height — разрешение для модели; original — ориентированные "
                      "исходные кадры без прочих изменений; crop_box — геометрия обрезки в JSON; "
                      "preview_image — вход модели с подсвеченной маской для визуальной проверки; "
                      "report — текстовая сводка.",
            },
        ],
    },
    "outpaint": {
        "title": "AGSoft Outpaint",
        "sections": [
            {
                "h": "What it does / Что делает",
                "en": "Expands the canvas around the image and prepares it for a sampler: the new "
                      "margins are filled using fill_mode and masked for inpainting, while the original "
                      "image remains untouched. Outputs the canvas image, a matching-size mask, and a "
                      "stitcher. This node only extends the canvas - use Inpaint Crop to crop.",
                "ru": "Расширяет холст вокруг изображения и готовит его для сэмплера: новые поля "
                      "заполняются через fill_mode и помечаются маской для дорисовки, а исходная "
                      "картинка остаётся нетронутой. На выходе отдаёт готовый холст, маску того же "
                      "размера и данные stitcher. Нода предназначена только для расширения — для "
                      "обрезки используйте Inpaint Crop.",
            },
            {
                "h": "Image source / Источник изображения",
                "en": "The image input is optional. Priority: connected tensor > custom_path > "
                      "image_name. The upload row under image_name takes a file from disk and selects "
                      "it at once. Click the middle of the combo for the thumbnail picker, its edges "
                      "to step through files, or drop a file onto the node. The node works standalone, "
                      "without Load Image. Picking or uploading a file clears custom_path.",
                "ru": "Вход image опционален. Приоритет: подключённый тензор > custom_path > "
                      "image_name. Ряд загрузки под image_name берёт файл с диска и сразу выбирает "
                      "его. Нажмите середину комбо для окна эскизов, края — для листания файлов, "
                      "либо перетащите файл на ноду. Нода работает самостоятельно, без Load Image. "
                      "Выбор или загрузка файла очищает custom_path.",
            },
            {
                "h": "Rotate and flip / Поворот и отражение",
                "en": "Drag the round handle above the picture to straighten a scan: 1 degree steps, "
                      "Shift snaps to 15, right angles are magnetic (Alt disables the magnet). "
                      "angle_degrees rotates counter-clockwise, rotation_preset overrides it, flip_mode "
                      "mirrors. Rotate happens before flip and before the canvas is built, so the "
                      "margins and the badges describe the oriented picture. Resetting the angle to 0 "
                      "straightens the preview at once.",
                "ru": "Тяните круглую ручку над картинкой, чтобы выровнять скан: шаг 1 градус, Shift "
                      "привязывает к 15, прямые углы намагничены (Alt отключает магнит). "
                      "angle_degrees крутит против часовой, rotation_preset перебивает его, flip_mode "
                      "отражает. Поворот идёт до отражения и до построения холста, поэтому поля и "
                      "бейджи описывают ориентированную картинку. Сброс угла в 0 сразу выпрямляет превью.",
            },
            {
                "h": "Two ways to size the canvas / Два способа задать размер холста",
                "en": "1) Enter canvas_width / canvas_height and pick an anchor: margins are calculated "
                      "automatically from the anchor (center splits padding evenly, left aligns the "
                      "image to the left edge, etc.). 2) Leave the sizes at 0 and drag the blue frame "
                      "on the preview, or set margins manually via extend_left/right/top/bottom. "
                      "Grabbing a handle freezes the geometry you already see into the margins and "
                      "only then releases the typed size and the ratio, so the frame does not jump.",
                "ru": "1) Укажите canvas_width / canvas_height и выберите якорь (anchor): поля "
                      "рассчитаются автоматически (center делит отступы пополам, left прижимает "
                      "картинку к левому краю и т.д.). 2) Оставьте размеры равными 0 и тяните синюю "
                      "рамку на превью либо задайте отступы вручную через extend_left/right/top/bottom. "
                      "Захват ручки фиксирует уже видимую геометрию в отступах и только потом снимает "
                      "заданный размер и пропорцию, поэтому рамка не прыгает.",
            },
            {
                "h": "Recipe 1024 -> 1536 / Рецепт: расширение с 1024 до 1536",
                "en": "Set canvas_width = 1536, canvas_height = 1536, anchor = center, multiple_of = 8, "
                      "fill_mode = color, fill_color = #000000. Connect image and mask to an inpaint "
                      "sampler with denoise = 1.0. Then either use the sampler output directly, or "
                      "connect it along with stitcher to AGSoft Inpaint Stitch (output_size = extended).",
                "ru": "Задайте canvas_width = 1536, canvas_height = 1536, anchor = center, "
                      "multiple_of = 8, fill_mode = color, fill_color = #000000. Передайте image и mask "
                      "в inpaint-сэмплер с denoise = 1.0. Затем либо используйте результат сэмплера "
                      "напрямую, либо подайте его вместе со stitcher в AGSoft Inpaint Stitch "
                      "(output_size = extended).",
            },
            {
                "h": "Why the stitcher / Зачем нужен stitcher",
                "en": "The sampler passes the entire canvas through the VAE, which can slightly soften "
                      "or color-shift even the untouched area. The stitcher stores the original tensor "
                      "and image offset: Inpaint Stitch with output_size = extended restores the "
                      "original pixels losslessly and keeps only the generated margins from the model. "
                      "Using the stitcher is optional - the image output alone is a complete result.",
                "ru": "Сэмплер прогоняет весь холст через VAE, из-за чего даже нетронутая часть "
                      "изображения может слегка потерять резкость и сдвинуться по цвету. stitcher "
                      "запоминает исходный тензор и координаты смещения: Inpaint Stitch "
                      "(output_size = extended) вернёт оригинал пиксель в пиксель и возьмёт от "
                      "нейросети только дорисованные поля. Использовать stitcher не обязательно — "
                      "выход image сам по себе даёт готовый результат.",
            },
            {
                "h": "Inpainting inside the image / Дорисовка внутри исходной картинки",
                "en": "Connect a MASK input or paint with the brush to mark extra areas inside the "
                      "original image (such as a seam or an object near the edge). mask_expand expands "
                      "or shrinks the mask, mask_blur softens edges, mask_invert inverts it, and "
                      "mask_threshold cuts off faint haze. Painted strokes follow the rotation. The "
                      "newly added margins are always marked for inpainting, regardless of the mask.",
                "ru": "Подключите вход MASK или нарисуйте маску кистью, чтобы отметить области внутри "
                      "самого изображения (например, стык или объект у края). mask_expand расширяет "
                      "или сужает маску, mask_blur размывает границы, mask_invert инвертирует, а "
                      "mask_threshold отсекает слабые полутона. Нарисованные штрихи следуют за "
                      "поворотом. Новые поля попадают под перерисовку всегда, независимо от маски.",
            },
            {
                "h": "Mask highlight / Подсветка маски",
                "en": "The round button toggles a red highlight of the mask INSIDE the picture. Here it "
                      "is OFF by default: the area to repaint is already obvious, because the new "
                      "margins are shown in the fill colour. The highlight never covers those margins, "
                      "so it cannot hide the picture. While the brush is active it turns on by itself "
                      "so the stroke stays visible.",
                "ru": "Круглая кнопка включает красную подсветку маски ВНУТРИ изображения. Здесь она "
                      "по умолчанию ВЫКЛЮЧЕНА: область перерисовки и так понятна, потому что новые поля "
                      "показаны цветом заливки. Подсветка никогда не закрывает эти поля, поэтому не "
                      "мешает разглядеть картинку. Пока работает кисть, она включается сама, чтобы "
                      "штрих был виден.",
            },
            {
                "h": "Grid, ratios, snap / Сетка, пропорции и привязка",
                "en": "multiple_of (1..256, default 8) sets the shared grid step for widget arrows and "
                      "canvas handles. Aspect ratio buttons pad the canvas to a preset ratio, while "
                      "snap buttons align the image to an edge or collapse excess margin. The final "
                      "canvas box is rounded DOWN to the grid, so an image with non-multiple "
                      "dimensions and zero margins may lose a few pixels.",
                "ru": "multiple_of (1..256, по умолчанию 8) — шаг сетки для стрелок параметров и ручек "
                      "рамки. Кнопки пропорций подгоняют холст под выбранное соотношение сторон, кнопки "
                      "привязки (snap) выравнивают картинку по краю или убирают лишнее поле. Итоговый "
                      "размер холста округляется ВНИЗ по сетке multiple_of, поэтому изображение с "
                      "некратными размерами при нулевых отступах может потерять несколько пикселей.",
            },
            {
                "h": "Model size / Размер для модели",
                "en": "upscale_mode scales the finished canvas to the target sampler resolution: "
                      "to_size, scale_by, fit_to_width, fit_to_height, or megapixels (1 MP = 1 000 000 "
                      "px). The mask is scaled alongside using NEAREST interpolation so they stay "
                      "aligned. Inpaint Stitch automatically scales the result back to the original "
                      "canvas resolution.",
                "ru": "Параметр upscale_mode масштабирует готовый холст под разрешение модели: to_size, "
                      "scale_by, fit_to_width, fit_to_height или megapixels (1 Мп = 1 000 000 px). "
                      "Маска масштабируется следом методом NEAREST, сохраняя точное совпадение с "
                      "картинкой. При склейке Inpaint Stitch сам вернёт результат к исходному "
                      "разрешению холста.",
            },
            {
                "h": "Outputs / Выходы",
                "en": "image and mask - canvas and mask of identical dimensions; stitcher - data for "
                      "AGSoft Inpaint Stitch; width and height - target model resolution; original - "
                      "the oriented source image; canvas_box - canvas coordinates and geometry in "
                      "JSON; preview_image - model input with the mask highlighted in red, a visual "
                      "check; report - a text summary of parameters.",
                "ru": "image и mask — холст и маска одинакового размера; stitcher — данные для склейки "
                      "в AGSoft Inpaint Stitch; width и height — итоговое разрешение для модели; "
                      "original — ориентированное исходное изображение; canvas_box — координаты и "
                      "геометрия холста в формате JSON; preview_image — превью для модели с наложенной "
                      "красной маской для визуальной проверки; report — текстовая сводка параметров.",
            },
        ],
    },
    "stitch": {
        "title": "AGSoft Inpaint Stitch",
        "sections": [
            {
                "h": "What it does / Что делает",
                "en": "Scales the generated result back to the cut-out resolution and blends it into "
                      "the original. Pixels outside the blend area are copied from the original with "
                      "no VAE round trip. Accepts the stitcher from Inpaint Crop and from Outpaint. "
                      "The panel shows before / after with a draggable divider.",
                "ru": "Возвращает результат к разрешению обрезки и вшивает его в оригинал. Пиксели вне "
                      "области смешивания копируются из оригинала без прогона через VAE. Принимает "
                      "stitcher от Inpaint Crop и от Outpaint. Панель показывает «до / после» с "
                      "перетаскиваемым разделителем.",
            },
            {
                "h": "Orientation / Ориентация",
                "en": "The stitcher remembers the oriented source, so the result comes back in the "
                      "same rotation and flip that the source node used. Nothing has to be rotated "
                      "back by hand.",
                "ru": "Stitcher помнит ориентированный исходник, поэтому результат возвращается в том "
                      "же повороте и отражении, что задала исходная нода. Вручную ничего доворачивать "
                      "не нужно.",
            },
            {
                "h": "Output size / Размер выхода",
                "en": "original keeps the picture size and cuts the generated margins off. extended "
                      "returns the expanded canvas with the original at the recorded offset - this is "
                      "the switch that makes the outpainting visible in the final image.",
                "ru": "original сохраняет размер картинки и срезает дорисованные поля. extended "
                      "отдаёт расширенный холст с оригиналом по записанному смещению — именно этот "
                      "переключатель делает дорисовку видимой в итоговой картинке.",
            },
            {
                "h": "Blend modes / Режимы смешивания",
                "en": "alpha blends by the softened mask. feather_border additionally fades the border "
                      "of the cut-out rectangle. poisson and poisson_mixed keep gradients and "
                      "lighting, need opencv and fall back to alpha with a warning when it is missing.",
                "ru": "alpha смешивает по смягчённой маске. feather_border дополнительно гасит границу "
                      "прямоугольника обрезки. poisson и poisson_mixed сохраняют градиенты и "
                      "освещение, требуют opencv и без него откатываются на alpha с предупреждением.",
            },
            {
                "h": "Color match / Подгонка цвета",
                "en": "The VAE shifts the colors of the whole area. The node measures the untouched "
                      "ring around the mask and transfers its statistics: lab is perceptual and best, "
                      "mean_std is fast RGB, histogram is the strongest.",
                "ru": "VAE сдвигает цвета всей области. Нода измеряет нетронутую область вокруг маски "
                      "и переносит её статистику: lab — наиболее корректный по восприятию, mean_std — "
                      "быстрый RGB, histogram — самый сильный.",
            },
            {
                "h": "Several frames / Несколько кадров",
                "en": "Every original frame is stitched with its own mask. If the model returned a "
                      "single frame for a batch, that frame is used for all of them.",
                "ru": "Каждый исходный кадр склеивается со своей маской. Если модель вернула один кадр "
                      "на весь пакет, он применяется ко всем.",
            },
        ],
    },
}


def _T(en: str, ru: str) -> str:
    """Bilingual block. / Двуязычный блок."""
    return en + "\n---\n" + ru


def _iround(value: float) -> int:
    """Half-up rounding, mirrored 1:1 in the JS status math."""
    return int(math.floor(float(value) + 0.5))


def _snap_grid(value: int, mult: int) -> int:
    """Snap a margin to the shared parameter/frame grid."""
    if mult <= 1:
        return max(0, int(value))
    return max(0, _iround(int(value) / float(mult)) * mult)


def _align_up(value: int, mult: int) -> int:
    """Round up to the grid. / Округление вверх по сетке."""
    if mult <= 1:
        return max(1, int(value))
    return max(mult, ((int(value) + mult - 1) // mult) * mult)


def _align_down(value: int, mult: int) -> int:
    """Round down to the grid, never below one pixel."""
    if mult <= 1:
        return max(1, int(value))
    return max(1, (int(value) // mult) * mult)


def _align_near(value: int, mult: int) -> int:
    """Round to the nearest grid step. / Округление к ближайшей сетке."""
    if mult <= 1:
        return max(1, int(value))
    return max(mult, _iround(value / mult) * mult)


def _device(mode: str) -> torch.device:
    """GPU only where it pays: blur, morphology, interpolate."""
    if mode == "gpu" and model_management is not None:
        try:
            return model_management.get_torch_device()
        except Exception as exc:
            logger.warning("[AGSoft Inpaint] GPU unavailable, CPU fallback: %s", exc)
    return torch.device("cpu")


def _run_dir(run_key: str) -> str:
    """temp/<namespace>/<run_key>, containment checked."""
    base = os.path.realpath(os.path.join(folder_paths.get_temp_directory(), NAMESPACE))
    path = os.path.realpath(os.path.join(base, os.path.basename(str(run_key))))
    try:
        inside = os.path.commonpath([path, base]) == base
    except ValueError:
        inside = False
    if not inside:
        raise ValueError(_T("Run directory escapes temp.", "Каталог запуска вне temp."))
    os.makedirs(path, exist_ok=True)
    return path


def _save_atomic(img: Image.Image, path: str, fmt: str, quality: int = 84) -> None:
    """Atomic write; the format is explicit because .part has no extension."""
    tmp = path + ".part"
    try:
        if fmt == "JPEG":
            img.save(tmp, format=fmt, quality=quality)
        elif fmt == "WEBP":
            img.save(tmp, format=fmt, quality=quality, method=4)
        else:
            img.save(tmp, format=fmt)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError as exc:
                logger.debug("[AGSoft Inpaint] temp part cleanup skipped: %s", exc)


def _norm_image(tensor: torch.Tensor) -> torch.Tensor:
    """Any IMAGE -> float32 [N,H,W,C] 0..1 on CPU."""
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(_T("IMAGE input is not a tensor.", "Вход IMAGE не тензор."))
    t = tensor.detach()
    if t.dim() == 3:
        t = t.unsqueeze(0)
    elif t.dim() == 5:
        b, f, h, w, c = t.shape
        t = t.reshape(b * f, h, w, c)
    elif t.dim() != 4:
        raise ValueError(_T(f"Expected 3D/4D/5D IMAGE, got {t.dim()}D.",
                            f"Ожидался IMAGE 3D/4D/5D, получен {t.dim()}D."))
    t = t.to("cpu")
    if t.dtype != torch.float32:
        t = t.float()
    if float(t.max()) > 1.5:
        t = t / 255.0
    c = int(t.shape[-1])
    if c == 1:
        t = t.repeat(1, 1, 1, 3)
    elif c == 2:
        t = torch.cat([t[..., :1].repeat(1, 1, 1, 3), t[..., 1:2]], dim=-1)
    elif c > 4:
        t = t[..., :3]
    return t.clamp(0.0, 1.0).contiguous()


def _resize_maps(maps: torch.Tensor, width: int, height: int, soft: bool = False) -> torch.Tensor:
    """[N,H,W] masks: NEAREST keeps edges hard, soft is only for weights."""
    if maps.shape[1] == height and maps.shape[2] == width:
        return maps
    x = maps.unsqueeze(1)
    if soft:
        y = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
    else:
        y = F.interpolate(x, size=(height, width), mode="nearest")
    return y[:, 0].clamp(0.0, 1.0)


def _as_mask_batch(mask: torch.Tensor) -> torch.Tensor:
    """Any MASK -> [N,H,W] float32 0..1, before orientation.
    Любая MASK -> [N,H,W] float32 0..1, до ориентации."""
    m = mask.detach().to("cpu")
    if m.dtype != torch.float32:
        m = m.float()
    if m.dim() == 4:
        if m.shape[-1] == 1:
            m = m[..., 0]
        else:
            m = m[..., 0] * 0.299 + m[..., 1] * 0.587 + m[..., 2] * 0.114
    if m.dim() == 2:
        m = m.unsqueeze(0)
    if m.dim() != 3:
        raise ValueError(_T(f"Expected MASK 2D/3D/4D, got {m.dim()}D.",
                            f"Ожидалась MASK 2D/3D/4D, получена {m.dim()}D."))
    if float(m.max()) > 1.5:
        m = m / 255.0
    return m.clamp(0.0, 1.0).contiguous()


def _norm_mask(mask: torch.Tensor, n: int, h: int, w: int) -> torch.Tensor:
    """MASK -> [N,H,W] float32 0..1, geometry synced with NEAREST."""
    m = _as_mask_batch(mask)
    if m.shape[0] == 1 and n > 1:
        m = m.expand(n, -1, -1)
    elif m.shape[0] != n:
        m = m.index_select(0, torch.arange(n) % m.shape[0])
    if m.shape[1] != h or m.shape[2] != w:
        m = _resize_maps(m, w, h)
    return m.contiguous()


def _pil_from_tensor(frame: torch.Tensor) -> Image.Image:
    """[H,W,C] / [H,W] float32 0..1 -> PIL. / Тензор кадра -> PIL."""
    arr = (frame.clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 2:
        return Image.fromarray(arr, "L")
    if arr.shape[-1] == 1:
        return Image.fromarray(arr[..., 0], "L")
    if arr.shape[-1] == 4:
        return Image.fromarray(arr, "RGBA")
    return Image.fromarray(arr[..., :3], "RGB")


def _tensor_from_pil(img: Image.Image) -> torch.Tensor:
    """PIL -> [H,W,C] float32 0..1. / PIL -> тензор кадра."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = arr[..., None]
    return torch.from_numpy(arr.copy())


def _premultiply(frame: torch.Tensor) -> torch.Tensor:
    """RGB *= A so a resampled edge gets no halo. / RGB *= A против ореолов."""
    a = frame[..., 3:4]
    return torch.cat([frame[..., :3] * a, a], dim=-1)


def _unpremultiply(frame: torch.Tensor) -> torch.Tensor:
    """RGB /= A with a guard for A = 0. / RGB /= A с защитой при A = 0."""
    a = frame[..., 3:4]
    safe = a.clamp_min(1e-5)
    rgb = torch.where(a > 1e-5, frame[..., :3] / safe, torch.zeros_like(frame[..., :3]))
    return torch.cat([rgb, a], dim=-1)


def _resolve_angle(angle_degrees: int, rotation_preset: str) -> int:
    """A quick preset overrides the numeric angle. / Пресет перебивает числовой угол."""
    preset = str(rotation_preset or "none")
    if preset != "none":
        try:
            return int(preset)
        except ValueError:
            return 0
    try:
        return int(angle_degrees)
    except (TypeError, ValueError):
        return 0


def _rotate_frames(frames: torch.Tensor, angle: int, mask: bool = False) -> torch.Tensor:
    """Counter-clockwise rotation; right angles stay lossless.
    Поворот против часовой; прямые углы без потерь."""
    a = int(angle) % 360
    if a == 0:
        return frames
    if a in (90, 180, 270):
        k = {90: 1, 180: 2, 270: 3}[a]
        return torch.rot90(frames, k, dims=(1, 2)).contiguous()
    out = []
    for i in range(frames.shape[0]):
        frame = frames[i]
        rgba = (not mask) and frame.ndim == 3 and int(frame.shape[-1]) == 4
        work = _premultiply(frame) if rgba else frame
        pil = _pil_from_tensor(work)
        if mask:
            fill: Any = 0
        elif pil.mode == "RGBA":
            fill = (0, 0, 0, 0)
        else:
            fill = (0, 0, 0)
        pil = pil.rotate(a, resample=Image.NEAREST if mask else Image.BICUBIC,
                         expand=True, fillcolor=fill)
        new = _tensor_from_pil(pil)
        if rgba:
            new = _unpremultiply(new)
        if mask and new.ndim == 3:
            new = new[..., 0]
        out.append(new.clamp(0.0, 1.0))
    return torch.stack(out, dim=0).contiguous()


def _flip_frames(frames: torch.Tensor, mode: str) -> torch.Tensor:
    """Mirror on the picture plane. / Отражение в плоскости кадра."""
    if mode == "horizontal":
        return torch.flip(frames, dims=(2,)).contiguous()
    if mode == "vertical":
        return torch.flip(frames, dims=(1,)).contiguous()
    return frames


def _orient(frames: torch.Tensor, angle: int, flip: str, mask: bool = False) -> torch.Tensor:
    """Rotate then flip, once, before any geometry.
    Поворот, затем отражение — один раз, до геометрии."""
    return _flip_frames(_rotate_frames(frames, angle, mask), flip)


def _pil_resize(tensor: torch.Tensor, width: int, height: int) -> torch.Tensor:
    """Lanczos in float32 (mode F) - no 8 bit quantization of the source."""
    arr = tensor.detach().cpu().numpy().astype(np.float32)
    chans = []
    for i in range(arr.shape[2]):
        plane = Image.fromarray(arr[..., i], mode="F")
        chans.append(np.asarray(plane.resize((width, height), Image.LANCZOS), dtype=np.float32))
    return torch.from_numpy(np.stack(chans, axis=-1))


def _interp(tensor: torch.Tensor, width: int, height: int, mode: str,
            device: Optional[torch.device] = None) -> torch.Tensor:
    """interpolate; align_corners is illegal for nearest and area."""
    x = tensor.permute(2, 0, 1).unsqueeze(0)
    if device is not None and device.type != "cpu":
        x = x.to(device)
    if mode in ("nearest", "area"):
        y = F.interpolate(x, size=(height, width), mode=mode)
    else:
        y = F.interpolate(x, size=(height, width), mode=mode, align_corners=False)
    return y[0].permute(1, 2, 0).to("cpu")


def _resize(tensor: torch.Tensor, width: int, height: int, method: str = "lanczos",
            device: Optional[torch.device] = None) -> torch.Tensor:
    """[H,W,C] resize with RGBA premultiply so soft edges get no halo."""
    squeeze = False
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(-1)
        squeeze = True
    h, w, c = tensor.shape
    if h == height and w == width:
        return tensor[..., 0] if squeeze else tensor
    alpha = None
    work = tensor
    if c == 4 and method != "nearest":
        alpha = tensor[..., 3:4]
        work = torch.cat([tensor[..., :3] * alpha, alpha], dim=-1)
    if method == "lanczos":
        out = _pil_resize(work, width, height)
    else:
        mode = method if method in ("nearest", "bicubic", "bilinear", "area") else "bilinear"
        out = _interp(work, width, height, mode, device)
    if alpha is not None:
        a = out[..., 3:4].clamp(0.0, 1.0)
        rgb = torch.where(a > 1e-6, out[..., :3] / a.clamp_min(1e-6), torch.zeros_like(out[..., :3]))
        out = torch.cat([rgb, a], dim=-1)
    out = out.clamp(0.0, 1.0)
    return out[..., 0] if squeeze else out


def _gauss_blur(mask: torch.Tensor, radius: int,
                device: Optional[torch.device] = None) -> torch.Tensor:
    """Separable gaussian with replicate border: no reflect size limit."""
    if radius <= 0:
        return mask
    r = int(min(radius, MAX_MORPH))
    k = 2 * r + 1
    sigma = max(0.5, r / 3.0)
    coords = torch.arange(k, dtype=torch.float32) - r
    ker = torch.exp(-0.5 * (coords / sigma) ** 2)
    ker = ker / ker.sum()
    dev = device if device is not None else torch.device("cpu")
    x = mask[None, None].to(dev)
    kv = ker.view(1, 1, k, 1).to(dev)
    kh = ker.view(1, 1, 1, k).to(dev)
    x = F.pad(x, (0, 0, r, r), mode="replicate")
    x = F.conv2d(x, kv)
    x = F.pad(x, (r, r, 0, 0), mode="replicate")
    x = F.conv2d(x, kh)
    return x[0, 0].to("cpu").clamp(0.0, 1.0)


def _morph(mask: torch.Tensor, pixels: int,
           device: Optional[torch.device] = None) -> torch.Tensor:
    """Square grow/shrink via two 1D max pools - fast even for big radii."""
    if pixels == 0:
        return mask
    r = int(min(abs(pixels), MAX_MORPH))
    k = 2 * r + 1
    sign = 1.0 if pixels > 0 else -1.0
    dev = device if device is not None else torch.device("cpu")
    x = (mask * sign)[None, None].to(dev)
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.max_pool2d(x, (1, k), stride=1)
    x = F.max_pool2d(x, (k, 1), stride=1)
    return (x * sign)[0, 0].to("cpu").clamp(0.0, 1.0)


def _fill_holes(mask: torch.Tensor) -> torch.Tensor:
    """Enclosed background becomes foreground; needs scipy or opencv."""
    arr = mask.numpy()
    binary = arr > 0.5
    if _ndi is not None:
        filled = _ndi.binary_fill_holes(binary)
        return torch.from_numpy(np.where(filled, 1.0, arr).astype(np.float32))
    if cv2 is not None:
        h, w = binary.shape
        padded = np.zeros((h + 2, w + 2), np.uint8)
        padded[1:-1, 1:-1] = binary.astype(np.uint8)
        ff_mask = np.zeros((h + 4, w + 4), np.uint8)
        cv2.floodFill(padded, ff_mask, (0, 0), 1)
        holes = padded[1:-1, 1:-1] == 0
        out = arr.copy()
        out[holes] = 1.0
        return torch.from_numpy(out.astype(np.float32))
    logger.warning("[AGSoft Inpaint] fill_holes needs scipy or opencv / нужны scipy или opencv")
    return mask


def _largest_component(mask: torch.Tensor) -> torch.Tensor:
    """Keep only the biggest blob. / Оставить только крупнейшее пятно."""
    arr = (mask.numpy() > 0.5).astype(np.uint8)
    if arr.sum() == 0:
        return mask
    if _ndi is not None:
        labels, count = _ndi.label(arr)
        if count <= 1:
            return mask
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = int(sizes.argmax())
        return torch.from_numpy(np.where(labels == keep, mask.numpy(), 0.0).astype(np.float32))
    if cv2 is not None:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(arr, 8)
        if count <= 2:
            return mask
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return torch.from_numpy(np.where(labels == keep, mask.numpy(), 0.0).astype(np.float32))
    logger.warning("[AGSoft Inpaint] largest needs scipy or opencv / нужны scipy или opencv")
    return mask


def _mask_ops(m: torch.Tensor, threshold: float, invert: bool, holes: bool,
              largest: bool, expand: int, dev: torch.device) -> torch.Tensor:
    """Shared per-frame mask ops for Crop and Outpaint."""
    if invert:
        m = 1.0 - m
    m = torch.where(m > threshold, m, torch.zeros_like(m))
    if holes:
        m = _fill_holes(m)
    if largest:
        m = _largest_component(m)
    if expand:
        m = _morph(m, expand, dev)
    return m.clamp(0.0, 1.0)


def _mask_bbox(mask: torch.Tensor) -> Optional[Tuple[int, int, int, int]]:
    """Union bbox over the batch: (y1,x1,y2,x2)."""
    nz = mask > 0.0
    if not bool(nz.any()):
        return None
    rows = nz.any(dim=0).any(dim=1).nonzero().flatten()
    cols = nz.any(dim=0).any(dim=0).nonzero().flatten()
    return (int(rows[0]), int(cols[0]), int(rows[-1]) + 1, int(cols[-1]) + 1)


def _rect_from_json(text: str, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    """UI frame -> clipped (y1,x1,y2,x2). / Рамка интерфейса -> обрезанный кадр."""
    try:
        data = json.loads(str(text or "[]"))
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        x, y = int(data.get("x", 0)), int(data.get("y", 0))
        w, h = int(data.get("w", 0)), int(data.get("h", 0))
    except (ValueError, TypeError):
        return None
    if w <= 0 or h <= 0:
        return None
    x1 = max(0, min(x, width - 1))
    y1 = max(0, min(y, height - 1))
    x2 = max(x1 + 1, min(x + w, width))
    y2 = max(y1 + 1, min(y + h, height))
    return (y1, x1, y2, x2)


def _model_size(aw: int, ah: int, multiple: int, upscale_mode: str, target_width: int,
                target_height: int, scale_factor: float, megapixels: float,
                square: bool) -> Tuple[int, int]:
    """Model resolution from the cut-out box, aligned to the grid."""
    mw, mh = aw, ah
    if upscale_mode == "to_size":
        mw, mh = int(target_width), int(target_height)
    elif upscale_mode == "scale_by":
        mw, mh = _iround(aw * scale_factor), _iround(ah * scale_factor)
    elif upscale_mode == "fit_to_width":
        mw, mh = int(target_width), _iround(ah * int(target_width) / max(1, aw))
    elif upscale_mode == "fit_to_height":
        mw, mh = _iround(aw * int(target_height) / max(1, ah)), int(target_height)
    elif upscale_mode == "megapixels":
        s = math.sqrt(max(0.01, float(megapixels)) * 1e6 / float(max(1, aw * ah)))
        mw, mh = _iround(aw * s), _iround(ah * s)
    mw, mh = _align_near(mw, multiple), _align_near(mh, multiple)
    if square:
        mw = mh = max(mw, mh)
    return max(1, min(mw, MAX_MODEL_SIDE)), max(1, min(mh, MAX_MODEL_SIDE))


def _ratio_pad(cw: int, ch: int, fit_ratio: str) -> Tuple[int, int, int, int]:
    """Pad the canvas to a preset aspect, split evenly. / Добить холст до пропорции."""
    ax = ay = 0
    if fit_ratio in RATIOS:
        rw, rh = RATIOS[fit_ratio]
        target = rw / float(rh)
        current = cw / float(ch)
        if current < target:
            add = max(0, _iround(ch * target) - cw)
            ax = add // 2
            cw += add
        elif current > target:
            add = max(0, _iround(cw / target) - ch)
            ay = add // 2
            ch += add
    return cw, ch, ax, ay


def _notes_text(notes: List[Tuple[str, str]], index: int) -> str:
    """Join the note list in one language. / Собирает примечания на одном языке."""
    return "; ".join(n[index] for n in notes)


def _plan_crop(img_w: int, img_h: int, base: Optional[Tuple[int, int, int, int]],
               padding: int, context_expand: float, multiple: int, force_square: bool,
               stay_in_image: bool, extend: Tuple[int, int, int, int], fit_ratio: str,
               upscale_mode: str, target_width: int, target_height: int,
               scale_factor: float, megapixels: float, scope: str = "region") -> Dict[str, Any]:
    """Single source of geometry truth; the JS status math mirrors it 1:1."""
    notes: List[Tuple[str, str]] = []
    el, er, et, eb = (max(0, int(v)) for v in extend)
    cw, ch = img_w + el + er, img_h + et + eb
    cw, ch, ax, ay = _ratio_pad(cw, ch, fit_ratio)
    off_x, off_y = el + ax, et + ay
    canvas_scope = scope == "canvas"
    if canvas_scope:
        y1, x1, y2, x2 = 0, 0, ch, cw
        notes.append(("canvas scope: whole canvas", "режим canvas: весь холст"))
    elif base is None:
        y1, x1, y2, x2 = off_y, off_x, off_y + img_h, off_x + img_w
        notes.append(("no region: full frame", "нет области: весь кадр"))
    else:
        by1, bx1, by2, bx2 = base
        grow_w = _iround((bx2 - bx1) * (float(context_expand) - 1.0) / 2.0)
        grow_h = _iround((by2 - by1) * (float(context_expand) - 1.0) / 2.0)
        y1 = by1 - padding - grow_h + off_y
        x1 = bx1 - padding - grow_w + off_x
        y2 = by2 + padding + grow_h + off_y
        x2 = bx2 + padding + grow_w + off_x
    extended = bool(el or er or et or eb or ax or ay)
    if not canvas_scope and stay_in_image and not extended:
        y1 = max(off_y, y1)
        x1 = max(off_x, x1)
        y2 = min(off_y + img_h, y2)
        x2 = min(off_x + img_w, x2)
    elif not canvas_scope and stay_in_image and extended:
        notes.append(("stay_in_image off while expanding", "stay_in_image отключён при расширении"))
    y1, x1 = max(0, y1), max(0, x1)
    y2, x2 = min(ch, y2), min(cw, x2)
    if canvas_scope:
        # Down, not up: the box must stay inside the canvas or the margin is lost.
        # Вниз, не вверх: кадр обязан влезть в холст, иначе поля теряются.
        aw, ah = _align_down(cw, multiple), _align_down(ch, multiple)
        aw, ah = min(aw, cw), min(ah, ch)
        nx, ny = (cw - aw) // 2, (ch - ah) // 2
        if aw != cw or ah != ch:
            notes.append(("canvas trimmed to the grid", "холст подрезан по сетке"))
    else:
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        aw, ah = _align_up(w, multiple), _align_up(h, multiple)
        if force_square:
            aw = ah = max(aw, ah)
        lim_w = max(multiple, (cw // multiple) * multiple) if multiple > 1 else cw
        lim_h = max(multiple, (ch // multiple) * multiple) if multiple > 1 else ch
        if aw > lim_w or ah > lim_h:
            notes.append(("box clamped to canvas", "кадр ограничен холстом"))
        aw, ah = min(aw, lim_w), min(ah, lim_h)
        if force_square:
            aw = ah = min(aw, ah)
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        nx = max(0, min(_iround(cx - aw / 2.0), cw - aw))
        ny = max(0, min(_iround(cy - ah / 2.0), ch - ah))
    mw, mh = _model_size(aw, ah, multiple, upscale_mode, target_width, target_height,
                         scale_factor, megapixels, force_square and not canvas_scope)
    return {
        "canvas_w": cw, "canvas_h": ch, "off_x": off_x, "off_y": off_y,
        "box": (ny, nx, ny + ah, nx + aw), "crop_w": aw, "crop_h": ah,
        "model_w": mw, "model_h": mh, "extended": extended, "notes": notes,
        "grow": (off_x, cw - img_w - off_x, off_y, ch - img_h - off_y),
    }


def _split_anchor(total: int, anchor: str, axis: str) -> Tuple[int, int]:
    """Split the growth by the picture anchor. / Делит прирост по якорю картинки."""
    total = max(0, int(total))
    a = str(anchor or "center")
    if axis == "x":
        if "left" in a:
            return 0, total
        if "right" in a:
            return total, 0
    else:
        if "top" in a:
            return 0, total
        if "bottom" in a:
            return total, 0
    half = total // 2
    return half, total - half


def _plan_outpaint(img_w: int, img_h: int, extend: Tuple[int, int, int, int],
                   canvas_w: int, canvas_h: int, anchor: str, multiple: int, fit_ratio: str,
                   upscale_mode: str, target_width: int, target_height: int,
                   scale_factor: float, megapixels: float) -> Dict[str, Any]:
    """Canvas geometry for the Outpaint node; JS mirrors it 1:1."""
    notes: List[Tuple[str, str]] = []
    el, er, et, eb = (max(0, int(v)) for v in extend)
    if int(canvas_w) > 0:
        want = max(img_w, min(int(canvas_w), MAX_CANVAS_SIDE))
        if want < int(canvas_w):
            notes.append(("canvas_width below the picture", "canvas_width меньше ширины картинки"))
        el, er = _split_anchor(want - img_w, anchor, "x")
    if int(canvas_h) > 0:
        want = max(img_h, min(int(canvas_h), MAX_CANVAS_SIDE))
        if want < int(canvas_h):
            notes.append(("canvas_height below the picture", "canvas_height меньше высоты картинки"))
        et, eb = _split_anchor(want - img_h, anchor, "y")
    cw, ch = img_w + el + er, img_h + et + eb
    cw, ch, ax, ay = _ratio_pad(cw, ch, fit_ratio)
    off_x, off_y = el + ax, et + ay
    aw, ah = _align_down(cw, multiple), _align_down(ch, multiple)
    aw, ah = min(aw, cw), min(ah, ch)
    nx, ny = (cw - aw) // 2, (ch - ah) // 2
    if aw != cw or ah != ch:
        notes.append(("canvas trimmed to the grid", "холст подрезан по сетке"))
    mw, mh = _model_size(aw, ah, multiple, upscale_mode, target_width, target_height,
                         scale_factor, megapixels, False)
    return {
        "canvas_w": cw, "canvas_h": ch, "off_x": off_x, "off_y": off_y,
        "box": (ny, nx, ny + ah, nx + aw), "crop_w": aw, "crop_h": ah,
        "model_w": mw, "model_h": mh,
        "extended": bool(el or er or et or eb or ax or ay), "notes": notes,
        "grow": (off_x, cw - img_w - off_x, off_y, ch - img_h - off_y),
    }


def _reflect_idx(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Reflect without repeating the edge pixel. / Отражение без повтора края."""
    if n <= 1:
        return torch.zeros_like(idx)
    period = 2 * n - 2
    t = torch.remainder(idx, period)
    return torch.where(t >= n, period - t, t).clamp(0, n - 1)


def _mirror_idx(idx: torch.Tensor, n: int) -> torch.Tensor:
    """Symmetric mirror, edge pixel repeated. / Симметричное зеркало с повтором края."""
    if n <= 1:
        return torch.zeros_like(idx)
    period = 2 * n
    t = torch.remainder(idx, period)
    return torch.where(t >= n, period - 1 - t, t).clamp(0, n - 1)


def _parse_color(text: str) -> Tuple[float, float, float]:
    """#rgb / #rrggbb -> 0..1 triple. / #rgb / #rrggbb -> тройка 0..1."""
    s = str(text or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return (0.0, 0.0, 0.0)
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError:
        return (0.0, 0.0, 0.0)


def _extract_image(frame: torch.Tensor, box: Tuple[int, int, int, int], off_x: int, off_y: int,
                   fill_mode: str, fill_rgb: Tuple[float, float, float]) -> torch.Tensor:
    """Crop from the virtual canvas; only the box is allocated, never the canvas."""
    y1, x1, y2, x2 = box
    bh, bw = y2 - y1, x2 - x1
    ih, iw, c = frame.shape
    sy1, sx1, sy2, sx2 = y1 - off_y, x1 - off_x, y2 - off_y, x2 - off_x
    if sy1 >= 0 and sx1 >= 0 and sy2 <= ih and sx2 <= iw:
        return frame[sy1:sy2, sx1:sx2, :].clone()
    ys = torch.arange(y1, y2) - off_y
    xs = torch.arange(x1, x2) - off_x
    if fill_mode in ("edge", "blur", "reflect", "mirror"):
        if fill_mode == "reflect":
            yi, xi = _reflect_idx(ys, ih), _reflect_idx(xs, iw)
        elif fill_mode == "mirror":
            yi, xi = _mirror_idx(ys, ih), _mirror_idx(xs, iw)
        else:
            yi, xi = ys.clamp(0, ih - 1), xs.clamp(0, iw - 1)
        out = frame[yi[:, None], xi[None, :], :].clone()
    else:
        out = torch.zeros((bh, bw, c), dtype=torch.float32)
        if fill_mode == "edge_average":
            strip = max(1, min(8, ih, iw))
            sides = torch.stack([
                frame[:strip].mean(dim=(0, 1)), frame[-strip:].mean(dim=(0, 1)),
                frame[:, :strip].mean(dim=(0, 1)), frame[:, -strip:].mean(dim=(0, 1)),
            ])
            yy = (torch.arange(y1, y2)[:, None]).expand(bh, bw)
            xx = (torch.arange(x1, x2)[None, :]).expand(bh, bw)
            dist = torch.stack([
                (yy - off_y).float(), (off_y + ih - 1 - yy).float(),
                (xx - off_x).float(), (off_x + iw - 1 - xx).float(),
            ])
            picked = sides[dist.argmin(dim=0)]
            out = picked if c <= 3 else torch.cat([picked, torch.ones((bh, bw, c - 3))], dim=-1)
        else:
            out[..., :3] = torch.tensor(fill_rgb, dtype=torch.float32)
            if c == 4:
                out[..., 3] = 1.0
    iy = (ys >= 0) & (ys < ih)
    ix = (xs >= 0) & (xs < iw)
    if bool(iy.any()) and bool(ix.any()):
        dy = torch.nonzero(iy).flatten()
        dx = torch.nonzero(ix).flatten()
        out[dy[:, None], dx[None, :], :] = frame[ys[dy][:, None], xs[dx][None, :], :]
    if fill_mode == "blur":
        inside = iy[:, None] & ix[None, :]
        radius = max(4, min(bh, bw) // 12)
        blurred = torch.stack([_gauss_blur(out[..., i], radius) for i in range(c)], dim=-1)
        out = torch.where(inside[..., None], out, blurred)
    return out.clamp(0.0, 1.0)


def _extract_mask(mask: torch.Tensor, box: Tuple[int, int, int, int],
                  off_x: int, off_y: int) -> torch.Tensor:
    """Outside the picture the mask is 1: that area must be painted."""
    y1, x1, y2, x2 = box
    bh, bw = y2 - y1, x2 - x1
    ih, iw = mask.shape
    out = torch.ones((bh, bw), dtype=torch.float32)
    sy1, sx1, sy2, sx2 = y1 - off_y, x1 - off_x, y2 - off_y, x2 - off_x
    cy1, cy2 = max(0, sy1), min(ih, sy2)
    cx1, cx2 = max(0, sx1), min(iw, sx2)
    if cy2 > cy1 and cx2 > cx1:
        out[cy1 - sy1:cy2 - sy1, cx1 - sx1:cx2 - sx1] = mask[cy1:cy2, cx1:cx2]
    return out


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..1 -> CIELAB, no external dependency."""
    x = np.clip(rgb, 0.0, 1.0)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    mat = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722],
                    [0.0193, 0.1192, 0.9505]], dtype=np.float32)
    xyz = (lin @ mat.T) / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIELAB -> sRGB 0..1. / CIELAB -> sRGB 0..1."""
    lum, aa, bb = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (lum + 16.0) / 116.0
    fx, fz = fy + aa / 500.0, fy - bb / 200.0
    eps, kappa = 216.0 / 24389.0, 24389.0 / 27.0
    xr = np.where(fx ** 3 > eps, fx ** 3, (116.0 * fx - 16.0) / kappa)
    yr = np.where(lum > kappa * eps, fy ** 3, lum / kappa)
    zr = np.where(fz ** 3 > eps, fz ** 3, (116.0 * fz - 16.0) / kappa)
    xyz = np.stack([xr * 0.95047, yr, zr * 1.08883], axis=-1)
    mat = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415],
                    [0.0557, -0.2040, 1.0570]], dtype=np.float32)
    lin = np.clip(xyz @ mat.T, 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def _match_color(src: np.ndarray, ref: np.ndarray, ring: np.ndarray,
                 mode: str, strength: float) -> np.ndarray:
    """Transfer the untouched ring statistics onto the generated area."""
    if mode == "off" or strength <= 0.0:
        return src
    sel = ring > 0.5
    if int(sel.sum()) < 32:
        sel = np.ones(ring.shape, dtype=bool)
    a, b = src[..., :3], ref[..., :3]
    sa, sb = a[sel], b[sel]
    if sa.shape[0] > 200000:
        step = sa.shape[0] // 200000 + 1
        sa, sb = sa[::step], sb[::step]
    if mode == "histogram":
        matched = a.copy()
        grid = np.linspace(0.0, 1.0, 256)
        for ch in range(3):
            qs = np.quantile(sa[:, ch], grid)
            qr = np.quantile(sb[:, ch], grid)
            matched[..., ch] = np.interp(a[..., ch], qs, qr)
    else:
        if mode == "lab":
            fa = _rgb_to_lab(a)
            sa_l, sb_l = _rgb_to_lab(sa), _rgb_to_lab(sb)
        else:
            fa, sa_l, sb_l = a, sa, sb
        mean_a, mean_b = sa_l.mean(axis=0), sb_l.mean(axis=0)
        std_a = np.maximum(sa_l.std(axis=0), 1e-4)
        std_b = np.maximum(sb_l.std(axis=0), 1e-4)
        shifted = (fa - mean_a) / std_a * std_b + mean_b
        matched = _lab_to_rgb(shifted) if mode == "lab" else shifted
    matched = np.clip(matched, 0.0, 1.0)
    out = src.copy()
    out[..., :3] = a * (1.0 - strength) + matched * strength
    return out.astype(np.float32)


def _border_weight(h: int, w: int, feather: int) -> np.ndarray:
    """0 at the box border, 1 inside. / 0 у границы кадра, 1 внутри."""
    if feather <= 0:
        return np.ones((h, w), dtype=np.float32)
    yy = np.arange(h)[:, None].astype(np.float32)
    xx = np.arange(w)[None, :].astype(np.float32)
    dist = np.minimum(np.minimum(yy, h - 1 - yy), np.minimum(xx, w - 1 - xx))
    return np.clip(dist / float(feather), 0.0, 1.0)


def _poisson(src: np.ndarray, dst: np.ndarray, weight: np.ndarray,
             mixed: bool) -> Optional[np.ndarray]:
    """Center is relative to the region; the mask must not touch its border."""
    if cv2 is None:
        return None
    h, w = weight.shape
    if h < 8 or w < 8:
        return None
    hard = (weight > 0.5).astype(np.uint8)
    hard[:2, :] = 0
    hard[-2:, :] = 0
    hard[:, :2] = 0
    hard[:, -2:] = 0
    if int(hard.sum()) < 16:
        return None
    src8 = (np.clip(src[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    dst8 = (np.clip(dst[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    if src8.shape[2] == 1:
        src8 = np.repeat(src8, 3, axis=2)
        dst8 = np.repeat(dst8, 3, axis=2)
    flags = cv2.MIXED_CLONE if mixed else cv2.NORMAL_CLONE
    try:
        out = cv2.seamlessClone(src8, dst8, hard * 255, (w // 2, h // 2), flags)
    except Exception as exc:
        logger.warning("[AGSoft Inpaint] poisson failed, alpha fallback: %s", exc)
        return None
    return out.astype(np.float32) / 255.0


def _fast_sig(tensor: torch.Tensor) -> str:
    """Cheap identity (shape + strided sample), not a full content hash."""
    flat = tensor.reshape(-1)
    step = max(1, flat.numel() // 4096)
    digest = hashlib.blake2b(digest_size=12)
    digest.update(f"{tuple(tensor.shape)}|{tensor.dtype}".encode("utf-8"))
    digest.update(flat[::step].contiguous().numpy().tobytes())
    return digest.hexdigest()


def _safe_name(name: str) -> str:
    """File name only; + = # @ stay as they are or the file is not found.
    Только имя файла; + = # @ остаются как есть, иначе файл не находится."""
    base = os.path.basename(str(name).replace("\\", "/"))
    cleaned = "".join(ch for ch in base if ch.isprintable()).strip()
    return cleaned or "image.png"


def _root_for_type(kind: str) -> str:
    """ComfyUI root folder by type. / Корневая папка ComfyUI по типу."""
    if kind == "output":
        return os.path.realpath(folder_paths.get_output_directory())
    if kind == "temp":
        return os.path.realpath(folder_paths.get_temp_directory())
    return os.path.realpath(folder_paths.get_input_directory())


def _within(path: str, root: str) -> bool:
    """Containment check. / Проверка вхождения пути в корень."""
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:
        return False


def _media_path(filename: str, subfolder: str, kind: str) -> Optional[str]:
    """Safe path inside input/output/temp. / Безопасный путь внутри корня."""
    root = _root_for_type(kind)
    safe = _safe_name(filename)
    sub = str(subfolder or "").replace("\\", "/").strip("/")
    parts = [part for part in sub.split("/") if part not in ("", ".", "..")]
    path = os.path.realpath(os.path.join(root, *parts, safe))
    if not _within(path, root) or not os.path.isfile(path):
        return None
    return path


def _probe_image(path: str) -> Tuple[str, int, int]:
    """Real PIL format suffix + size. / Реальное расширение формата PIL + размер."""
    fallback = os.path.splitext(path)[1].lower() or ".png"
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").lower()
            width, height = im.size
        return PIL_EXT_MAP.get(fmt, fallback), int(width), int(height)
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] probe failed for %s: %s", path, exc)
        return fallback, 0, 0


def _cleanup_copies(folder: str, prefix: str, keep: str) -> None:
    """Remove stale preview copies of the same source. / Удаляет устаревшие копии."""
    try:
        for name in os.listdir(folder):
            if name.startswith(prefix) and name != keep:
                try:
                    os.remove(os.path.join(folder, name))
                except OSError as exc:
                    logger.debug("[AGSoft Inpaint] copy cleanup skipped %s: %s", name, exc)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] copy cleanup listing failed: %s", exc)


_input_list_cache: Dict[str, Any] = {"at": 0.0, "files": []}


def _input_images() -> List[str]:
    """Image names from input INCLUDING subfolders, briefly cached.
    Имена картинок из input ВКЛЮЧАЯ подпапки, с коротким кэшем."""
    now = time.time()
    if now - float(_input_list_cache["at"]) < INPUT_LIST_TTL:
        return list(_input_list_cache["files"])
    names: List[str] = []
    try:
        root = os.path.realpath(folder_paths.get_input_directory())
        base_depth = root.rstrip(os.sep).count(os.sep)
        # The picker walks subfolders, so the combo must list them too: a file it
        # offers has to be a legal combo value, or validation rejects the run.
        # Окно эскизов ходит по подпапкам, значит и комбо обязан их перечислять:
        # предложенный файл должен быть допустимым значением комбо.
        for current, dirs, files in os.walk(root):
            dirs.sort()
            if current.rstrip(os.sep).count(os.sep) - base_depth >= THUMBS_DEPTH:
                dirs[:] = []
            rel = os.path.relpath(current, root)
            sub = "" if rel == "." else rel.replace("\\", "/")
            for name in files:
                if name.startswith(PREVIEW_PREFIX):
                    continue
                if os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
                    continue
                names.append(sub + "/" + name if sub else name)
                if len(names) >= THUMBS_SCAN_LIMIT:
                    break
            if len(names) >= THUMBS_SCAN_LIMIT:
                break
        names = sorted(folder_paths.filter_files_content_types(names, ["image"]))[:THUMBS_LIMIT]
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] input listing skipped: %s", exc)
    _input_list_cache["at"] = now
    _input_list_cache["files"] = names
    return list(names)


def _source_path(custom_path: str, image_name: str) -> str:
    """custom_path wins over the combo name. / custom_path важнее имени из комбо."""
    raw = str(custom_path or "").strip()
    if raw:
        return os.path.abspath(raw)
    name = str(image_name or "").strip()
    return folder_paths.get_annotated_filepath(name) if name else ""


def _source_stamp(custom_path: str, image_name: str) -> str:
    """mtime + size for the cache key. / mtime + размер для ключа кэша."""
    path = _source_path(custom_path, image_name)
    if not path or not os.path.isfile(path):
        return "none"
    try:
        info = os.stat(path)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] source stat skipped: %s", exc)
        return "none"
    return f"{int(info.st_mtime)}:{info.st_size}"


def _load_image_file(path: str) -> torch.Tensor:
    """Read a picture as [1,H,W,C] float32 0..1 with EXIF orientation applied.
    Читает картинку в [1,H,W,C] float32 0..1 с учётом EXIF-ориентации."""
    with node_helpers.pillow(Image.open, path) as src:
        img = ImageOps.exif_transpose(src)
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "transparency" in img.info else "RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return torch.from_numpy(arr).unsqueeze(0)


def _resolve_image(image: Optional[torch.Tensor], custom_path: str, image_name: str) -> torch.Tensor:
    """Priority: connected tensor > custom_path > combo name.
    Приоритет: подключённый тензор > custom_path > имя из комбо."""
    if image is not None:
        return _norm_image(image)
    path = _source_path(custom_path, image_name)
    if not path or not os.path.isfile(path):
        raise ValueError(_T(
            "No image: connect the image input, use the upload row, drop a file onto the node, "
            "pick image_name or set custom_path.",
            "Нет изображения: подключите вход image, воспользуйтесь рядом загрузки, "
            "перетащите файл на ноду, выберите image_name или задайте custom_path."))
    return _norm_image(_load_image_file(path))


def _validate_source(kwargs: Dict[str, Any]) -> Any:
    """Permissive validation shared by Crop and Outpaint.
    Разрешающая валидация, общая для Crop и Outpaint."""
    # A linked input arrives as [node_id, slot]; the tensor wins over any file.
    # Подключённый вход приходит как [node_id, slot]; тензор важнее любого файла.
    for key in ("image", "image_name", "custom_path"):
        if isinstance(kwargs.get(key), (list, tuple)):
            return True
    name = str(kwargs.get("image_name", "") or "").strip()
    custom = str(kwargs.get("custom_path", "") or "").strip()
    # Nothing chosen yet: the node itself reports the missing source at run time.
    # Ничего не выбрано: о нехватке источника нода сообщит сама при прогоне.
    if not name and not custom:
        return True
    path = _source_path(custom, name)
    if path and os.path.isfile(path):
        return True
    return _T("Image file not found: " + (custom or name),
              "Файл изображения не найден: " + (custom or name))


def _ensure_preview_sync(custom_path: str) -> Optional[Dict[str, Any]]:
    """Make an external file viewable through input. / Делает внешний файл видимым."""
    path = os.path.realpath(str(custom_path or ""))
    if not path or not os.path.isfile(path):
        return None
    try:
        with Image.open(path) as im:
            im.verify()
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] not an image: %s (%s)", path, exc)
        return None
    ext, width, height = _probe_image(path)
    input_dir = os.path.realpath(folder_paths.get_input_directory())
    try:
        os.makedirs(input_dir, exist_ok=True)
    except OSError as exc:
        logger.warning("[AGSoft Inpaint] input dir failed: %s", exc)
        return None
    base = os.path.basename(path)
    if os.path.dirname(path) == input_dir and not base.startswith(PREVIEW_PREFIX):
        return {"image": base, "width": width, "height": height}
    try:
        info = os.stat(path)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] preview stat failed: %s", exc)
        return None
    tag = hashlib.sha256(path.encode("utf-8", "ignore")).hexdigest()[:16]
    name = f"{PREVIEW_PREFIX}{tag}_{int(info.st_mtime)}_{info.st_size}{ext}"
    dst = os.path.join(input_dir, name)
    if not os.path.exists(dst):
        tmp = dst + ".tmp"
        try:
            shutil.copy2(path, tmp)
            os.replace(tmp, dst)
        except OSError as exc:
            logger.warning("[AGSoft Inpaint] preview copy failed: %s", exc)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError as cleanup:
                    logger.debug("[AGSoft Inpaint] tmp cleanup: %s", cleanup)
            return None
    _cleanup_copies(input_dir, f"{PREVIEW_PREFIX}{tag}_", name)
    return {"image": name, "width": width, "height": height}


def _import_sync(filename: str, subfolder: str, kind: str) -> Optional[Dict[str, Any]]:
    """Copy a picture from input/output/temp into the input root.
    Копирует картинку из input/output/temp в корень input."""
    src = _media_path(filename, subfolder, kind)
    if src is None:
        return None
    try:
        with Image.open(src) as im:
            im.verify()
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] import rejected %s: %s", src, exc)
        return None
    ext, width, height = _probe_image(src)
    input_dir = os.path.realpath(folder_paths.get_input_directory())
    try:
        os.makedirs(input_dir, exist_ok=True)
    except OSError as exc:
        logger.warning("[AGSoft Inpaint] input dir failed: %s", exc)
        return None
    if os.path.dirname(src) == input_dir:
        return {"image": os.path.basename(src), "width": width, "height": height}
    try:
        info = os.stat(src)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] import stat failed: %s", exc)
        return None
    stem, suffix = os.path.splitext(_safe_name(filename))
    tag = hashlib.sha256(f"{src}|{int(info.st_mtime)}|{info.st_size}".encode("utf-8", "ignore"))
    name = f"{stem}_{tag.hexdigest()[:8]}{suffix or ext}"
    dst = os.path.join(input_dir, name)
    if not os.path.exists(dst):
        tmp = dst + ".tmp"
        try:
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        except OSError as exc:
            logger.warning("[AGSoft Inpaint] import copy failed: %s", exc)
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError as cleanup:
                    logger.debug("[AGSoft Inpaint] tmp cleanup: %s", cleanup)
            return None
    _input_list_cache["at"] = 0.0
    return {"image": name, "width": width, "height": height}


def _thumbs_scan(kind: str) -> Dict[str, Any]:
    """Folder images with subfolders for the picker, newest first.
    Картинки папки с подпапками для окна эскизов, свежие сверху."""
    files: List[Dict[str, Any]] = []
    folders: List[str] = []
    root = _root_for_type(kind)
    if not os.path.isdir(root):
        return {"files": files, "folders": folders}
    base_depth = root.rstrip(os.sep).count(os.sep)
    # Output folders are often date-named: a reverse walk keeps the newest files
    # in the list even when the scan limit is reached.
    # Папки output часто названы по дате: обратный обход оставляет свежие файлы
    # в списке даже при достижении лимита сканирования.
    reverse = kind == "output"
    try:
        for current, dirs, names in os.walk(root):
            dirs.sort(reverse=reverse)
            depth = current.rstrip(os.sep).count(os.sep) - base_depth
            if depth >= THUMBS_DEPTH:
                dirs[:] = []
            rel = os.path.relpath(current, root)
            sub = "" if rel == "." else rel.replace("\\", "/")
            if sub:
                folders.append(sub)
            for name in names:
                if kind == "input" and name.startswith(PREVIEW_PREFIX):
                    continue
                if os.path.splitext(name)[1].lower() not in IMAGE_EXTS:
                    continue
                full = os.path.join(current, name)
                try:
                    info = os.stat(full)
                except OSError as exc:
                    logger.debug("[AGSoft Inpaint] thumb stat %s: %s", name, exc)
                    continue
                files.append({
                    "name": name,
                    "subfolder": sub,
                    "mtime": int(info.st_mtime),
                    "size": int(info.st_size),
                })
                if len(files) >= THUMBS_SCAN_LIMIT:
                    break
            if len(files) >= THUMBS_SCAN_LIMIT:
                break
    except OSError as exc:
        logger.warning("[AGSoft Inpaint] thumbnail scan failed: %s", exc)
    files.sort(key=lambda item: item["mtime"], reverse=True)
    folders.sort()
    return {"files": files[:THUMBS_LIMIT], "folders": folders}


_THUMBS_CACHE: Dict[str, Dict[str, Any]] = {
    "input": {"at": 0.0, "data": None},
    "output": {"at": 0.0, "data": None},
}
_THUMB_CLEAN_AT = 0.0


def _thumbs_cached(kind: str, force: bool) -> Dict[str, Any]:
    """Listing with a short TTL. / Список с коротким TTL."""
    bucket = _THUMBS_CACHE["output"] if kind == "output" else _THUMBS_CACHE["input"]
    now = time.time()
    cached = bucket["data"]
    if not force and cached is not None and now - float(bucket["at"]) < THUMBS_TTL:
        return cached
    data = _thumbs_scan(kind)
    bucket["data"] = data
    bucket["at"] = now
    return data


def _cleanup_thumbs(folder: str) -> None:
    """Occasional cleanup of old thumbnails. / Редкая уборка старых эскизов."""
    global _THUMB_CLEAN_AT
    now = time.time()
    if now - _THUMB_CLEAN_AT < THUMB_CLEAN_EVERY:
        return
    _THUMB_CLEAN_AT = now
    try:
        for name in os.listdir(folder):
            path = os.path.join(folder, name)
            try:
                if now - os.path.getmtime(path) > THUMB_TTL:
                    os.remove(path)
            except OSError as exc:
                logger.debug("[AGSoft Inpaint] thumb cleanup %s: %s", name, exc)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] thumb cleanup failed: %s", exc)


def _thumb_sync(filename: str, subfolder: str, size: int, kind: str) -> Optional[str]:
    """Small cached WebP thumbnail in temp. / Уменьшенный WebP-эскиз с кэшем в temp."""
    src = _media_path(filename, subfolder, kind)
    if src is None:
        return None
    try:
        info = os.stat(src)
    except OSError as exc:
        logger.debug("[AGSoft Inpaint] thumb stat failed: %s", exc)
        return None
    cache_dir = os.path.join(os.path.realpath(folder_paths.get_temp_directory()), THUMB_DIR)
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError as exc:
        logger.warning("[AGSoft Inpaint] thumb dir failed: %s", exc)
        return None
    key_src = f"{src}|{int(info.st_mtime)}|{info.st_size}|{size}"
    key = hashlib.sha256(key_src.encode("utf-8", "ignore")).hexdigest()[:24]
    dst = os.path.join(cache_dir, f"{key}.webp")
    if not os.path.exists(dst):
        try:
            with Image.open(src) as source:
                # Fast JPEG decode at a reduced scale.
                # Быстрое декодирование JPEG в уменьшенном масштабе.
                source.draft("RGB", (size * 2, size * 2))
                frame = ImageOps.exif_transpose(source)
                frame.thumbnail((size, size), Image.LANCZOS, reducing_gap=2.0)
                if frame.mode not in ("RGB", "RGBA"):
                    frame = frame.convert("RGBA" if "A" in frame.getbands() else "RGB")
                _save_atomic(frame, dst, "WEBP", quality=82)
        except Exception as exc:
            logger.warning("[AGSoft Inpaint] thumbnail failed for %s: %s", src, exc)
            return None
    _cleanup_thumbs(cache_dir)
    return dst


_STATE: Dict[str, Dict[str, Any]] = {}
_LIVE: Dict[str, str] = {}
_GO: Dict[str, bool] = {}
_SIG: Dict[str, str] = {}
_PAINT: Dict[str, torch.Tensor] = {}
_PAINT_SIG: Dict[str, str] = {}

_server = None
if PromptServer is not None and hasattr(PromptServer, "instance"):
    _server = PromptServer.instance


def _notify(uid: str, event: str) -> None:
    """Push a state hint to the panel; a lost socket is not an error."""
    if _server is None:
        return
    try:
        _server.send_sync(event, {"node_id": uid})
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] notify %s failed: %s", event, exc)


def _paint_source(uid: str, mask: Optional[torch.Tensor], n: int, ih: int, iw: int,
                  angle: int = 0, flip: str = "none") -> Tuple[torch.Tensor, str]:
    """Painted strokes win; the client re-projects them into the current orientation.
    Штрихи важнее; клиент перепроецирует их в текущую ориентацию."""
    painted = _PAINT.get(uid) if uid else None
    if painted is not None:
        m = _resize_maps(painted[None], iw, ih)
        if float(m.max()) > 0.0:
            return m.expand(n, -1, -1).contiguous(), "painted"
    if mask is not None:
        m = _orient(_as_mask_batch(mask), angle, flip, mask=True)
        return _norm_mask(m, n, ih, iw), "input"
    return torch.zeros((n, ih, iw), dtype=torch.float32), "none"


def _cache_key(unique_id: Any, kwargs: Dict[str, Any]) -> str:
    """Cache key: widget values + painted mask + file source stamp."""
    uid = str(unique_id) if unique_id is not None else ""
    parts = [ALGO_SALT, "paint=" + _PAINT_SIG.get(uid, "none")]
    for name in sorted(kwargs):
        value = kwargs[name]
        if isinstance(value, (str, int, float, bool)):
            parts.append(f"{name}={value}")
    parts.append("src=" + _source_stamp(str(kwargs.get("custom_path", "")),
                                        str(kwargs.get("image_name", ""))))
    live = _LIVE.get(uid)
    if live:
        parts.append("live=" + live)
    return hashlib.blake2b("|".join(parts).encode("utf-8"), digest_size=16).hexdigest()


def _write_crop_preview(uid: str, frame: torch.Tensor, mask: torch.Tensor) -> Tuple[int, int]:
    """RAW frame + oriented paint mask into temp, each at its own scale.
    СЫРОЙ кадр + ориентированная маска в temp, каждый в своём масштабе."""
    run = _run_dir("n" + uid)
    h, w = frame.shape[:2]
    scale = min(1.0, PREVIEW_MAX_SIDE / float(max(h, w)))
    pw, ph = max(1, _iround(w * scale)), max(1, _iround(h * scale))
    small = frame if scale >= 1.0 else _resize(frame, pw, ph, "bilinear")
    arr = (small[..., :3].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    _save_atomic(Image.fromarray(arr, "RGB"), os.path.join(run, "frame.png"), "PNG")
    # The mask lives in the oriented space, so its size differs from the raw frame.
    # Маска живёт в ориентированном пространстве, её размер отличается от сырого кадра.
    mh, mw = mask.shape[:2]
    mscale = min(1.0, PREVIEW_MAX_SIDE / float(max(mh, mw)))
    mpw, mph = max(1, _iround(mw * mscale)), max(1, _iround(mh * mscale))
    m = mask if mscale >= 1.0 else _resize_maps(mask[None], mpw, mph)[0]
    marr = (m.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    _save_atomic(Image.fromarray(marr, "L"), os.path.join(run, "mask.png"), "PNG")
    return pw, ph


def _publish_state(uid: str, kind: str, img: torch.Tensor, paint: torch.Tensor,
                   mask_src: str, plan: Optional[Dict[str, Any]] = None,
                   source: str = "", raw: Optional[torch.Tensor] = None,
                   angle: int = 0, flip: str = "none") -> None:
    """Publish the UNORIENTED frame plus the orientation the run used.
    Публикует НЕориентированный кадр плюс ориентацию прогона."""
    if not uid:
        return
    try:
        base = raw if raw is not None else img
        ih, iw = img.shape[1], img.shape[2]
        rh, rw = base.shape[1], base.shape[2]
        pw, ph = _write_crop_preview(uid, base[0], paint[0])
        token = uuid.uuid4().hex[:12]
        mbox = _mask_bbox(paint)
        state = {
            "kind": kind, "waiting": False, "token": token,
            "w": rw, "h": rh, "ow": iw, "oh": ih, "pw": pw, "ph": ph,
            "angle": int(angle) % 360, "flip": str(flip or "none"),
            "box": list(mbox) if mbox else None,
            "mask_src": mask_src, "painted": uid in _PAINT,
            "paint_sig": _PAINT_SIG.get(uid, ""), "source": source,
            "image": f"/agsoft/inpaint/file?node_id={uid}&kind=frame&token={token}",
            "mask": f"/agsoft/inpaint/file?node_id={uid}&kind=mask&token={token}",
            "stamp": int(time.time() * 1000),
        }
        if plan is not None:
            state["plan"] = {
                "box": list(plan["box"]), "crop": [plan["crop_w"], plan["crop_h"]],
                "model": [plan["model_w"], plan["model_h"]],
                "canvas": [plan["canvas_w"], plan["canvas_h"]],
                "off": [plan["off_x"], plan["off_y"]], "grow": list(plan["grow"]),
            }
        _STATE[uid] = state
    except Exception as exc:
        logger.warning("[AGSoft Inpaint] preview write failed: %s", exc)


def _tint_preview(model_imgs: torch.Tensor, model_masks: torch.Tensor) -> torch.Tensor:
    """Model input with the mask highlighted - always a real tensor."""
    tint = model_imgs[0].clone()
    w3 = model_masks[0][..., None]
    red = torch.tensor([1.0, 0.15, 0.15]).view(1, 1, 3)
    tint[..., :3] = tint[..., :3] * (1.0 - 0.45 * w3) + red * (0.45 * w3)
    return tint.clamp(0.0, 1.0).unsqueeze(0)


def _store_paint(uid: str, data_url: str) -> bool:
    """Decode the panel brush PNG into a per-node mask tensor plus its key."""
    if not data_url:
        _PAINT.pop(uid, None)
        _PAINT_SIG.pop(uid, None)
        return True
    if not data_url.startswith("data:image/png;base64,") or len(data_url) > PAINT_MAX_B64:
        return False
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw)) as img:
            # A small PNG can still unfold into a huge raster; cap it before convert.
            # Маленький PNG всё равно может развернуться в огромный растр; лимит до convert.
            if int(img.width) * int(img.height) > PAINT_MAX_PIXELS:
                logger.warning("[AGSoft Inpaint] paint raster too large: %dx%d", img.width, img.height)
                return False
            arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    except Exception as exc:
        logger.warning("[AGSoft Inpaint] paint decode failed: %s", exc)
        return False
    if arr.ndim != 2 or arr.size == 0:
        return False
    _PAINT[uid] = torch.from_numpy(arr)
    digest = hashlib.blake2b(digest_size=12)
    digest.update(f"{arr.shape}".encode("utf-8"))
    digest.update(arr.tobytes())
    _PAINT_SIG[uid] = digest.hexdigest()
    try:
        run = _run_dir("n" + uid)
        _save_atomic(Image.fromarray((arr * 255.0).astype(np.uint8), "L"),
                     os.path.join(run, "paint.png"), "PNG")
    except Exception as exc:
        logger.debug("[AGSoft Inpaint] paint persist skipped: %s", exc)
    return True


def _read_chunk(path: str, offset: int, size: int) -> bytes:
    """Blocking read for to_thread; seek plus read, never sendfile."""
    with open(path, "rb") as handle:
        handle.seek(offset)
        return handle.read(size)


if _server is not None and web is not None and not hasattr(_server, "_agsoft_inpaint_routes"):
    try:
        @_server.routes.get("/agsoft/inpaint/help")
        async def agsoft_inpaint_help(request: web.Request) -> web.Response:
            return web.json_response(HELP, headers={"Cache-Control": "no-store"})

        @_server.routes.get("/agsoft/inpaint/state")
        async def agsoft_inpaint_state(request: web.Request) -> web.Response:
            uid = str(request.query.get("node_id", ""))
            state = dict(_STATE.get(uid, {}))
            state["painted"] = uid in _PAINT
            state["paint_sig"] = _PAINT_SIG.get(uid, "")
            return web.json_response(state, headers={"Cache-Control": "no-store"})

        @_server.routes.get("/agsoft/inpaint/file")
        async def agsoft_inpaint_file(request: web.Request) -> web.Response:
            uid = str(request.query.get("node_id", ""))
            kind = str(request.query.get("kind", "frame"))
            token = str(request.query.get("token", ""))
            state = _STATE.get(uid)
            names = {"frame": "frame.png", "mask": "mask.png", "paint": "paint.png",
                     "before": "before.jpg", "after": "after.jpg"}
            if not state or token != str(state.get("token", "")) or kind not in names:
                return web.json_response({"error": "unknown source"}, status=404)
            base = os.path.realpath(_run_dir("n" + uid))
            real = os.path.realpath(os.path.join(base, names[kind]))
            if not _within(real, base) or not os.path.isfile(real):
                return web.json_response({"error": "no file"}, status=404)
            size = os.path.getsize(real)
            ctype = "image/jpeg" if kind in ("before", "after") else "image/png"
            resp = web.StreamResponse(headers={"Content-Type": ctype, "Content-Length": str(size),
                                               "Cache-Control": "no-store"})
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
                logger.debug("[AGSoft Inpaint] client dropped preview: %s", exc)
            return resp

        @_server.routes.get("/agsoft/inpaint/thumbs")
        async def agsoft_inpaint_thumbs(request: web.Request) -> web.Response:
            force = str(request.query.get("force", "")) == "1"
            kind = str(request.query.get("type", "input")).strip().lower()
            data = await asyncio.to_thread(_thumbs_cached, kind, force)
            return web.json_response(data, headers={"Cache-Control": "no-store"})

        @_server.routes.get("/agsoft/inpaint/thumb")
        async def agsoft_inpaint_thumb(request: web.Request) -> web.Response:
            filename = str(request.query.get("filename", ""))
            subfolder = str(request.query.get("subfolder", ""))
            kind = str(request.query.get("type", "input")).strip().lower()
            try:
                wanted = int(request.query.get("size", "256"))
            except ValueError:
                wanted = 256
            size = min(THUMB_SIZES, key=lambda item: abs(item - wanted))
            path = await asyncio.to_thread(_thumb_sync, filename, subfolder, size, kind)
            if not path:
                return web.Response(status=404)
            try:
                payload = await asyncio.to_thread(_read_chunk, path, 0, os.path.getsize(path))
            except OSError as exc:
                logger.warning("[AGSoft Inpaint] thumb read failed: %s", exc)
                return web.Response(status=500)
            return web.Response(body=payload, content_type="image/webp",
                                headers={"Cache-Control": "public, max-age=86400"})

        @_server.routes.post("/agsoft/inpaint/import")
        async def agsoft_inpaint_import(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            filename = str(data.get("filename", "")).strip()
            if not filename:
                return web.json_response({"error": "empty filename"}, status=400)
            info = await asyncio.to_thread(
                _import_sync, filename,
                str(data.get("subfolder", "")), str(data.get("type", "input")))
            if not info:
                return web.json_response({"error": "not an image or not found"}, status=400)
            return web.json_response(info)

        @_server.routes.post("/agsoft/inpaint/ensure_preview")
        async def agsoft_inpaint_ensure_preview(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            path = str(data.get("custom_path", "")).strip()
            if not path:
                return web.json_response({"error": "empty path"}, status=400)
            info = await asyncio.to_thread(_ensure_preview_sync, path)
            if not info:
                return web.json_response({"error": "not an image or not found"}, status=400)
            return web.json_response(info)

        @_server.routes.post("/agsoft/inpaint/paint")
        async def agsoft_inpaint_paint(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            uid = str(data.get("node_id", ""))
            ok = await asyncio.to_thread(_store_paint, uid, str(data.get("data_url", "")))
            if uid in _STATE:
                _STATE[uid]["painted"] = uid in _PAINT
            _notify(uid, "agsoft_inpaint_state")
            return web.json_response({"ok": ok, "painted": uid in _PAINT,
                                      "paint_sig": _PAINT_SIG.get(uid, "")})

        @_server.routes.post("/agsoft/inpaint/coords")
        async def agsoft_inpaint_coords(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            _LIVE[str(data.get("node_id", ""))] = str(data.get("crop_coords", "[]"))
            return web.json_response({"ok": True})

        @_server.routes.post("/agsoft/inpaint/resume")
        async def agsoft_inpaint_resume(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            _GO[str(data.get("node_id", ""))] = True
            return web.json_response({"ok": True})

        @_server.routes.post("/agsoft/inpaint/rearm")
        async def agsoft_inpaint_rearm(request: web.Request) -> web.Response:
            if str(request.remote) not in LOOPBACK:
                return web.json_response({"error": "loopback only"}, status=403)
            try:
                data = await request.json()
            except Exception:
                data = {}
            _SIG.pop(str(data.get("node_id", "")), None)
            return web.json_response({"ok": True})

        _server._agsoft_inpaint_routes = True
    except Exception as exc:
        logger.error("[AGSoft Inpaint] route registration failed: %s", exc)


def _orientation_inputs() -> Dict[str, Any]:
    """Shared rotate/flip widgets. / Общие виджеты поворота и отражения."""
    return {
        "flip_mode": (FLIP_MODES, {"default": "none", "tooltip": _T(
            "Mirror AFTER rotation and BEFORE the geometry: none / horizontal / vertical. "
            "The mask follows the picture.",
            "Отражение ПОСЛЕ поворота и ДО геометрии: none / horizontal / vertical. "
            "Маска следует за картинкой.")}),
        "angle_degrees": ("INT", {"default": 0, "min": -360, "max": 360, "step": 1, "tooltip": _T(
            "Rotation counter-clockwise, applied before the crop or the canvas. Drag the round "
            "handle above the picture to set it visually (Shift = 15 degrees). Right angles "
            "are lossless, other angles resample and expand the frame.",
            "Поворот против часовой стрелки, до обрезки или холста. Тяните круглую ручку над "
            "картинкой, чтобы задать угол визуально (Shift = 15 градусов). Прямые углы без "
            "потерь, остальные ресемплируют и расширяют кадр.")}),
        "rotation_preset": (ROTATION_PRESETS, {"default": "none", "tooltip": _T(
            "Quick angle; overrides angle_degrees.",
            "Быстрый угол; переопределяет angle_degrees.")}),
    }


def _source_inputs() -> Dict[str, Any]:
    """Shared file-source widgets, with the native upload row on the combo.
    Общие виджеты файлового источника, с нативным рядом загрузки у комбо."""
    return {
        "image_name": ([""] + _input_images(), {
            "default": "", "image_upload": True, "tooltip": _T(
                "Picture from the input folder. The row below uploads a file from disk and "
                "selects it at once. Click the middle of the combo for the thumbnail picker, "
                "the edges to step through files, or drop a file onto the node.",
                "Картинка из папки input. Ряд ниже загружает файл с диска и сразу выбирает его. "
                "Клик по центру комбо открывает окно эскизов, по краям листает файлы; "
                "можно перетащить файл на ноду.")}),
        "custom_path": ("STRING", {"default": "", "tooltip": _T(
            "Absolute path to a picture; wins over image_name. The preview is prepared "
            "right after the path is entered. Picking or uploading a file clears this field.",
            "Абсолютный путь к картинке; важнее image_name. Превью готовится сразу "
            "после ввода пути. Выбор или загрузка файла очищает это поле.")}),
    }


class AGSoft_Inpaint_Crop:
    """Cut-out and canvas preparation. / Подготовка обрезки и холста."""

    DESCRIPTION = (
        "Cuts out the area around a mask or a frame, lets you paint the mask in the node, rotates "
        "and flips the source before the geometry (drag the round handle to straighten a scan), "
        "and in canvas scope the on-canvas frame is dragged on the multiple_of grid. The image "
        "input is optional: the upload row, image_name, the thumbnail picker or custom_path feeds "
        "the node directly. Press ? (top right) for the full guide.\n---\n"
        "Вырезает область по маске или рамке, маску можно рисовать прямо в ноде, источник "
        "поворачивается и отражается до геометрии (тяните круглую ручку, чтобы выровнять скан); "
        "в режиме canvas рамка холста перетаскивается мышью по сетке multiple_of. Вход image "
        "опционален: ряд загрузки, image_name, окно эскизов или custom_path кормит ноду напрямую. "
        "Нажмите ? (справа сверху) — подробное руководство."
    )
    CATEGORY = "AGSoft/Inpainting"
    WEB_DIRECTORY = "./web"
    FUNCTION = "crop"
    RETURN_TYPES = ("STITCHER", "IMAGE", "MASK", "INT", "INT", "IMAGE", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("stitcher", "cropped_image", "cropped_mask", "width", "height",
                    "original", "crop_box", "preview_image", "report")
    OUTPUT_TOOLTIPS = (
        _T("Geometry + original for Inpaint Stitch.", "Геометрия и оригинал для Inpaint Stitch."),
        _T("Cut-out image ready for the sampler.", "Вырезанное изображение для сэмплера."),
        _T("Mask, always the size of cropped_image.", "Маска, всегда размера cropped_image."),
        _T("Model width.", "Ширина для модели."),
        _T("Model height.", "Высота для модели."),
        _T("Oriented source frames, untouched otherwise.",
           "Ориентированные исходные кадры, без прочих изменений."),
        _T("Cut-out geometry in JSON.", "Геометрия обрезки в JSON."),
        _T("Model input with the mask highlighted in red - a visual check, optional.",
           "Вход модели с красной подсветкой маски — визуальная проверка, подключать не обязательно."),
        _T("Text summary of the parameters.", "Текстовая сводка параметров."),
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        required: Dict[str, Any] = {
            "region_mode": (REGION_MODES, {"default": "mask", "tooltip": _T(
                "mask: the mask defines the repaint area and the cut-out. frame: the drawn frame "
                "is the cut-out window, a mask (if any) limits painting inside it.",
                "mask: маска задаёт область перерисовки и кадр обрезки. frame: рамка служит окном "
                "обрезки, маска (если есть) ограничивает перерисовку внутри неё.")}),
            "crop_scope": (CROP_SCOPES, {"default": "region", "tooltip": _T(
                "region: the box comes from the mask or frame plus padding. canvas: the whole "
                "expanded canvas, and its frame is draggable on the preview.",
                "region: кадр строится от маски или рамки с отступом. canvas: весь расширенный "
                "холст, его рамка перетаскивается на превью.")}),
            "crop_coords": ("STRING", {"default": "[]", "tooltip": _T(
                "Filled by the node frame automatically. Do not edit.",
                "Заполняется рамкой ноды автоматически. Не редактировать.")}),
            "padding": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 1, "tooltip": _T(
                "Extra pixels around the area (ignored in canvas scope).",
                "Дополнительные пиксели вокруг области (в режиме canvas не используется).")}),
            "feathering": ("INT", {"default": 16, "min": 0, "max": 256, "step": 1, "tooltip": _T(
                "Seam width used later by Stitch, not the model mask.",
                "Ширина стыка для Inpaint Stitch, а не маска для модели.")}),
            "multiple_of": (MULTIPLES, {"default": "8", "tooltip": _T(
                "Shared grid 1..256: parameter arrows step by it and the frame handles snap to it.",
                "Единая сетка 1..256: стрелки параметров шагают по ней, ручки рамки привязаны к ней.")}),
            "force_square": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Square cut-out and model input (ignored in canvas scope).",
                "Квадратный кадр и вход модели (в режиме canvas не используется).")}),
            "outpaint": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Enable canvas expansion and the draggable canvas frame.",
                "Включить расширение холста и перетаскиваемую рамку холста.")}),
            "extend_left": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                    "tooltip": _T(
                "Left margin, rounded to multiple_of; dragging the frame writes it live.",
                "Левое поле, округляется по multiple_of; перетаскивание рамки меняет его сразу.")}),
            "extend_right": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                     "tooltip": _T(
                "Right margin, rounded to multiple_of; dragging the frame writes it live.",
                "Правое поле, округляется по multiple_of; перетаскивание рамки меняет его сразу.")}),
            "extend_top": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                   "tooltip": _T(
                "Top margin, rounded to multiple_of; dragging the frame writes it live.",
                "Верхнее поле, округляется по multiple_of; перетаскивание рамки меняет его сразу.")}),
            "extend_bottom": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                      "tooltip": _T(
                "Bottom margin, rounded to multiple_of; dragging the frame writes it live.",
                "Нижнее поле, округляется по multiple_of; перетаскивание рамки меняет его сразу.")}),
            "fit_ratio": (["off"] + list(RATIOS.keys()), {"default": "off", "tooltip": _T(
                "Pad the canvas to this aspect; dragging a handle freezes the current size "
                "into the margins and then sets it to off.",
                "Дополнить холст до этого соотношения; перетаскивание ручки фиксирует текущий "
                "размер в отступах и затем ставит off.")}),
            "fill_mode": (FILL_MODES, {"default": "color", "tooltip": _T(
                "How the new canvas area is filled. color is the default: a flat colour, which "
                "outpaint LoRAs usually expect.",
                "Чем заполняется новая область холста. По умолчанию color — ровный цвет, его "
                "обычно ждут outpaint-LoRA.")}),
            "fill_color": ("STRING", {"default": "#000000", "tooltip": _T(
                "Fill colour for fill_mode = color. The panel has a colour palette.",
                "Цвет заливки для fill_mode = color. В панели есть палитра цветов.")}),
            "upscale_mode": (UPSCALE_MODES, {"default": "disabled", "tooltip": _T(
                "How the cut-out is rescaled for the model.",
                "Как кадр масштабируется под разрешение модели.")}),
            "target_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8,
                                     "tooltip": _T("Target width.", "Нужная ширина.")}),
            "target_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8,
                                      "tooltip": _T("Target height.", "Нужная высота.")}),
            "scale_factor": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 8.0, "step": 0.05,
                                       "tooltip": _T("Scale multiplier.", "Множитель масштаба.")}),
            "megapixels": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 16.0, "step": 0.05,
                                     "tooltip": _T("Target megapixels, 1 MP = 1 000 000 px.",
                                                   "Нужные мегапиксели, 1 Мп = 1 000 000 px.")}),
            "upscale_method": (METHODS, {"default": "lanczos", "tooltip": _T(
                "Resampling filter; lanczos is computed in float32.",
                "Фильтр масштабирования; lanczos считается во float32.")}),
            "context_expand": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 4.0, "step": 0.05,
                                         "tooltip": _T(
                "Grow the box by a fraction of its own size (ignored in canvas scope).",
                "Увеличивает кадр на долю его размера (в режиме canvas не используется).")}),
            "stay_in_image": ("BOOLEAN", {"default": True, "tooltip": _T(
                "Keep the box inside the picture (ignored while expanding or in canvas scope).",
                "Держать кадр внутри картинки (не действует при расширении и в режиме canvas).")}),
            "mask_expand": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1, "tooltip": _T(
                "Expand (+) or shrink (-) the repaint mask.",
                "Расширяет (+) или сужает (-) маску перерисовки.")}),
            "mask_blur": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1, "tooltip": _T(
                "Soften the mask the model sees.", "Размывает границы маски для модели.")}),
            "mask_fill_holes": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Fill enclosed holes (needs scipy or opencv).",
                "Заполнить замкнутые пустоты (нужен scipy или opencv).")}),
            "mask_invert": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Invert the mask.", "Инвертировать маску.")}),
            "mask_threshold": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 0.99, "step": 0.01,
                                         "tooltip": _T(
                "Values below this are treated as empty.",
                "Значения ниже этого считаются пустыми.")}),
            "mask_region": (["all", "largest"], {"default": "all", "tooltip": _T(
                "Keep every blob or only the largest one.",
                "Оставить все пятна или только крупнейшее.")}),
            "pause_for_crop": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Pause on a new input image; the mask and frame are re-read on Resume.",
                "Остановиться на новом изображении; маска и рамка перечитываются по Resume.")}),
            "device_mode": (["cpu", "gpu"], {"default": "cpu", "tooltip": _T(
                "gpu speeds up blur, morphology and interpolate.",
                "gpu ускоряет размытие, морфологию и interpolate.")}),
        }
        required.update(_orientation_inputs())
        optional: Dict[str, Any] = {
            "image": ("IMAGE", {"tooltip": _T(
                "Connected frames win over the file source below.",
                "Подключённые кадры важнее файлового источника ниже.")}),
        }
        optional.update(_source_inputs())
        optional["mask"] = ("MASK", {"tooltip": _T(
            "Area to repaint. A mask painted in the node replaces it.",
            "Область перерисовки. Маска, нарисованная в ноде, заменяет её.")})
        optional["context_mask"] = ("MASK", {"tooltip": _T(
            "Extra area to keep in the cut-out, never repainted (mask mode, region scope).",
            "Дополнительная область в кадре, не перерисовывается (режим mask, scope=region).")})
        return {
            "required": required,
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, unique_id: Any = None, **kwargs: Any) -> str:
        """The painted mask is not a graph input, so it must enter the cache key."""
        return _cache_key(unique_id, kwargs)

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs: Any) -> Any:
        """A subfolder pick or a fresh upload must not fail the combo membership test.
        Выбор из подпапки или свежая загрузка не должны падать на членстве в комбо."""
        return _validate_source(kwargs)

    def _build_mask(self, source: torch.Tensor, has_mask: bool,
                    rect: Optional[Tuple[int, int, int, int]], region_mode: str,
                    threshold: float, invert: bool, holes: bool, largest: bool,
                    expand: int, dev: torch.device) -> torch.Tensor:
        """mask mode: ops on the mask. frame mode: the rect, clipped by the mask."""
        out = []
        for i in range(source.shape[0]):
            m = _mask_ops(source[i].clone(), threshold, invert, holes, largest, expand, dev)
            if region_mode == "frame" and rect is not None:
                y1, x1, y2, x2 = rect
                box = torch.zeros_like(m)
                box[y1:y2, x1:x2] = 1.0
                m = m * box if has_mask else box
            out.append(m.clamp(0.0, 1.0))
        return torch.stack(out, dim=0)

    def crop(self, region_mode: str = "mask", crop_scope: str = "region",
             crop_coords: str = "[]", padding: int = 32, feathering: int = 16,
             multiple_of: str = "8", force_square: bool = False, outpaint: bool = False,
             extend_left: int = 0, extend_right: int = 0, extend_top: int = 0, extend_bottom: int = 0,
             fit_ratio: str = "off", fill_mode: str = "color", fill_color: str = "#000000",
             upscale_mode: str = "disabled", target_width: int = 1024, target_height: int = 1024,
             scale_factor: float = 1.5, megapixels: float = 1.0, upscale_method: str = "lanczos",
             context_expand: float = 1.0, stay_in_image: bool = True,
             mask_expand: int = 0, mask_blur: int = 0, mask_fill_holes: bool = False,
             mask_invert: bool = False, mask_threshold: float = 0.01, mask_region: str = "all",
             pause_for_crop: bool = False, device_mode: str = "cpu",
             flip_mode: str = "none", angle_degrees: int = 0, rotation_preset: str = "none",
             image_name: str = "", custom_path: str = "",
             image: Optional[torch.Tensor] = None,
             mask: Optional[torch.Tensor] = None, context_mask: Optional[torch.Tensor] = None,
             unique_id: Any = None) -> Tuple:
        raw = _resolve_image(image, custom_path, image_name)
        angle = _resolve_angle(angle_degrees, rotation_preset)
        img = _orient(raw, angle, flip_mode)
        n, ih, iw, _ = img.shape
        dev = _device(device_mode)
        uid = str(unique_id) if unique_id is not None else ""
        src_key = "tensor" if image is not None else (
            str(custom_path).strip() if str(custom_path).strip() else str(image_name))
        mult = max(1, int(multiple_of))
        if not outpaint:
            extend_left = extend_right = extend_top = extend_bottom = 0
            fit_ratio = "off"
        # One grid for both editors: a stale non-multiple value from an old workflow
        # is rounded here too, so the canvas badge and the box cannot disagree.
        # Одна сетка для обоих редакторов: некратное значение из старого воркфлоу
        # округляется и здесь, поэтому бейдж холста и кадр не расходятся.
        extend_left = min(MAX_MARGIN, _snap_grid(extend_left, mult))
        extend_right = min(MAX_MARGIN, _snap_grid(extend_right, mult))
        extend_top = min(MAX_MARGIN, _snap_grid(extend_top, mult))
        extend_bottom = min(MAX_MARGIN, _snap_grid(extend_bottom, mult))
        source, mask_src = _paint_source(uid, mask, n, ih, iw, angle, flip_mode)
        has_mask = mask_src != "none"
        ctx = None
        if context_mask is not None:
            ctx = _norm_mask(_orient(_as_mask_batch(context_mask), angle, flip_mode, mask=True),
                             n, ih, iw)
        rect = _rect_from_json(crop_coords, iw, ih)
        if region_mode == "frame" and rect is None:
            rect = (0, 0, ih, iw)
        paint = self._build_mask(source, has_mask, rect, region_mode, float(mask_threshold),
                                 bool(mask_invert), bool(mask_fill_holes),
                                 mask_region == "largest", int(mask_expand), dev)
        _publish_state(uid, "crop", img, paint, mask_src, None, src_key, raw, angle, flip_mode)
        sig = _fast_sig(img)
        if uid and pause_for_crop and _server is not None and _SIG.get(uid) != sig:
            crop_coords = self._pause(uid, crop_coords)
            # Re-read after the pause: edits made while waiting must reach the model.
            # Перечитываем после паузы: правки во время ожидания обязаны уйти в модель.
            source, mask_src = _paint_source(uid, mask, n, ih, iw, angle, flip_mode)
            has_mask = mask_src != "none"
            rect = _rect_from_json(crop_coords, iw, ih)
            if region_mode == "frame" and rect is None:
                rect = (0, 0, ih, iw)
            paint = self._build_mask(source, has_mask, rect, region_mode, float(mask_threshold),
                                     bool(mask_invert), bool(mask_fill_holes),
                                     mask_region == "largest", int(mask_expand), dev)
        if uid:
            _SIG[uid] = sig
        if region_mode == "frame":
            base = rect
        else:
            base = _mask_bbox(paint)
            if ctx is not None and crop_scope != "canvas":
                cbox = _mask_bbox(ctx)
                if cbox is not None:
                    base = cbox if base is None else (min(base[0], cbox[0]), min(base[1], cbox[1]),
                                                      max(base[2], cbox[2]), max(base[3], cbox[3]))
        plan = _plan_crop(iw, ih, base, int(padding), float(context_expand), mult,
                          bool(force_square), bool(stay_in_image),
                          (extend_left, extend_right, extend_top, extend_bottom), fit_ratio,
                          upscale_mode, int(target_width), int(target_height),
                          float(scale_factor), float(megapixels), crop_scope)
        y1, x1, y2, x2 = plan["box"]
        cw, ch = plan["crop_w"], plan["crop_h"]
        mw, mh = plan["model_w"], plan["model_h"]
        rgb = _parse_color(fill_color)
        frames, masks = [], []
        for i in range(n):
            frames.append(_extract_image(img[i], plan["box"], plan["off_x"], plan["off_y"],
                                         fill_mode, rgb))
            masks.append(_extract_mask(paint[i], plan["box"], plan["off_x"], plan["off_y"]))
        crop_imgs = torch.stack(frames, dim=0)
        paint_crop = torch.stack(masks, dim=0)
        blend = torch.stack([_gauss_blur(paint_crop[i], int(feathering), dev) for i in range(n)], 0)
        model_imgs, model_masks = crop_imgs, paint_crop
        if (mw, mh) != (cw, ch):
            model_imgs = torch.stack([_resize(crop_imgs[i], mw, mh, upscale_method, dev)
                                      for i in range(n)], dim=0)
            model_masks = _resize_maps(paint_crop, mw, mh)
            if mask_blur > 0:
                scaled = max(1, _iround(mask_blur * mw / float(cw)))
                model_masks = torch.stack([_gauss_blur(model_masks[i], scaled, dev)
                                           for i in range(n)], dim=0)
        elif mask_blur > 0:
            model_masks = torch.stack([_gauss_blur(paint_crop[i], int(mask_blur), dev)
                                       for i in range(n)], dim=0)
        stitcher = {
            "salt": ALGO_SALT, "original_image": img,
            "canvas_w": plan["canvas_w"], "canvas_h": plan["canvas_h"],
            "off_x": plan["off_x"], "off_y": plan["off_y"], "box": plan["box"],
            "crop_w": cw, "crop_h": ch, "model_w": mw, "model_h": mh,
            "blend_mask": blend.to(torch.float16), "paint_mask": paint_crop.to(torch.float16),
            "feathering": int(feathering), "extended": plan["extended"], "batch": n,
        }
        box_json = json.dumps({"x": x1, "y": y1, "w": cw, "h": ch, "canvas_w": plan["canvas_w"],
                               "canvas_h": plan["canvas_h"], "off_x": plan["off_x"],
                               "off_y": plan["off_y"], "model_w": mw, "model_h": mh})
        en = (f"cut-out {cw}x{ch} @ ({x1},{y1}) -> model {mw}x{mh}, frames {n}, "
              f"mode {region_mode}/{crop_scope}, grid {mult}, mask {mask_src}, "
              f"canvas {plan['canvas_w']}x{plan['canvas_h']}, fill {fill_mode}, "
              f"rotate {angle % 360}, flip {flip_mode}")
        ru = (f"обрезка {cw}x{ch} @ ({x1},{y1}) → модель {mw}x{mh}, кадров {n}, "
              f"режим {region_mode}/{crop_scope}, сетка {mult}, маска {mask_src}, "
              f"холст {plan['canvas_w']}x{plan['canvas_h']}, заливка {fill_mode}, "
              f"поворот {angle % 360}, отражение {flip_mode}")
        if plan["notes"]:
            en += " | " + _notes_text(plan["notes"], 0)
            ru += " | " + _notes_text(plan["notes"], 1)
        report = _T(en, ru)
        preview = _tint_preview(model_imgs, model_masks)
        _publish_state(uid, "crop", img, paint, mask_src, plan, src_key, raw, angle, flip_mode)
        if uid and uid in _STATE:
            _STATE[uid]["report"] = en
            _notify(uid, "agsoft_inpaint_state")
        return (stitcher, model_imgs, model_masks, mw, mh, img, box_json, preview, report)

    def _pause(self, uid: str, crop_coords: str) -> str:
        """Wait for Resume; interrupt propagates and cancels the job."""
        if uid in _STATE:
            _STATE[uid]["waiting"] = True
        _notify(uid, "agsoft_inpaint_waiting")
        started = time.time()
        try:
            while not _GO.get(uid) and (time.time() - started) < PAUSE_TIMEOUT:
                time.sleep(PAUSE_SLEEP)
                if model_management is not None:
                    model_management.throw_exception_if_processing_interrupted()
        except Exception:
            _GO.pop(uid, None)
            _LIVE.pop(uid, None)
            if uid in _STATE:
                _STATE[uid]["waiting"] = False
            _notify(uid, "agsoft_inpaint_resumed")
            raise
        _GO.pop(uid, None)
        live = _LIVE.pop(uid, None)
        if uid in _STATE:
            _STATE[uid]["waiting"] = False
        _notify(uid, "agsoft_inpaint_resumed")
        return live if live else crop_coords


class AGSoft_Outpaint:
    """Canvas expansion only. / Только расширение холста."""

    DESCRIPTION = (
        "Expands the canvas around the image: a typed canvas size with an anchor, margins, or a "
        "draggable canvas frame on the multiple_of grid. The source can be rotated and flipped "
        "before the canvas is built - drag the round handle to straighten a scan. The image input "
        "is optional: the upload row, image_name, the thumbnail picker or custom_path feeds the "
        "node directly. Press ? (top right) for the full guide.\n---\n"
        "Расширяет холст вокруг изображения: заданный размер с якорем, отступы либо перетаскиваемая "
        "рамка холста по сетке multiple_of. Источник можно повернуть и отразить до построения "
        "холста — тяните круглую ручку, чтобы выровнять скан. Вход image опционален: ряд загрузки, "
        "image_name, окно эскизов или custom_path кормит ноду напрямую. "
        "Нажмите ? (справа сверху) — подробное руководство."
    )
    CATEGORY = "AGSoft/Inpainting"
    WEB_DIRECTORY = "./web"
    FUNCTION = "outpaint"
    RETURN_TYPES = ("IMAGE", "MASK", "STITCHER", "INT", "INT", "IMAGE", "STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("image", "mask", "stitcher", "width", "height",
                    "original", "canvas_box", "preview_image", "report")
    OUTPUT_TOOLTIPS = (
        _T("Expanded canvas ready for the sampler.", "Расширенный холст для сэмплера."),
        _T("Repaint mask, always the size of image.", "Маска перерисовки, всегда размера image."),
        _T("Original + offset for Inpaint Stitch (output_size = extended).",
           "Оригинал и смещение для Inpaint Stitch (output_size = extended)."),
        _T("Model width.", "Ширина для модели."),
        _T("Model height.", "Высота для модели."),
        _T("Oriented source image, untouched otherwise.",
           "Ориентированное исходное изображение, без прочих изменений."),
        _T("Canvas coordinates and geometry in JSON.", "Координаты и геометрия холста в JSON."),
        _T("Model input with the mask highlighted in red - a visual check, optional.",
           "Вход модели с красной подсветкой маски — визуальная проверка, подключать не обязательно."),
        _T("Text summary of the parameters.", "Текстовая сводка параметров."),
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        required: Dict[str, Any] = {
            "canvas_width": ("INT", {"default": 0, "min": 0, "max": MAX_CANVAS_SIDE, "step": 8,
                                     "tooltip": _T(
                "Target canvas width. 0 = use the margins below. A value below the picture width "
                "is raised to it: this node only expands, use Inpaint Crop to cut.",
                "Нужная ширина холста. 0 — брать отступы ниже. Значение меньше ширины картинки "
                "поднимается до неё: нода только расширяет, для обрезки берите Inpaint Crop.")}),
            "canvas_height": ("INT", {"default": 0, "min": 0, "max": MAX_CANVAS_SIDE, "step": 8,
                                      "tooltip": _T(
                "Target canvas height. 0 = use the margins below.",
                "Нужная высота холста. 0 — брать отступы ниже.")}),
            "anchor": (ANCHORS, {"default": "center", "tooltip": _T(
                "Where the picture sits inside the typed canvas size. Ignored when both sizes "
                "are 0.",
                "Где стоит картинка внутри заданного размера холста. Не действует, если оба "
                "размера равны 0.")}),
            "extend_left": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                    "tooltip": _T(
                "Left margin, used when canvas_width = 0. Rounded to multiple_of; dragging the "
                "frame writes it live and resets the typed sizes to 0 without a size jump.",
                "Левое поле, работает при canvas_width = 0. Округляется по multiple_of; "
                "перетаскивание рамки меняет его сразу и сбрасывает заданные размеры в 0 "
                "без скачка размера.")}),
            "extend_right": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                     "tooltip": _T(
                "Right margin, used when canvas_width = 0.",
                "Правое поле, работает при canvas_width = 0.")}),
            "extend_top": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                   "tooltip": _T(
                "Top margin, used when canvas_height = 0.",
                "Верхнее поле, работает при canvas_height = 0.")}),
            "extend_bottom": ("INT", {"default": 0, "min": 0, "max": MAX_MARGIN, "step": 1,
                                      "tooltip": _T(
                "Bottom margin, used when canvas_height = 0.",
                "Нижнее поле, работает при canvas_height = 0.")}),
            "fit_ratio": (["off"] + list(RATIOS.keys()), {"default": "off", "tooltip": _T(
                "Pad the canvas to this aspect after the size; dragging a handle freezes the "
                "current size into the margins and then sets it to off.",
                "Дополнить холст до соотношения после размера; перетаскивание ручки фиксирует "
                "текущий размер в отступах и затем ставит off.")}),
            "multiple_of": (MULTIPLES, {"default": "8", "tooltip": _T(
                "Shared grid 1..256 for parameter arrows and frame handles. The canvas box is "
                "rounded DOWN to it.",
                "Единая сетка 1..256 для стрелок параметров и ручек рамки. Кадр холста "
                "округляется ВНИЗ по ней.")}),
            "fill_mode": (FILL_MODES, {"default": "color", "tooltip": _T(
                "How the new margins are filled. color is the default: a flat colour, which "
                "outpaint LoRAs usually expect.",
                "Чем заполняются новые поля. По умолчанию color — ровный цвет, его обычно ждут "
                "outpaint-LoRA.")}),
            "fill_color": ("STRING", {"default": "#000000", "tooltip": _T(
                "Fill colour for fill_mode = color. The panel has a colour palette.",
                "Цвет заливки для fill_mode = color. В панели есть палитра цветов.")}),
            "feathering": ("INT", {"default": 16, "min": 0, "max": 256, "step": 1, "tooltip": _T(
                "Seam width used later by Stitch, not the model mask.",
                "Ширина стыка для Inpaint Stitch, а не маска для модели.")}),
            "mask_expand": ("INT", {"default": 0, "min": -256, "max": 256, "step": 1, "tooltip": _T(
                "Expand (+) or shrink (-) the extra repaint mask inside the picture.",
                "Расширяет (+) или сужает (-) дополнительную маску внутри картинки.")}),
            "mask_blur": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1, "tooltip": _T(
                "Soften the mask edges; helps the seam between the old and the new area.",
                "Размывает границы маски; помогает стыку старой и новой области.")}),
            "mask_invert": ("BOOLEAN", {"default": False, "tooltip": _T(
                "Invert the extra mask. The new margins stay marked anyway.",
                "Инвертировать дополнительную маску. Новые поля всё равно помечаются.")}),
            "mask_threshold": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 0.99, "step": 0.01,
                                         "tooltip": _T(
                "Values below this are treated as empty.",
                "Значения ниже этого считаются пустыми.")}),
            "upscale_mode": (UPSCALE_MODES, {"default": "disabled", "tooltip": _T(
                "Rescale the finished canvas for the model; the mask follows with NEAREST.",
                "Масштабировать готовый холст под модель; маска следует методом NEAREST.")}),
            "target_width": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8,
                                     "tooltip": _T("Model width.", "Ширина для модели.")}),
            "target_height": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 8,
                                      "tooltip": _T("Model height.", "Высота для модели.")}),
            "scale_factor": ("FLOAT", {"default": 1.5, "min": 0.1, "max": 8.0, "step": 0.05,
                                       "tooltip": _T("Scale multiplier.", "Множитель масштаба.")}),
            "megapixels": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 16.0, "step": 0.05,
                                     "tooltip": _T("Target megapixels, 1 MP = 1 000 000 px.",
                                                   "Нужные мегапиксели, 1 Мп = 1 000 000 px.")}),
            "upscale_method": (METHODS, {"default": "lanczos", "tooltip": _T(
                "Resampling filter; lanczos is computed in float32.",
                "Фильтр масштабирования; lanczos считается во float32.")}),
            "device_mode": (["cpu", "gpu"], {"default": "cpu", "tooltip": _T(
                "gpu speeds up blur, morphology and interpolate.",
                "gpu ускоряет размытие, морфологию и interpolate.")}),
        }
        required.update(_orientation_inputs())
        optional: Dict[str, Any] = {
            "image": ("IMAGE", {"tooltip": _T(
                "Connected frames win over the file source below.",
                "Подключённые кадры важнее файлового источника ниже.")}),
        }
        optional.update(_source_inputs())
        optional["mask"] = ("MASK", {"tooltip": _T(
            "Extra area to repaint INSIDE the picture. A mask painted in the node replaces "
            "it. The new margins are marked regardless.",
            "Дополнительная область перерисовки ВНУТРИ картинки. Маска, нарисованная в ноде, "
            "заменяет её. Новые поля помечаются независимо.")})
        return {
            "required": required,
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    @classmethod
    def IS_CHANGED(cls, unique_id: Any = None, **kwargs: Any) -> str:
        """The painted mask is not a graph input, so it must enter the cache key."""
        return _cache_key(unique_id, kwargs)

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs: Any) -> Any:
        """A subfolder pick or a fresh upload must not fail the combo membership test.
        Выбор из подпапки или свежая загрузка не должны падать на членстве в комбо."""
        return _validate_source(kwargs)

    def outpaint(self, canvas_width: int = 0, canvas_height: int = 0,
                 anchor: str = "center", extend_left: int = 0, extend_right: int = 0,
                 extend_top: int = 0, extend_bottom: int = 0, fit_ratio: str = "off",
                 multiple_of: str = "8", fill_mode: str = "color", fill_color: str = "#000000",
                 feathering: int = 16, mask_expand: int = 0, mask_blur: int = 0,
                 mask_invert: bool = False, mask_threshold: float = 0.01,
                 upscale_mode: str = "disabled", target_width: int = 1024, target_height: int = 1024,
                 scale_factor: float = 1.5, megapixels: float = 1.0, upscale_method: str = "lanczos",
                 device_mode: str = "cpu",
                 flip_mode: str = "none", angle_degrees: int = 0, rotation_preset: str = "none",
                 image_name: str = "", custom_path: str = "",
                 image: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None,
                 unique_id: Any = None) -> Tuple:
        raw = _resolve_image(image, custom_path, image_name)
        angle = _resolve_angle(angle_degrees, rotation_preset)
        img = _orient(raw, angle, flip_mode)
        n, ih, iw, _ = img.shape
        dev = _device(device_mode)
        uid = str(unique_id) if unique_id is not None else ""
        src_key = "tensor" if image is not None else (
            str(custom_path).strip() if str(custom_path).strip() else str(image_name))
        mult = max(1, int(multiple_of))
        el = min(MAX_MARGIN, _snap_grid(extend_left, mult))
        er = min(MAX_MARGIN, _snap_grid(extend_right, mult))
        et = min(MAX_MARGIN, _snap_grid(extend_top, mult))
        eb = min(MAX_MARGIN, _snap_grid(extend_bottom, mult))
        source, mask_src = _paint_source(uid, mask, n, ih, iw, angle, flip_mode)
        paint = torch.stack([
            _mask_ops(source[i].clone(), float(mask_threshold), bool(mask_invert),
                      False, False, int(mask_expand), dev)
            for i in range(n)], dim=0)
        plan = _plan_outpaint(iw, ih, (el, er, et, eb), int(canvas_width), int(canvas_height),
                              anchor, mult, fit_ratio, upscale_mode, int(target_width),
                              int(target_height), float(scale_factor), float(megapixels))
        _publish_state(uid, "outpaint", img, paint, mask_src, plan, src_key, raw, angle, flip_mode)
        y1, x1, y2, x2 = plan["box"]
        cw, ch = plan["crop_w"], plan["crop_h"]
        mw, mh = plan["model_w"], plan["model_h"]
        rgb = _parse_color(fill_color)
        frames, masks = [], []
        for i in range(n):
            frames.append(_extract_image(img[i], plan["box"], plan["off_x"], plan["off_y"],
                                         fill_mode, rgb))
            masks.append(_extract_mask(paint[i], plan["box"], plan["off_x"], plan["off_y"]))
        canvas_imgs = torch.stack(frames, dim=0)
        paint_canvas = torch.stack(masks, dim=0)
        blend = torch.stack([_gauss_blur(paint_canvas[i], int(feathering), dev) for i in range(n)], 0)
        model_imgs, model_masks = canvas_imgs, paint_canvas
        if (mw, mh) != (cw, ch):
            model_imgs = torch.stack([_resize(canvas_imgs[i], mw, mh, upscale_method, dev)
                                      for i in range(n)], dim=0)
            model_masks = _resize_maps(paint_canvas, mw, mh)
            if mask_blur > 0:
                scaled = max(1, _iround(mask_blur * mw / float(cw)))
                model_masks = torch.stack([_gauss_blur(model_masks[i], scaled, dev)
                                           for i in range(n)], dim=0)
        elif mask_blur > 0:
            model_masks = torch.stack([_gauss_blur(paint_canvas[i], int(mask_blur), dev)
                                       for i in range(n)], dim=0)
        stitcher = {
            "salt": ALGO_SALT, "original_image": img,
            "canvas_w": plan["canvas_w"], "canvas_h": plan["canvas_h"],
            "off_x": plan["off_x"], "off_y": plan["off_y"], "box": plan["box"],
            "crop_w": cw, "crop_h": ch, "model_w": mw, "model_h": mh,
            "blend_mask": blend.to(torch.float16), "paint_mask": paint_canvas.to(torch.float16),
            "feathering": int(feathering), "extended": plan["extended"], "batch": n,
        }
        box_json = json.dumps({"x": x1, "y": y1, "w": cw, "h": ch, "canvas_w": plan["canvas_w"],
                               "canvas_h": plan["canvas_h"], "off_x": plan["off_x"],
                               "off_y": plan["off_y"], "model_w": mw, "model_h": mh})
        en = (f"expand {iw}x{ih} -> canvas {plan['canvas_w']}x{plan['canvas_h']} "
              f"-> box {cw}x{ch} -> model {mw}x{mh}, frames {n}, grid {mult}, "
              f"anchor {anchor}, mask {mask_src}, fill {fill_mode}, "
              f"rotate {angle % 360}, flip {flip_mode}")
        ru = (f"расширение {iw}x{ih} → холст {plan['canvas_w']}x{plan['canvas_h']} "
              f"→ кадр {cw}x{ch} → модель {mw}x{mh}, кадров {n}, сетка {mult}, "
              f"якорь {anchor}, маска {mask_src}, заливка {fill_mode}, "
              f"поворот {angle % 360}, отражение {flip_mode}")
        if plan["notes"]:
            en += " | " + _notes_text(plan["notes"], 0)
            ru += " | " + _notes_text(plan["notes"], 1)
        report = _T(en, ru)
        preview = _tint_preview(model_imgs, model_masks)
        if uid and uid in _STATE:
            _STATE[uid]["report"] = en
            _notify(uid, "agsoft_inpaint_state")
        return (model_imgs, model_masks, stitcher, mw, mh, img, box_json, preview, report)


class AGSoft_Inpaint_Stitch:
    """Put the generated result back. / Вернуть результат в оригинал."""

    DESCRIPTION = (
        "Puts the generated result back into the original, matches its color and blends the seam. "
        "Accepts the stitcher from Inpaint Crop and from Outpaint; output_size = extended keeps the "
        "expanded canvas, and the orientation of the source node is preserved. "
        "Press ? (top right) for the full guide.\n---\n"
        "Вставляет результат обратно в оригинал, подгоняет цвет и сглаживает стык. Принимает stitcher "
        "от Inpaint Crop и от Outpaint; output_size = extended сохраняет расширенный холст, "
        "ориентация исходной ноды сохраняется. "
        "Нажмите ? (справа сверху) — подробное руководство."
    )
    CATEGORY = "AGSoft/Inpainting"
    WEB_DIRECTORY = "./web"
    FUNCTION = "stitch"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "blend_mask", "report")
    OUTPUT_TOOLTIPS = (
        _T("Original with the result stitched in.", "Оригинал с вшитым результатом."),
        _T("Exact blend weights, full frame.", "Точные веса смешивания на весь кадр."),
        _T("Text summary of the parameters.", "Текстовая сводка параметров."),
    )

    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "stitcher": ("STITCHER", {"tooltip": _T(
                    "Data from AGSoft Inpaint Crop or AGSoft Outpaint.",
                    "Данные от AGSoft Inpaint Crop или AGSoft Outpaint.")}),
                "inpainted_image": ("IMAGE", {"tooltip": _T(
                    "Generated result, any size (scaled back automatically).",
                    "Результат генерации любого размера (вернётся к исходному автоматически).")}),
                "blend_mode": (["alpha", "feather_border", "poisson", "poisson_mixed"],
                               {"default": "alpha", "tooltip": _T(
                    "alpha / border fade / Poisson (needs opencv).",
                    "alpha / гашение границы / Poisson (нужен opencv).")}),
                "blend_pixels": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1, "tooltip": _T(
                    "Extra seam blur on top of the feathering from the source node.",
                    "Дополнительное размытие стыка поверх feathering из исходной ноды.")}),
                "blend_amount": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": _T("Insertion strength.", "Сила вставки.")}),
                "color_match": (["off", "lab", "mean_std", "histogram"], {"default": "off",
                                                                          "tooltip": _T(
                    "Match the result color to the untouched area around the mask.",
                    "Подгонка цвета результата под нетронутую область вокруг маски.")}),
                "color_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": _T(
                    "How much of the color correction is applied.",
                    "Сколько цветовой коррекции применить.")}),
                "output_size": (["original", "extended"], {"default": "original", "tooltip": _T(
                    "original cuts the generated margins off, extended keeps the expanded canvas.",
                    "original срезает дорисованные поля, extended сохраняет расширенный холст.")}),
                "downscale_method": (METHODS, {"default": "lanczos", "tooltip": _T(
                    "Filter used to bring the result back.", "Фильтр возврата к исходному размеру.")}),
                "restore_outside": ("BOOLEAN", {"default": True, "tooltip": _T(
                    "Copy original pixels where the blend weight is zero.",
                    "Копировать оригинал там, где вес смешивания нулевой.")}),
                "device_mode": (["cpu", "gpu"], {"default": "cpu", "tooltip": _T(
                    "gpu speeds up resize and blur.", "gpu ускоряет масштабирование и размытие.")}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def stitch(self, stitcher: Dict[str, Any], inpainted_image: torch.Tensor,
               blend_mode: str = "alpha", blend_pixels: int = 0, blend_amount: float = 1.0,
               color_match: str = "off", color_strength: float = 0.7, output_size: str = "original",
               downscale_method: str = "lanczos", restore_outside: bool = True,
               device_mode: str = "cpu",
               unique_id: Any = None) -> Tuple[torch.Tensor, torch.Tensor, str]:
        if not isinstance(stitcher, dict) or stitcher.get("salt") != ALGO_SALT:
            raise ValueError(_T(
                "Stitcher comes from another node or an older version - reconnect the source node.",
                "Stitcher от другой ноды или старой версии - переподключите исходную ноду."))
        original = stitcher["original_image"]
        n, ih, iw, channels = original.shape
        off_x, off_y = int(stitcher["off_x"]), int(stitcher["off_y"])
        y1, x1, y2, x2 = stitcher["box"]
        cw, ch = int(stitcher["crop_w"]), int(stitcher["crop_h"])
        dev = _device(device_mode)
        gen = _norm_image(inpainted_image)
        frames = []
        for i in range(gen.shape[0]):
            frame = gen[i]
            if frame.shape[0] != ch or frame.shape[1] != cw:
                frame = _resize(frame, cw, ch, downscale_method, dev)
            frames.append(frame)
        blend_master = stitcher["blend_mask"].float()
        paint_master = stitcher["paint_mask"].float()
        keep_extended = output_size == "extended" and stitcher.get("extended", False)
        if keep_extended:
            canvas_h, canvas_w = int(stitcher["canvas_h"]), int(stitcher["canvas_w"])
            result = torch.stack([_extract_image(original[i], (0, 0, canvas_h, canvas_w),
                                                 off_x, off_y, "edge", (0.5, 0.5, 0.5))
                                  for i in range(n)], dim=0)
            weights_full = torch.zeros((n, canvas_h, canvas_w), dtype=torch.float32)
            paste_y, paste_x = y1, x1
        else:
            result = original.clone()
            weights_full = torch.zeros((n, ih, iw), dtype=torch.float32)
            paste_y, paste_x = y1 - off_y, x1 - off_x
        used_poisson = 0
        for i in range(n):
            src = frames[min(i, len(frames) - 1)]
            weight = blend_master[min(i, blend_master.shape[0] - 1)].clone()
            paint = paint_master[min(i, paint_master.shape[0] - 1)]
            if blend_pixels > 0:
                weight = _gauss_blur(weight, int(blend_pixels), dev)
            weight = (weight * float(blend_amount)).clamp(0.0, 1.0)
            ty1, tx1 = max(0, paste_y), max(0, paste_x)
            ty2 = min(result.shape[1], paste_y + ch)
            tx2 = min(result.shape[2], paste_x + cw)
            if ty2 <= ty1 or tx2 <= tx1:
                continue
            sy1, sx1 = ty1 - paste_y, tx1 - paste_x
            sy2, sx2 = sy1 + (ty2 - ty1), sx1 + (tx2 - tx1)
            dst = result[i, ty1:ty2, tx1:tx2, :].clone()
            src_np = src[sy1:sy2, sx1:sx2, :].numpy()
            dst_np = dst.numpy()
            w_part = weight[sy1:sy2, sx1:sx2]
            if color_match != "off":
                ring = (_morph(paint, 8, dev) - paint).clamp(0.0, 1.0)[sy1:sy2, sx1:sx2].numpy()
                src_np = _match_color(src_np, dst_np, ring, color_match, float(color_strength))
            if blend_mode in ("poisson", "poisson_mixed"):
                cloned = _poisson(src_np, dst_np, w_part.numpy(), blend_mode == "poisson_mixed")
                if cloned is not None:
                    used_poisson += 1
                    merged = dst_np.copy()
                    merged[..., :3] = cloned[..., :3]
                    src_np = merged
            w = w_part.numpy()[..., None]
            if blend_mode == "feather_border":
                border = _border_weight(sy2 - sy1, sx2 - sx1, max(1, int(stitcher["feathering"])))
                w = w * border[..., None]
            blended = dst_np * (1.0 - w) + src_np * w
            if restore_outside:
                blended = np.where(w <= 1e-4, dst_np, blended)
            if blended.shape[2] != channels:
                if channels == 4 and blended.shape[2] == 3:
                    blended = np.concatenate([blended, dst_np[..., 3:4]], axis=2)
                elif blended.shape[2] > channels:
                    blended = blended[..., :channels]
            result[i, ty1:ty2, tx1:tx2, :] = torch.from_numpy(blended.astype(np.float32))
            weights_full[i, ty1:ty2, tx1:tx2] = torch.from_numpy(w[..., 0].astype(np.float32))
        uid = str(unique_id) if unique_id is not None else ""
        mode_note = blend_mode
        if blend_mode in ("poisson", "poisson_mixed") and not used_poisson:
            mode_note = blend_mode + " -> alpha"
        en = (f"stitched {n} frame(s), {cw}x{ch} -> {result.shape[2]}x{result.shape[1]}, "
              f"blend {mode_note}, color {color_match}, size {output_size}")
        ru = (f"склеено кадров: {n}, {cw}x{ch} → {result.shape[2]}x{result.shape[1]}, "
              f"режим {mode_note}, цвет {color_match}, размер {output_size}")
        report = _T(en, ru)
        if uid:
            try:
                self._write_preview(uid, original[0], result[0], en)
            except Exception as exc:
                logger.warning("[AGSoft Inpaint] stitch preview failed: %s", exc)
        return (result, weights_full, report)

    def _write_preview(self, uid: str, before: torch.Tensor, after: torch.Tensor,
                       report: str) -> None:
        """Small before/after JPEGs for the panel divider, always written."""
        run = _run_dir("n" + uid)
        token = uuid.uuid4().hex[:12]
        for name, frame in (("before.jpg", before), ("after.jpg", after)):
            h, w = frame.shape[:2]
            scale = min(1.0, STITCH_PREVIEW_SIDE / float(max(h, w)))
            pw, ph = max(1, _iround(w * scale)), max(1, _iround(h * scale))
            small = frame if scale >= 1.0 else _resize(frame, pw, ph, "bilinear")
            arr = (small[..., :3].numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            _save_atomic(Image.fromarray(arr, "RGB"), os.path.join(run, name), "JPEG")
        _STATE[uid] = {
            "kind": "stitch", "token": token, "stamp": int(time.time() * 1000), "report": report,
            "w": int(after.shape[1]), "h": int(after.shape[0]),
            "before": f"/agsoft/inpaint/file?node_id={uid}&kind=before&token={token}",
            "after": f"/agsoft/inpaint/file?node_id={uid}&kind=after&token={token}",
        }
        _notify(uid, "agsoft_inpaint_state")


NODE_CLASS_MAPPINGS = {
    "AGSoft_Inpaint_Crop": AGSoft_Inpaint_Crop,
    "AGSoft_Outpaint": AGSoft_Outpaint,
    "AGSoft_Inpaint_Stitch": AGSoft_Inpaint_Stitch,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AGSoft_Inpaint_Crop": "🖼️✂️AGSoft Inpaint Crop",
    "AGSoft_Outpaint": "🖼️↔️AGSoft Outpaint",
    "AGSoft_Inpaint_Stitch": "🖼️🧵AGSoft Inpaint Stitch",
}
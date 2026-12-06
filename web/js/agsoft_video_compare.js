// ==============================================================================
// agsoft_video_compare.js
// ==============================================================================
// JS extension for the 🎬AGSoft Video Compare node.
// Версия / Version: v12.07r3
// Автор / Author: AGSoft
// Дата / Date: 07.12.2026
// ------------------------------------------------------------------------------
// Описание / Description:
//
// EN:
// Frontend companion of the video comparison node: a single DOM widget inside
// the node body plays the server-encoded H.264 preview streams and lets the
// user judge the difference visually. Three view modes are supported. In wipe
// mode two <video> elements are stacked (stream B underneath, stream A on top),
// the top layer is clipped with clip-path inset by the wipe percentage, and a
// 2px divider line marks the boundary. In side_by_side mode a single video
// plays stream S (the server-side horizontal concat of full frames B|A), so
// nothing is composited on the client. In difference mode a single video plays
// stream D (the amplified per-frame difference).
//
// Layout. The widget is one flex column: the preview takes all the free space
// (flex:1 1 auto, min-height:0), while the controls row has a fixed height. In
// the legacy canvas the panel gets an explicit pixel height; in Nodes 2.0 it
// gets 100% and adopts the space allocated by the renderer, so an empty band
// between the preview and the controls is impossible in both renderers.
//
// Sizing. The widget-free base height is measured by temporarily zeroing the
// panel's own computeSize. node.computeSize reports a size-independent minimum
// in both renderers, so the node can always be shrunk back; the real height is
// applied through refreshNodeSize. onResize absorbs the user's height into the
// panel height in the legacy canvas only; in Nodes 2.0 the renderer owns the
// layout and the panel height is never recomputed from resize events. The
// resulting node size and panel height are stored in node.properties and
// restored after a workflow reload or a tab switch through deferred ticks.
//
// Render mode. The Vue node renderer is detected from the frontend setting,
// from the DOM wrapper chain or from canvas draw silence and re-checked on a
// shared reconciliation tick; the same tick unconditionally reapplies widget
// visibility, so an external relayout cannot leave stuck visible widgets.
//
// Interaction. pointermove, pointerup, pointercancel and wheel are listened on
// document in the capture phase and hit-tested against rectangles: capture
// runs before any renderer handler, so drag and wheel work in both renderers
// even when lower layers swallow events. The preview and every visual layer
// are pointer-events:none, therefore all events fall through to the panel,
// which is the single interactive target. pointerdown on the panel starts a
// drag and takes pointer capture. The drag moves the wipe divider when the
// press is near the line, when the view is not zoomed in wipe mode, or when
// Shift is held; otherwise it pans. The wheel zooms the preview instead of the
// graph, double click resets zoom and pan, and holding Space while the cursor
// is over the preview temporarily shows side A only (wipe mode). Zoom and pan
// are client-side only and persist in node.properties.agsoft_view.
//
// Timeline. The seek slider is drawn by hand instead of using a native range
// input: a rail, a gradient fill and a glowing thumb, all positioned by
// percentage exactly like the wipe divider. A native input proved unreliable
// here twice over — its own drag depends on pointermove reaching the element
// (the Vue renderer swallows those), and once that drag is suppressed the
// browser stops repainting its thumb even though the value keeps changing, so
// the frames seeked while the handle stood still. Drawing the control removes
// the native widget from the equation: the thumb is a plain div whose left
// offset is written on every pointermove, which is the same mechanism that
// already drives the wipe line in this node. The track is focusable and handles
// Left/Right (one frame), PageUp/PageDown (one second) and Home/End, so keyboard
// seeking survives; hover, focus and active states grow and light the thumb.
//
// Widget spoiler. The first button of the controls row collapses every
// parameter widget through four independent channels (the hidden property, the
// options property, a zero computeSize and an off-screen y), leaving only the
// preview and its controls. Widgets with a connected link are never hidden,
// inputs and links are never modified, all values survive, and the state is
// stored in node.properties: a new node starts expanded, a loaded node restores
// its own state.
//
// Playback. One shared requestAnimationFrame loop keeps a master stream and
// snaps every follower whose currentTime drifts more than 0.06 s back to the
// master; the same loop updates the time label and the timeline position. The
// controls row holds the spoiler arrow, play/pause for all streams at once,
// minus/plus one frame stepping by the metadata fps, a view reset button, a
// save button, the seek timeline and a time label in "current / duration s"
// format. While the timeline is dragged the loop never overwrites the thumb.
//
// Save. The save button composites the currently displayed comparison frame
// into a canvas per active mode (wipe draws B fully and then A clipped at the
// divider; the other modes draw the master stream as is), converts it to a PNG
// blob and posts it to the loopback-only endpoint; on success the time label is
// replaced by "saved: <file name>" for two seconds.
//
// Metadata and lifecycle. Cache metadata is fetched by an independent poll per
// node and additionally on graph execution events and on workflow configure;
// until a key arrives the preview shows a bilingual placeholder. Every
// re-render stops and detaches the previous streams first. Widget callbacks are
// wrapped with the previous callback preserved and invoked first. Every
// initialization step is isolated, so a failure of one step cannot disable the
// others; timers, global drag state, key listeners, streams and the live-panel
// entry are released when the node is removed.
//
// ---
//
// RU:
// Фронтенд-спутник ноды сравнения видео: один DOM-виджет внутри тела ноды
// проигрывает закодированные сервером H.264 превью-потоки и даёт визуально
// оценить разницу. Поддерживаются три режима просмотра. В режиме wipe два
// элемента <video> наложены друг на друга (поток B снизу, поток A сверху),
// верхний слой обрезан через clip-path inset по проценту wipe, а границу
// отмечает линия-разделитель 2px. В режиме side_by_side одно видео проигрывает
// поток S (серверная горизонтальная склейка полных кадров B|A), поэтому на
// клиенте ничего не склеивается. В режиме difference одно видео проигрывает
// поток D (усиленная покадровая разница).
//
// Раскладка. Виджет — одна flex-колонка: превью забирает всё свободное место
// (flex:1 1 auto, min-height:0), а строка управления имеет фиксированную
// высоту. В Classic-канвасе панель получает явную пиксельную высоту; в
// Nodes 2.0 она получает 100% и подхватывает место, выделенное рендерером,
// поэтому пустая полоса между превью и панелью невозможна в обоих рендерерах.
//
// Размеры. Базовая высота без виджета измеряется временным обнулением
// собственного computeSize панели. node.computeSize отдаёт минимум, не
// зависящий от текущего размера, в обоих рендерерах, поэтому ноду всегда можно
// сжать обратно; реальная высота применяется через refreshNodeSize. onResize
// впитывает пользовательскую высоту в высоту панели только в Classic-канвасе;
// в Nodes 2.0 раскладкой владеет рендерер, и высота панели никогда не
// пересчитывается из событий ресайза. Итоговый размер ноды и высота панели
// пишутся в node.properties и восстанавливаются после перезагрузки workflow
// или смены вкладки серией отложенных тиков.
//
// Режим рендера. Vue-рендерер нод определяется по настройке фронтенда, по
// цепочке DOM-обёрток либо по тишине canvas-отрисовки и перепроверяется в
// общем тике реконсиляции; тот же тик безусловно переприменяет видимость
// виджетов, поэтому внешняя перекладка не может оставить залипшие виджеты.
//
// Взаимодействие. pointermove, pointerup, pointercancel и wheel слушаются на
// document в capture-фазе с hit-test по прямоугольникам: capture срабатывает
// раньше любых обработчиков рендерера, поэтому драг и колесо работают в обоих
// рендерерах, даже если нижние слои гасят события. Превью и все визуальные слои
// имеют pointer-events:none, поэтому все события проваливаются на панель — она
// единственная интерактивная цель. pointerdown на панели начинает драг и берёт
// pointer capture. Драг двигает wipe-разделитель, если нажатие рядом с линией,
// если вид не увеличен в режиме wipe или если удерживается Shift; иначе он
// панорамирует. Колесо масштабирует превью, а не граф, двойной клик сбрасывает
// зум и панорамирование, а удержание Space при курсоре над превью временно
// показывает только сторону A (режим wipe). Зум и панорамирование — только
// клиентские, хранятся в node.properties.agsoft_view.
//
// Таймлайн. Ползунок перемотки нарисован вручную вместо нативного range:
// рельс, градиентное заполнение и светящийся thumb — все позиционируются
// процентом ровно как wipe-разделитель. Нативный input подвёл здесь дважды:
// его собственный драг зависит от pointermove, доходящего до элемента (Vue-
// рендерер их гасит), а когда этот драг подавлен, браузер перестаёт
// перерисовывать thumb, хотя значение продолжает меняться — кадры едут, а
// ручка стоит. Отрисовка контрола убирает нативный виджет из уравнения: thumb
// это обычный div, которому left пишется на каждом pointermove — тот же
// механизм, что уже двигает wipe-линию в этой ноде. Трек фокусируемый и
// обрабатывает Left/Right (кадр), PageUp/PageDown (секунда) и Home/End, поэтому
// клавиатурная перемотка сохранена; hover, focus и active увеличивают и
// подсвечивают thumb.
//
// Спойлер виджетов. Первая кнопка строки управления сворачивает все виджеты
// параметров через четыре независимых канала (свойство hidden, свойство
// options, нулевой computeSize и вынос y за экран), оставляя только превью и
// его панель. Виджеты с подключённым линком не скрываются никогда, входы и
// линки не модифицируются, все значения сохраняются, состояние пишется в
// node.properties: новая нода создаётся развёрнутой, загруженная восстанавливает
// своё состояние.
//
// Воспроизведение. Один общий цикл requestAnimationFrame держит master-поток и
// подтягивает к нему каждый follower, чей currentTime ушёл более чем на 0.06 s;
// тот же цикл обновляет метку времени и позицию таймлайна. Строка управления
// содержит стрелку-спойлер, play/pause сразу для всех потоков, минус/плюс один
// кадр с шагом по fps из метаданных, кнопку сброса вида, кнопку сохранения,
// таймлайн перемотки и метку времени в формате «текущее / длительность s».
// Пока таймлайн тянут, цикл не перезаписывает thumb.
//
// Сохранение. Кнопка сохранения собирает текущий отображаемый кадр сравнения в
// canvas по активному режиму (wipe рисует B целиком, затем A, обрезанный по
// разделителю; остальные режимы рисуют master-поток как есть), конвертирует его
// в PNG-blob и отправляет на loopback-only эндпоинт; при успехе метка времени
// на две секунды заменяется на «saved: <имя файла>».
//
// Метаданные и жизненный цикл. Метаданные кэша запрашиваются независимым
// поллингом на ноду, дополнительно по событиям выполнения графа и при
// конфигурировании workflow; пока ключ не получен, в превью висит двуязычная
// заглушка. Каждый рендер сначала останавливает и отключает предыдущие потоки.
// Колбэки виджетов обёрнуты с сохранением и первоочередным вызовом предыдущего
// колбэка. Каждый шаг инициализации изолирован, поэтому сбой одного шага не
// отключает остальные; таймеры, глобальный драг, слушатели клавиш, потоки и
// запись в списке живых панелей освобождаются при удалении ноды.
// ------------------------------------------------------------------------------
// Возможности / Features:
//
// ⚡ Three view modes from the server H.264 streams: wipe with a draggable 2px
// line, side_by_side (single stream S), difference (stream D).
// Три режима просмотра из серверных H.264-потоков: wipe с перетаскиваемой
// линией 2px, side_by_side (один поток S), difference (поток D).
//
// ⚡ One flex-column DOM widget: preview flexes, controls are fixed, no empty
// band in Classic or Nodes 2.0.
// Один flex-колоночный DOM-виджет: превью тянется, панель фиксирована, пустой
// полосы нет ни в Classic, ни в Nodes 2.0.
//
// ⚡ Free resize in both directions: size-independent minimum, user size and
// panel height persisted and restored through deferred ticks.
// Свободный ресайз в обе стороны: минимум не зависит от размера, размер ноды и
// высота панели сохраняются и восстанавливаются отложенными тиками.
//
// ⚡ Document-capture interaction with rect hit-testing: divider drag, pan,
// wheel zoom and double-click reset work in both renderers.
// Взаимодействие через document-capture с hit-test по rect: драг разделителя,
// панорамирование, зум колесом и сброс двойным кликом работают в обоих
// рендерерах.
//
// ⚡ Hand-drawn timeline: rail, gradient fill and a glowing thumb positioned by
// percentage, so the handle always follows the pointer in Classic and Vue.
// Нарисованный таймлайн: рельс, градиентное заполнение и светящийся thumb,
// позиционируемые процентом — ручка всегда идёт за курсором в Classic и Vue.
//
// ⚡ Keyboard seeking on the focusable track: Left/Right by frame, PageUp/
// PageDown by second, Home/End to the edges; hover and focus light the thumb.
// Клавиатурная перемотка на фокусируемом треке: Left/Right по кадру, PageUp/
// PageDown по секунде, Home/End по краям; hover и focus подсвечивают thumb.
//
// ⚡ Widget spoiler through four independent channels: only the preview panel
// stays, linked widgets are never hidden, values and links survive.
// Спойлер виджетов через четыре независимых канала: остаётся только панель
// превью, виджеты с линком не скрываются, значения и линки сохраняются.
//
// ⚡ Synced playback: one master stream, followers snapped within 0.06 s, a
// single shared rAF loop, ±1 frame steps and a live time label.
// Синхронное воспроизведение: один master-поток, подтяжка follower в пределах
// 0.06 s, один общий rAF-цикл, шаги ±1 кадр и живая метка времени.
//
// ⚡ Space hold to peek side A in wipe mode; zoom and pan persist in
// node.properties and never touch the Python widgets.
// Удержание Space для показа стороны A в режиме wipe; зум и панорамирование
// хранятся в node.properties и не трогают виджеты Python.
//
// ⚡ Save button composites the current comparison frame per mode and stores it
// as PNG into the output folder, with a two-second label confirmation.
// Кнопка сохранения собирает текущий кадр сравнения по режиму и пишет его в PNG
// в папку output с двухсекундным подтверждением в метке.
// ==============================================================================

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Video Compare] JS extension loaded v12.07r3 (hand-drawn timeline, thumb follows pointer)");

const NODE_CLASS = "AGSoft_VideoCompare";
const MIN_NODE_WIDTH = 320;
const CTRL_H = 30;                 // высота панели управления / controls row height
const GAP = 6;                     // зазор flex-колонки / flex column gap
const FIXED_H = CTRL_H + GAP;      // фиксированная часть панели / fixed panel part
const MIN_PREVIEW_H = 60;          // минимум превью / minimum preview height
const MIN_PANEL_H = MIN_PREVIEW_H + FIXED_H;
const PANEL_DEFAULT_H = 240 + FIXED_H;
const BOTTOM_GAP = 4;              // зазор под панелью в Classic / gap below panel in Classic
const POLL_MS = 1500;              // шаг поллинга meta / meta polling step
const MODE_TICK_MS = 500;          // шаг реконсиляции / reconciliation step
const VUE_SILENCE_MS = 1500;       // тишина canvas = Vue / canvas silence means Vue
const RESTORE_TICKS = [0, 60, 180, 420];
const RESTORE_LOCK_MS = 1200;
const Y_OFF = -9999;               // вынос из карты попаданий / off the hit map
const STYLE_ID = "agsoft-video-compare-style";

const modeWatchers = new Set();
let modeTimer = null;

// Реестр живых панелей и состояние активного драга (одно на страницу).
// Registry of live panels and the active drag state (one per page).
const livePanels = new Set();
const drag = { st: null, kind: "wipe", x: 0, y: 0, px: 0, py: 0 };
let globalBound = false;

function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Video Compare] " + label + " skipped:", e);
        return null;
    }
}

function num(v, d) {
    const p = Number(v);
    return Number.isFinite(p) ? p : d;
}
function clamp(v, lo, hi) {
    return Math.max(lo, Math.min(hi, v));
}
function base() {
    return (api && api.api_base) ? api.api_base : "";
}

function el(tag, css, parent) {
    const d = document.createElement(tag);
    if (css) d.style.cssText = css;
    if (parent) parent.appendChild(d);
    return d;
}

// Стили контролов один раз на страницу: hover/focus/active живут в CSS,
// поэтому не зависят от pointerenter/pointerleave, ненадёжных в Vue.
// Control styles once per page: hover/focus/active live in CSS, so they do not
// depend on pointerenter/pointerleave, which are unreliable in Vue.
function ensureStyle() {
    if (document.getElementById(STYLE_ID)) return;
    const s = document.createElement("style");
    s.id = STYLE_ID;
    s.textContent = [
        ".agvc-btn{transition:background .12s ease,border-color .12s ease,transform .08s ease;}",
        ".agvc-btn:hover{background:#31434b;border-color:#4a6069;}",
        ".agvc-btn:active{transform:translateY(1px);}",
        ".agvc-track{position:relative;flex:1 1 40px;min-width:28px;height:16px;margin:0 5px;",
        "cursor:pointer;touch-action:none;outline:none;}",
        ".agvc-rail{position:absolute;left:0;right:0;top:50%;height:4px;margin-top:-2px;",
        "border-radius:2px;background:#2b3a42;pointer-events:none;}",
        ".agvc-fill{position:absolute;left:0;top:50%;height:4px;margin-top:-2px;width:0%;",
        "border-radius:2px;background:linear-gradient(90deg,#3d6b7d,#7fd4ff);pointer-events:none;}",
        ".agvc-thumb{position:absolute;top:50%;left:0%;width:10px;height:10px;margin:-5px 0 0 -5px;",
        "border-radius:50%;background:#7fd4ff;box-shadow:0 0 6px rgba(127,212,255,.65);",
        "pointer-events:none;transition:transform .12s ease,box-shadow .12s ease;}",
        ".agvc-track:hover .agvc-thumb{transform:scale(1.3);box-shadow:0 0 10px rgba(127,212,255,.9);}",
        ".agvc-track:focus-visible .agvc-thumb{transform:scale(1.3);",
        "box-shadow:0 0 0 3px rgba(127,212,255,.28),0 0 10px rgba(127,212,255,.9);}",
        ".agvc-track.agvc-active .agvc-thumb{transform:scale(1.45);",
        "box-shadow:0 0 12px rgba(127,212,255,1);}",
    ].join("");
    document.head.appendChild(s);
}

function findWidget(node, name) {
    for (const w of node.widgets || []) {
        if (w && w.name === name) return w;
    }
    return null;
}
function widgetValue(node, name, dflt) {
    const w = findWidget(node, name);
    return w ? w.value : dflt;
}
function setWidgetValue(node, name, value) {
    const w = findWidget(node, name);
    if (w) w.value = value;
}

function streamUrl(key, side) {
    return base() + `/agsoft/video_compare/stream?key=${key}&side=${side}`;
}
function metaUrl(node) {
    return base() + `/agsoft/video_compare/meta?node=${String(node.id)}`;
}

function vueNodesSetting() {
    if (!app.ui || !app.ui.settings || typeof app.ui.settings.getSettingValue !== "function") return null;
    try {
        const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
        return typeof v === "boolean" ? v : null;
    } catch (e) {
        return null;
    }
}
function watchMode(c) {
    modeWatchers.add(c);
    if (!modeTimer) {
        modeTimer = setInterval(() => {
            const now = Date.now();
            for (const ctl of modeWatchers) {
                try {
                    ctl.check(now);
                } catch (e) {
                    console.warn("[AGSoft Video Compare] mode check skipped:", e);
                }
            }
        }, MODE_TICK_MS);
    }
}
function unwatchMode(c) {
    modeWatchers.delete(c);
    if (!modeWatchers.size && modeTimer) {
        clearInterval(modeTimer);
        modeTimer = null;
    }
}

//------------------------------------------------------------------------------
// Спойлер виджетов: четыре независимых канала скрытия
// Widget spoiler: four independent hiding channels
//------------------------------------------------------------------------------
function isLinkedInput(node, name) {
    if (!name) return false;
    for (const inp of node.inputs || []) {
        if (inp && inp.name === name && inp.link !== null && inp.link !== undefined) return true;
    }
    return false;
}

function zeroSize() {
    return [0, -4];
}

function applySize(w, hidden) {
    if (hidden) {
        if (!Object.prototype.hasOwnProperty.call(w, "__ag_cs")) {
            w.__ag_cs = typeof w.computeSize === "function" ? w.computeSize : null;
        }
        w.computeSize = zeroSize;
    } else if (Object.prototype.hasOwnProperty.call(w, "__ag_cs")) {
        if (w.__ag_cs) w.computeSize = w.__ag_cs;
        else delete w.computeSize;
        delete w.__ag_cs;
    }
}

function setHidden(w, hidden) {
    safe(() => { w.hidden = hidden; }, "hidden flag");
    safe(() => { if (w.options) w.options.hidden = hidden; }, "options flag");
    safe(() => {
        if (hidden) w.y = Y_OFF;
        else if (w.y === Y_OFF) w.y = 0;
    }, "hit map");
    safe(() => applySize(w, hidden), "size");
}

// Переприменяется безусловно: внешняя перекладка не оставит залипших виджетов.
// Reapplied unconditionally so an external relayout cannot leave stuck widgets.
function applyVisibility(node) {
    const st = node.__ag;
    if (!st) return;
    for (const w of node.widgets || []) {
        if (!w || w === st.panelWidget || w.name === "agsoft_panel") continue;
        const want = isLinkedInput(node, w.name) ? false : !!st.collapsed;
        setHidden(w, want);
    }
}

function updateToggle(node) {
    const st = node.__ag;
    if (!st || !st.toggleBtn) return;
    st.toggleBtn.textContent = st.collapsed ? "▾" : "▴";
    st.toggleBtn.title = st.collapsed
        ? "Show all parameters / Показать все параметры"
        : "Hide all parameters / Скрыть все параметры";
}

//------------------------------------------------------------------------------
// Размеры: панель + пользовательский размер / sizes: panel + user size
//------------------------------------------------------------------------------
function baseSize(node) {
    const st = node.__ag;
    const w = st.panelWidget;
    const orig = w ? w.computeSize : null;
    if (w) w.computeSize = () => [0, 0];
    let s;
    try {
        s = st.baseComputeSize ? st.baseComputeSize.call(node) : [MIN_NODE_WIDTH, 120];
    } finally {
        if (w) w.computeSize = orig;
    }
    return [s[0] || MIN_NODE_WIDTH, Math.max(0, s[1] || 0)];
}
function panelHeight(node) {
    const st = node.__ag;
    return Math.max(MIN_PANEL_H, num(st.panelH, PANEL_DEFAULT_H));
}
function bottomGap(node) {
    return node.__ag.vueMode ? 0 : BOTTOM_GAP;
}

function syncPreviewBox(node) {
    const st = node.__ag;
    if (!st || !st.panelEl) return;
    if (st.vueMode) {
        let el = st.panelEl.parentElement;
        while (el && el !== document.body && el.children.length === 1) {
            el.style.display = "flex";
            el.style.flexDirection = "column";
            el.style.flex = "1 1 auto";
            el.style.height = "100%";
            el.style.minHeight = "0";
            el = el.parentElement;
        }
        if (el && el !== document.body) {
            el.style.flex = "1 1 auto";
            el.style.minHeight = "0";
        }
        st.panelEl.style.height = "100%";
        return;
    }
    st.panelEl.style.height = `${panelHeight(node)}px`;
}

function persistUserSize(node) {
    const st = node.__ag;
    if (!st || !st.ready || !node.properties) return;
    const w = Math.round(num(node.size[0], MIN_NODE_WIDTH));
    const h = Math.round(num(node.size[1], 0));
    if (h <= 0) return;
    const prev = node.properties.agsoft_node_size;
    if (Array.isArray(prev) && prev[0] === w && prev[1] === h) return;
    node.properties.agsoft_node_size = [w, h];
    node.properties.agsoft_panel_h = Math.round(panelHeight(node));
}
function savedNodeSize(node) {
    const raw = node.properties ? node.properties.agsoft_node_size : null;
    if (!Array.isArray(raw) || raw.length < 2) return null;
    const w = num(raw[0], 0);
    const h = num(raw[1], 0);
    if (w < MIN_NODE_WIDTH || h <= 0) return null;
    return [w, h];
}
function refreshNodeSize(node) {
    const st = node.__ag;
    if (!st) return;
    const base = baseSize(node);
    const width = Math.max(node.size[0], base[0], MIN_NODE_WIDTH);
    const height = base[1] + panelHeight(node) + bottomGap(node);
    if (node.size[0] !== width || Math.abs(node.size[1] - height) > 0.5) node.setSize([width, height]);
    st.lastHeight = node.size[1];
    persistUserSize(node);
    syncPreviewBox(node);
    node.setDirtyCanvas(true, true);
}
function applyUserSize(node) {
    const st = node.__ag;
    if (!st) return;
    const saved = savedNodeSize(node);
    const base = baseSize(node);
    if (saved) {
        st.panelH = Math.max(MIN_PANEL_H, saved[1] - base[1] - bottomGap(node));
        if (node.size[0] !== saved[0] || Math.abs(node.size[1] - saved[1]) > 0.5) {
            node.setSize([saved[0], saved[1]]);
        }
        st.lastHeight = node.size[1];
        syncPreviewBox(node);
        node.setDirtyCanvas(true, true);
        return;
    }
    refreshNodeSize(node);
}
function scheduleRestore(node) {
    const st = node.__ag;
    if (!st) return;
    st.ready = false;
    for (const t of st.restoreTimers) clearTimeout(t);
    st.restoreTimers = [];
    for (const d of RESTORE_TICKS) {
        st.restoreTimers.push(setTimeout(() => {
            if (node.__ag) applyUserSize(node);
        }, d));
    }
    st.restoreTimers.push(setTimeout(() => {
        if (!node.__ag) return;
        applyUserSize(node);
        node.__ag.ready = true;
        persistUserSize(node);
    }, RESTORE_LOCK_MS));
}
function setVueMode(node, on) {
    const st = node.__ag;
    if (!st || st.vueMode === on) return;
    st.vueMode = on;
    syncPreviewBox(node);
    if (st.ready) refreshNodeSize(node);
    node.setDirtyCanvas(true, true);
}

// Спойлер: высота превью сохраняется, нода сжимается ровно на строки виджетов.
// Spoiler: the preview height is kept, the node shrinks by the widget rows only.
function applyCollapsed(node, collapsed) {
    const st = node.__ag;
    if (!st) return;
    st.collapsed = !!collapsed;
    node.properties = node.properties || {};
    node.properties.agsoft_collapsed = st.collapsed;
    safe(() => applyVisibility(node), "visibility");
    safe(() => updateToggle(node), "toggle");
    safe(() => {
        // В Vue раскладкой владеет рендерер: высоту не пересчитываем.
        // In Vue the renderer owns the layout: do not recompute the height.
        if (st.vueMode) {
            syncPreviewBox(node);
            node.setDirtyCanvas(true, true);
            return;
        }
        refreshNodeSize(node);
    }, "collapse size");
}

//------------------------------------------------------------------------------
// Вид области просмотра / viewport rendering
//------------------------------------------------------------------------------
function setWipe(st) {
    if (st.layerA) st.layerA.style.clipPath = `inset(0 0 0 ${st.peek ? 0 : st.wipe}%)`;
    if (st.handle) {
        st.handle.style.left = `${st.wipe}%`;
        st.handle.style.opacity = st.peek ? "0" : "1";
    }
}
function applyTransform(st) {
    const tr = `translate(${st.panX}px, ${st.panY}px) scale(${st.zoom})`;
    for (const v of st.vids) v.style.transform = tr;
}
// Зум/панорамирование — клиентские, живут в properties, PY-виджетов не трогаем.
// Zoom/pan are client-side, live in properties, Python widgets are untouched.
function persistView(st) {
    const node = st.node;
    if (!node.properties) return;
    node.properties.agsoft_view = { zoom: st.zoom, panX: st.panX, panY: st.panY };
}

// Позиция таймлайна: единственная точка записи геометрии ползунка.
// Timeline position: the single place that writes the handle geometry.
function setTimeline(st, pos) {
    const p = clamp(num(pos, 0), 0, 1);
    st.seekPos = p;
    const pct = `${(p * 100).toFixed(2)}%`;
    if (st.fill) st.fill.style.width = pct;
    if (st.thumb) st.thumb.style.left = pct;
    if (st.track) st.track.setAttribute("aria-valuenow", String(Math.round(p * 1000)));
}

function makeVideo(st, side, css, parent) {
    const v = el("video", css, parent);
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.src = streamUrl(st.key, side);
    v.onerror = () => console.warn("[AGSoft Video Compare] preview stream failed to load");
    st.vids.push(v);
    return v;
}
function stopStreams(st) {
    for (const v of st.vids) {
        safe(() => {
            v.pause();
            v.removeAttribute("src");
            v.load();
        }, "stop stream");
    }
    st.vids = [];
    st.master = null;
    st.vA = null;
    st.vB = null;
    st.layerA = null;
    st.handle = null;
}

function saveFrame(node, st) {
    if (!st.key) return;
    const mode = st.mode;
    let canvas = null;
    try {
        if (mode === "wipe" && st.vA && st.vB) {
            const w = st.vB.videoWidth;
            const h = st.vB.videoHeight;
            if (!w || !h) return;
            canvas = document.createElement("canvas");
            canvas.width = w;
            canvas.height = h;
            const ctx = canvas.getContext("2d");
            ctx.drawImage(st.vB, 0, 0, w, h);
            const x = Math.round(w * st.wipe / 100);
            ctx.save();
            ctx.beginPath();
            ctx.rect(x, 0, w - x, h);
            ctx.clip();
            ctx.drawImage(st.vA, 0, 0, w, h);
            ctx.restore();
        } else if (st.master && st.master.videoWidth) {
            const w = st.master.videoWidth;
            const h = st.master.videoHeight;
            canvas = document.createElement("canvas");
            canvas.width = w;
            canvas.height = h;
            canvas.getContext("2d").drawImage(st.master, 0, 0, w, h);
        }
    } catch (e) {
        console.warn("[AGSoft Video Compare] save frame canvas skipped:", e);
        return;
    }
    if (!canvas) return;
    canvas.toBlob((blob) => {
        if (!blob) return;
        fetch(base() + `/agsoft/video_compare/save_frame?mode=${mode}&node=${String(node.id)}`,
            { method: "POST", body: blob })
            .then((r) => r.json())
            .then((j) => {
                if (st.label && j && j.name) {
                    st.label.textContent = "saved: " + j.name;
                    st.labelLock = Date.now() + 2000;
                }
            })
            .catch((e) => console.warn("[AGSoft Video Compare] save frame failed:", e));
    }, "image/png");
}

//------------------------------------------------------------------------------
// Синхронизация воспроизведения / playback synchronization
//------------------------------------------------------------------------------
function syncFollowers(st) {
    // Подгоняем все видео к master без покадровых DOM-записей кроме метки.
    // Snap all videos to master; no per-frame DOM writes except the label.
    if (!st.master) return;
    const t = st.master.currentTime;
    for (const v of st.vids) {
        if (v !== st.master && Math.abs(v.currentTime - t) > 0.06) v.currentTime = t;
    }
    if (st.label && (!st.labelLock || Date.now() > st.labelLock)) {
        const dur = st.meta && st.meta.duration ? st.meta.duration : (st.master.duration || 0);
        const txt = `${t.toFixed(2)} / ${dur.toFixed(2)}s`;
        if (st.label.textContent !== txt) st.label.textContent = txt;
    }
    if (st.track && !st.seekDrag && st.master.duration) {
        setTimeline(st, t / st.master.duration);
    }
}
function seekAll(st, t) {
    for (const v of st.vids) {
        safe(() => { v.currentTime = Math.max(0, t); }, "seek");
    }
}
function playToggle(st) {
    if (!st.master) return;
    const start = st.master.paused;
    for (const v of st.vids) {
        safe(() => {
            if (start) {
                const p = v.play();
                if (p && typeof p.catch === "function") {
                    p.catch((e) => console.warn("[AGSoft Video Compare] play skipped:", e));
                }
            } else {
                v.pause();
            }
        }, "play toggle");
    }
}
function stepFrames(st, k) {
    if (!st.master) return;
    const fps = st.meta && st.meta.fps ? st.meta.fps : 24;
    for (const v of st.vids) safe(() => v.pause(), "pause");
    const dur = st.master.duration || 0;
    const t = clamp(st.master.currentTime + k / fps, 0, dur || st.master.currentTime);
    seekAll(st, t);
    if (dur) setTimeline(st, t / dur);
}

function render(node) {
    const st = node.__ag;
    if (!st || !st.previewEl) return;
    stopStreams(st);
    setTimeline(st, 0);
    st.previewEl.textContent = "";
    st.mode = widgetValue(node, "view_mode", "wipe");
    st.wipe = num(widgetValue(node, "wipe_position", 50), 50);
    const view = node.properties ? node.properties.agsoft_view : null;
    st.zoom = clamp(num(view && view.zoom, 1), 0.1, 10);
    st.panX = clamp(num(view && view.panX, 0), -5000, 5000);
    st.panY = clamp(num(view && view.panY, 0), -5000, 5000);
    if (!st.key) {
        const ph = el("div", "position:absolute;inset:0;display:flex;align-items:center;" +
            "justify-content:center;font:11px monospace;color:#78909c;pointer-events:none;",
            st.previewEl);
        ph.textContent = "run the graph to preview / запустите граф для превью";
        return;
    }
    const fill = "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;" +
        "transform-origin:center center;user-select:none;pointer-events:none;background:#000;";
    if (st.mode === "wipe") {
        const layerB = el("div", "position:absolute;inset:0;z-index:1;pointer-events:none;",
            st.previewEl);
        st.vB = makeVideo(st, "B", fill, layerB);
        st.layerA = el("div", "position:absolute;inset:0;z-index:2;pointer-events:none;",
            st.previewEl);
        st.vA = makeVideo(st, "A", fill, st.layerA);
        st.master = st.vB;
        st.handle = el("div", "position:absolute;top:0;bottom:0;width:2px;background:#7fd4ff;" +
            "z-index:3;pointer-events:none;", st.previewEl);
        setWipe(st);
    } else if (st.mode === "side_by_side") {
        // ОДИН серверный поток S: полные кадры B|A, ничего не режется на клиенте.
        // ONE server stream S: full frames B|A, nothing is cut client-side.
        st.master = makeVideo(st, "S", fill + "z-index:1;", st.previewEl);
    } else {
        st.master = makeVideo(st, "D", fill + "z-index:1;", st.previewEl);
    }
    applyTransform(st);
}

//------------------------------------------------------------------------------
// Глобальный перехват: capture на document раньше любых обработчиков рендерера
// Global interception: document capture runs before any renderer handler
//------------------------------------------------------------------------------
function previewRect(st) {
    if (!st || !st.previewEl || !st.previewEl.isConnected) return null;
    const r = st.previewEl.getBoundingClientRect();
    return (r.width > 0 && r.height > 0) ? r : null;
}
function insideRect(r, x, y) {
    return !!r && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
}
function hitPreview(x, y) {
    for (const st of livePanels) {
        const r = previewRect(st);
        if (insideRect(r, x, y)) return st;
    }
    return null;
}

function applyDragMove(st, clientX, clientY) {
    const node = st.node;
    // Таймлайн: геометрия по rect самого трека, а не превью.
    // Timeline: geometry from the track's own rect, not the preview.
    if (drag.kind === "seek") {
        if (!st.track || !st.master || !st.master.duration) return;
        const rr = st.track.getBoundingClientRect();
        if (rr.width <= 0) return;
        const pct = clamp((clientX - rr.left) / rr.width, 0, 1);
        setTimeline(st, pct);
        seekAll(st, pct * st.master.duration);
        node.setDirtyCanvas(true, true);
        return;
    }
    const r = previewRect(st);
    if (!r) return;
    if (drag.kind === "wipe") {
        st.wipe = Math.round(clamp(((clientX - r.left) / r.width) * 100, 0, 100));
        setWipe(st);
        setWidgetValue(node, "wipe_position", st.wipe);
    } else {
        st.panX = clamp(Math.round(drag.px + clientX - drag.x), -5000, 5000);
        st.panY = clamp(Math.round(drag.py + clientY - drag.y), -5000, 5000);
        applyTransform(st);
        persistView(st);
    }
    node.setDirtyCanvas(true, true);
}

function onGlobalMove(e) {
    if (drag.st) {
        e.preventDefault();
        e.stopPropagation();
        applyDragMove(drag.st, e.clientX, e.clientY);
        return;
    }
    for (const st of livePanels) {
        st.hover = insideRect(previewRect(st), e.clientX, e.clientY);
    }
}
function onGlobalUp(e) {
    // Отпускание таймлайна ловим здесь же: никаких window-слушателей на рендер.
    // Timeline release is caught here too: no per-render window listeners.
    for (const st of livePanels) {
        st.seekDrag = false;
        if (st.track) st.track.classList.remove("agvc-active");
    }
    if (!drag.st) return;
    const st = drag.st;
    drag.st = null;
    try {
        if (st.panelEl && st.pointerId !== undefined && st.panelEl.hasPointerCapture &&
            st.panelEl.hasPointerCapture(st.pointerId)) {
            st.panelEl.releasePointerCapture(st.pointerId);
        }
    } catch (err) {
        console.warn("[AGSoft Video Compare] release capture skipped:", err);
    }
    st.pointerId = undefined;
    e.stopPropagation();
}
function onGlobalWheel(e) {
    if (drag.st) {
        e.preventDefault();
        e.stopPropagation();
        return;
    }
    const st = hitPreview(e.clientX, e.clientY);
    if (!st || !st.key) return;
    e.preventDefault();
    e.stopPropagation();
    if (typeof e.stopImmediatePropagation === "function") e.stopImmediatePropagation();
    const z = clamp(st.zoom * (e.deltaY < 0 ? 1.1 : 1 / 1.1), 0.1, 10);
    st.zoom = Math.round(z * 100) / 100;
    applyTransform(st);
    persistView(st);
    st.node.setDirtyCanvas(true, true);
}
function bindGlobal() {
    if (globalBound) return;
    globalBound = true;
    safe(ensureStyle, "styles");
    document.addEventListener("pointermove", onGlobalMove, true);
    document.addEventListener("pointerup", onGlobalUp, true);
    document.addEventListener("pointercancel", onGlobalUp, true);
    document.addEventListener("wheel", onGlobalWheel, { capture: true, passive: false });
}

//------------------------------------------------------------------------------
// Панель: превью + управление в одном виджете / panel: preview + controls
//------------------------------------------------------------------------------
function buildControls(node, st, parent) {
    const row = el("div", `flex:0 0 ${CTRL_H}px;display:flex;align-items:center;gap:4px;` +
        `height:${CTRL_H}px;width:100%;box-sizing:border-box;padding:0 2px;flex-wrap:nowrap;` +
        `overflow:hidden;`, parent);
    const btn = (txt, fn, title) => {
        const b = el("button", "flex:0 0 auto;font:10px monospace;color:#9ecbdd;background:#263238;" +
            "border:1px solid #37474f;border-radius:6px;padding:1px 6px;cursor:pointer;", row);
        b.className = "agvc-btn";
        b.textContent = txt;
        if (title) b.title = title;
        b.onclick = () => safe(fn, "control");
        return b;
    };
    st.toggleBtn = btn("▴", () => applyCollapsed(node, !st.collapsed),
        "Hide all parameters / Скрыть все параметры");
    btn("▶/❚❚", () => playToggle(st), "play or pause all streams / играть или пауза всех потоков");
    btn("−1f", () => stepFrames(st, -1), "previous frame / предыдущий кадр");
    btn("+1f", () => stepFrames(st, 1), "next frame / следующий кадр");
    btn("⟲", () => {
        st.zoom = 1;
        st.panX = 0;
        st.panY = 0;
        applyTransform(st);
        persistView(st);
    }, "reset zoom and pan / сбросить зум и панорамирование");
    btn("💾", () => saveFrame(node, st),
        "save current comparison frame to output / сохранить текущий кадр сравнения в output");

    // Таймлайн без нативного input: рельс + заполнение + thumb, все проценты.
    // Timeline without a native input: rail + fill + thumb, all percentages.
    const track = el("div", "", row);
    track.className = "agvc-track";
    track.tabIndex = 0;
    track.setAttribute("role", "slider");
    track.setAttribute("aria-valuemin", "0");
    track.setAttribute("aria-valuemax", "1000");
    track.setAttribute("aria-valuenow", "0");
    track.setAttribute("aria-label", "Seek timeline / Таймлайн перемотки");
    track.title = "drag or click to seek / тяните или кликните для перемотки";
    st.track = track;
    st.fill = el("div", "", track);
    st.fill.className = "agvc-fill";
    const rail = el("div", "", track);
    rail.className = "agvc-rail";
    st.fill.style.zIndex = "2";
    st.thumb = el("div", "", track);
    st.thumb.className = "agvc-thumb";
    st.thumb.style.zIndex = "3";
    setTimeline(st, 0);

    // Клавиатура на фокусируемом треке: кадр, секунда, края.
    // Keyboard on the focusable track: frame, second, edges.
    track.addEventListener("keydown", (e) => {
        if (!st.master || !st.master.duration) return;
        const dur = st.master.duration;
        const fps = st.meta && st.meta.fps ? st.meta.fps : 24;
        const cur = st.master.currentTime;
        let t = null;
        if (e.key === "ArrowLeft") t = cur - 1 / fps;
        else if (e.key === "ArrowRight") t = cur + 1 / fps;
        else if (e.key === "PageDown") t = cur - 1;
        else if (e.key === "PageUp") t = cur + 1;
        else if (e.key === "Home") t = 0;
        else if (e.key === "End") t = dur;
        if (t === null) return;
        e.preventDefault();
        e.stopPropagation();
        const pos = clamp(t, 0, dur);
        seekAll(st, pos);
        setTimeline(st, pos / dur);
    });

    st.label = el("span", "flex:0 1 auto;min-width:0;font:9px monospace;color:#9ecbdd;" +
        "white-space:nowrap;overflow:hidden;text-overflow:ellipsis;", row);
    st.label.textContent = "0.00 / 0.00s";
    updateToggle(node);
}

function attachPointer(node, st, panel) {
    const isControl = (t) => !!(t && t.closest && t.closest("button,input,select"));
    panel.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.button !== 1) return;
        // Таймлайн ведём сами через document-capture: thumb — обычный div.
        // Drive the timeline ourselves via document-capture: the thumb is a div.
        if (st.track && e.target === st.track) {
            if (!st.key || !st.master || !st.master.duration) return;
            e.preventDefault();
            e.stopPropagation();
            st.seekDrag = true;
            st.track.classList.add("agvc-active");
            safe(() => st.track.focus({ preventScroll: true }), "seek focus");
            drag.st = st;
            drag.kind = "seek";
            drag.x = e.clientX;
            drag.y = e.clientY;
            drag.px = 0;
            drag.py = 0;
            st.pointerId = e.pointerId;
            try {
                panel.setPointerCapture(e.pointerId);
            } catch (err) {
                console.warn("[AGSoft Video Compare] capture skipped:", err);
            }
            applyDragMove(st, e.clientX, e.clientY);
            return;
        }
        if (isControl(e.target)) return;
        if (!st.key) return;
        const r = previewRect(st);
        if (!insideRect(r, e.clientX, e.clientY)) return;
        e.preventDefault();
        e.stopPropagation();
        const x = e.clientX - r.left;
        const lineX = r.width * st.wipe / 100;
        const nearLine = st.mode === "wipe" && Math.abs(x - lineX) <= 14;
        const zoomed = st.zoom > 1.001;
        let kind = "pan";
        if (e.button === 0 && (nearLine || (st.mode === "wipe" && (!zoomed || e.shiftKey)))) kind = "wipe";
        drag.st = st;
        drag.kind = kind;
        drag.x = e.clientX;
        drag.y = e.clientY;
        drag.px = st.panX;
        drag.py = st.panY;
        st.pointerId = e.pointerId;
        try {
            panel.setPointerCapture(e.pointerId);
        } catch (err) {
            console.warn("[AGSoft Video Compare] capture skipped:", err);
        }
        if (kind === "wipe") applyDragMove(st, e.clientX, e.clientY);
    });
    panel.addEventListener("dblclick", (e) => {
        if (isControl(e.target)) return;
        if (!insideRect(previewRect(st), e.clientX, e.clientY)) return;
        e.stopPropagation();
        st.zoom = 1;
        st.panX = 0;
        st.panY = 0;
        applyTransform(st);
        persistView(st);
    });
}

function createPanel(node) {
    const st = node.__ag;
    const panel = el("div", "display:flex;flex-direction:column;gap:" + GAP + "px;width:100%;" +
        "height:100%;min-height:" + MIN_PANEL_H + "px;box-sizing:border-box;touch-action:none;");
    panel.addEventListener("pointerdown", (e) => e.stopPropagation());
    const preview = el("div", "position:relative;flex:1 1 auto;min-height:0;width:100%;" +
        "box-sizing:border-box;overflow:hidden;border-radius:8px;background:#000;" +
        "pointer-events:none;touch-action:none;", panel);
    buildControls(node, st, panel);
    const widget = node.addDOMWidget("agsoft_panel", "agsoft_panel", panel, {
        serialize: false,
        hideOnZoom: false,
        getHeight: () => (st.vueMode ? MIN_PANEL_H : panelHeight(node)),
        getMinHeight: () => MIN_PANEL_H,
        getValue: () => "",
        setValue: () => {},
    });
    widget.serialize = false;
    widget.computeSize = (width) => [width, st.vueMode ? MIN_PANEL_H : panelHeight(node)];
    st.panelEl = panel;
    st.previewEl = preview;
    st.panelWidget = widget;
    attachPointer(node, st, panel);
    livePanels.add(st);
}

//------------------------------------------------------------------------------
// Метаданные / metadata
//------------------------------------------------------------------------------
async function refreshMeta(node) {
    const st = node.__ag;
    if (!st || st.fetching) return;
    st.fetching = true;
    try {
        const resp = await fetch(metaUrl(node));
        const meta = await resp.json();
        st.fetching = false;
        const key = meta && meta.key ? meta.key : null;
        st.meta = meta || {};
        if (key !== st.key) {
            st.key = key;
            render(node);
        }
    } catch (e) {
        st.fetching = false;
        console.warn("[AGSoft Video Compare] meta refresh skipped:", e);
    }
}

//------------------------------------------------------------------------------
// Хуки ноды / node hooks
//------------------------------------------------------------------------------
function hookWidgets(node) {
    for (const name of ["view_mode", "wipe_position"]) {
        const wd = findWidget(node, name);
        if (!wd || wd.__agHooked) continue;
        wd.__agHooked = true;
        const prev = wd.callback;
        const oc = prev ? (v) => prev.call(wd, v) : null;
        wd.callback = (v) => {
            if (oc) oc(v);
            safe(() => {
                const st = node.__ag;
                if (name === "wipe_position") {
                    st.wipe = num(v, 50);
                    setWipe(st);
                } else {
                    render(node);
                }
            }, "widget callback");
        };
    }
}

function hookNode(node) {
    const st = node.__ag;
    st.baseComputeSize = node.computeSize;
    node.computeSize = function (out) {
        const base = baseSize(node);
        const width = Math.max(base[0], MIN_NODE_WIDTH);
        if (st.vueMode) return [width, base[1] + MIN_PANEL_H];
        return [width, base[1] + MIN_PANEL_H + BOTTOM_GAP];
    };
    const baseDraw = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (baseDraw) baseDraw.apply(this, arguments);
        st.canvasAt = Date.now();
    };
    const baseResize = node.onResize;
    node.onResize = function (size) {
        if (baseResize) baseResize.apply(this, arguments);
        const height = num(size && size[1], num(node.size[1], 0));
        const base = baseSize(node)[1];
        if (st.vueMode) {
            st.lastHeight = height;
        } else {
            st.panelH = Math.max(MIN_PANEL_H, height - base - BOTTOM_GAP);
            st.lastHeight = height;
        }
        persistUserSize(node);
        syncPreviewBox(node);
    };
    const baseConfigure = node.onConfigure;
    node.onConfigure = function (info) {
        if (baseConfigure) baseConfigure.apply(this, arguments);
        node.properties = node.properties || {};
        st.collapsed = node.properties.agsoft_collapsed === true;
        safe(() => applyVisibility(this), "configure visibility");
        safe(() => updateToggle(this), "configure toggle");
        safe(() => refreshMeta(this), "configure meta");
        safe(() => scheduleRestore(this), "configure restore");
    };
    const baseRemoved = node.onRemoved;
    node.onRemoved = function () {
        if (baseRemoved) baseRemoved.apply(this, arguments);
        safe(() => {
            if (drag.st === st) drag.st = null;
            livePanels.delete(st);
            if (st.poll) clearInterval(st.poll);
            for (const t of st.restoreTimers) clearTimeout(t);
            if (st.controller) unwatchMode(st.controller);
            window.removeEventListener("keydown", st.onKeyDown);
            window.removeEventListener("keyup", st.onKeyUp);
            stopStreams(st);
        }, "cleanup");
    };
}

function attach(node) {
    if (node.__ag) return;
    bindGlobal();
    node.properties = node.properties || {};
    const savedPanel = num(node.properties.agsoft_panel_h, 0);
    node.__ag = {
        node: node, panelEl: null, previewEl: null, panelWidget: null, toggleBtn: null,
        vids: [], vA: null, vB: null, layerA: null, master: null, handle: null,
        key: null, meta: {}, mode: "wipe", wipe: 50, zoom: 1, panX: 0, panY: 0,
        peek: false, hover: false, track: null, fill: null, thumb: null, seekPos: 0,
        seekDrag: false, label: null, labelLock: 0,
        fetching: false, poll: null, vueMode: false, ready: false, canvasAt: Date.now(),
        collapsed: node.properties.agsoft_collapsed === true,
        panelH: savedPanel > 0 ? savedPanel : PANEL_DEFAULT_H,
        lastHeight: num(node.size && node.size[1], 0),
        baseComputeSize: null, controller: null, restoreTimers: [], pointerId: undefined,
    };
    const st = node.__ag;
    safe(() => createPanel(node), "panel");
    safe(() => hookWidgets(node), "widget hooks");
    safe(() => hookNode(node), "node hooks");
    safe(() => applyVisibility(node), "visibility");
    safe(() => render(node), "render");
    safe(() => refreshMeta(node), "meta");
    safe(() => scheduleRestore(node), "restore");
    st.poll = setInterval(() => {
        if (!node.graph) {
            clearInterval(st.poll);
            return;
        }
        safe(() => refreshMeta(node), "poll meta");
    }, POLL_MS);
    st.onKeyDown = (e) => {
        if (e.code !== "Space" || !st.hover || e.repeat || !st.key || st.mode !== "wipe") return;
        e.preventDefault();
        st.peek = true;
        setWipe(st);
    };
    st.onKeyUp = (e) => {
        if (e.code !== "Space" || !st.peek) return;
        st.peek = false;
        setWipe(st);
    };
    window.addEventListener("keydown", st.onKeyDown);
    window.addEventListener("keyup", st.onKeyUp);
    st.controller = {
        check(now) {
            const setting = vueNodesSetting();
            const inVueDom = !!(st.panelEl &&
                st.panelEl.closest("[data-testid], .lg-node, .graph-node, [class*='node']"));
            const vue = setting !== null ? setting : (inVueDom || (now - st.canvasAt) > VUE_SILENCE_MS);
            safe(() => setVueMode(node, vue), "mode");
            if (st.vueMode) safe(() => syncPreviewBox(node), "tick sync box");
            safe(() => applyVisibility(node), "tick visibility");
        },
    };
    watchMode(st.controller);
}

app.registerExtension({
    name: "AGSoft.VideoCompare",
    setup() {
        bindGlobal();
        api.addEventListener("executed", (e) => {
            safe(() => {
                const id = e.detail ? e.detail.node : null;
                if (id === null || id === undefined) return;
                const n = app.graph && app.graph.getNodeById ? app.graph.getNodeById(Number(id)) : null;
                if (n && n.__ag) refreshMeta(n);
            }, "executed");
        });
        api.addEventListener("execution_success", () => {
            safe(() => {
                const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
                for (const n of nodes) {
                    if (n && n.__ag) refreshMeta(n);
                }
            }, "execution_success");
        });
        // Единый rAF-цикл синхронизации для всех нод / single rAF sync loop for all nodes
        const tick = () => {
            safe(() => {
                const nodes = app.graph && app.graph._nodes ? app.graph._nodes : [];
                for (const n of nodes) {
                    if (n && n.__ag && n.__ag.master) syncFollowers(n.__ag);
                }
            }, "sync tick");
            requestAnimationFrame(tick);
        };
        requestAnimationFrame(tick);
    },
    async nodeCreated(node) {
        if (node.comfyClass !== NODE_CLASS) return;
        if (typeof node.addDOMWidget !== "function") return;
        safe(() => attach(node), "attach");
    },
});
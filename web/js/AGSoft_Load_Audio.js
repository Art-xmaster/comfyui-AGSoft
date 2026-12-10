/*
==============================================================================
AGSoft_Load_Audio.js
==============================================================================
Нода / Node: 🔊AGSoft Load Audio
Версия / Version: v12.10
Автор / Author: AGSoft
Дата / Date: 10.12.2026
------------------------------------------------------------------------------
Описание / Description:

RU:
 Клиентская часть ноды AGSoftLoadAudio.
 1) Кнопка загрузки, аудиоплеер и инфострока объединены в ОДИН DOM-виджет
    (flex-колонка), благодаря чему элементы не разъезжаются ни в Classic
    LiteGraph, ни в Nodes 2.0 (Vue).
 2) Инфострока отображает формат, длительность, частоту дискретизации и
    количество каналов (а также статус внешнего потока input_audio или
    пути custom_path).
 3) Поддерживается выбор файлов из подпапок директории input/ (subfolder).
 4) Реализован drag&drop аудиофайлов из проводника на всю область ноды
    (canvas + DOM) с подсветкой рамки и защитой от двойного срабатывания.

EN:
 Client part of the AGSoftLoadAudio node.
 1) Upload button, audio player, and info bar live inside a SINGLE DOM widget
    (flex column), preventing layout drift in both Classic LiteGraph and
    Nodes 2.0 (Vue).
 2) The info bar displays format, duration, sample rate, and channel count
    (as well as external input_audio stream or custom_path status).
 3) Supports audio files located inside subfolders of input/ (subfolder).
 4) Implements drag&drop of audio files onto the entire node area
    (canvas + DOM) with border highlight and double-drop protection.
==============================================================================
*/

import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Load Audio] JS extension loaded (unified panel + drag&drop)");

const NODE_ID = "AGSoftLoadAudio";
const AUDIO_EXT = [".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".opus", ".wma", ".aiff", ".amr"];
const MIN_NODE_WIDTH = 280;
const BAR_H = 18;
const PANEL_CLASSIC_H = 94;
const PANEL_VUE_H = 90;
const CLASSIC_BOTTOM_GAP = 10;
const DROP_GUARD_MS = 600;
const INPUT_TYPE = 1;

// ------------------------------------------------------------------------------
// Безопасный вызов с логированием ошибок.
// Safe execution wrapper with error logging.
// ------------------------------------------------------------------------------
function safe(fn, label) {
    try {
        return fn();
    } catch (e) {
        console.warn("[AGSoft Load Audio]", label, e);
        return undefined;
    }
}

// ------------------------------------------------------------------------------
// Проверка, что файл является аудиофайлом.
// Check that the file is actually an audio file.
// ------------------------------------------------------------------------------
function isAudioFile(fileOrName) {
    if (!fileOrName) return false;
    if (typeof fileOrName === "object") {
        if (fileOrName.type && fileOrName.type.startsWith("audio/")) return true;
        fileOrName = fileOrName.name || "";
    }
    const lower = String(fileOrName).toLowerCase();
    return AUDIO_EXT.some((ext) => lower.endsWith(ext));
}

// ------------------------------------------------------------------------------
// Определение активного рендерера: Nodes 2.0 (Vue) или Classic LiteGraph.
// Detect active renderer: Nodes 2.0 (Vue) or Classic LiteGraph.
// ------------------------------------------------------------------------------
function isVueMode(node) {
    try {
        const v = app.ui?.settings?.getSettingValue?.("Comfy.VueNodes.Enabled");
        if (typeof v === "boolean") return v;
    } catch (_) {}
    const el = node?.__ags?.panelEl;
    return !!(el && el.closest("[data-testid], .lg-node, .graph-node, [class*='node']"));
}

// ------------------------------------------------------------------------------
// Разбор относительного пути на подпапку и имя файла (для подпапок input/).
// Split relative path into subfolder and filename (for input/ subfolders).
// ------------------------------------------------------------------------------
function splitSubfolder(relPath) {
    const clean = String(relPath || "").replace(/\\/g, "/").replace(/^\/+/, "");
    const idx = clean.lastIndexOf("/");
    if (idx === -1) return { subfolder: "", filename: clean };
    return { subfolder: clean.slice(0, idx), filename: clean.slice(idx + 1) };
}

// ------------------------------------------------------------------------------
// Форматирование длительности, каналов и текста инфостроки.
// Format duration, channels, and info bar text.
// ------------------------------------------------------------------------------
function formatDuration(sec) {
    const s = Number(sec);
    if (!Number.isFinite(s) || s <= 0) return "0.00s";
    if (s < 60) return s.toFixed(2) + "s";
    const m = Math.floor(s / 60);
    return `${m}:${(s - m * 60).toFixed(1).padStart(4, "0")}`;
}

function getWidgetValue(node, name) {
    return (node.widgets || []).find((x) => x.name === name)?.value;
}

function hasConnectedInput(node, name) {
    const idx = (node.inputs || []).findIndex((x) => x.name === name);
    return idx >= 0 && node.inputs[idx].link != null;
}

function buildInfoText(node) {
    const st = node.__ags;
    if (!st) return "No audio";
    if (hasConnectedInput(node, "input_audio")) return "Input audio stream • external";

    const customPath = String(getWidgetValue(node, "custom_path") || "").trim();
    if (customPath) {
        const name = customPath.split(/[/\\]/).pop() || customPath;
        const ext = name.includes(".") ? name.split(".").pop().toUpperCase() : "FILE";
        return `Custom path • ${ext} • ${name}`;
    }

    const file = String(getWidgetValue(node, "audio") || "").trim();
    if (!file) return "No audio selected";

    const { filename } = splitSubfolder(file);
    const ext = filename.includes(".") ? filename.split(".").pop().toUpperCase() : "AUDIO";
    const meta = st.meta;
    if (!meta) return `${ext} • ${filename}`;

    const parts = [ext];
    if (meta.duration > 0) parts.push(formatDuration(meta.duration));
    if (meta.sampleRate > 0) {
        const khz = (meta.sampleRate / 1000).toFixed(meta.sampleRate % 1000 === 0 ? 0 : 1);
        parts.push(`${khz}kHz`);
    }
    if (meta.channels === 1) parts.push("Mono");
    else if (meta.channels === 2) parts.push("Stereo");
    else if (meta.channels > 2) parts.push(`${meta.channels}ch`);
    return parts.join(" • ");
}

function setBarText(node, text) {
    const el = node.__ags?.barEl;
    if (el && el.textContent !== text) el.textContent = text;
}

// ------------------------------------------------------------------------------
// Пропуск событий указателя сквозь пустые обёртки панели (для pan/zoom).
// Pass pointer events through empty panel wrappers (for canvas pan/zoom).
// ------------------------------------------------------------------------------
function passthrough(node) {
    const st = node.__ags;
    if (!st?.panelEl) return;
    st.panelEl.style.pointerEvents = "none";
    st.barEl.style.pointerEvents = "none";
    st.uploadBtn.style.pointerEvents = "auto";
    st.audioEl.style.pointerEvents = "auto";
    let el = st.panelEl.parentElement;
    let guard = 0;
    while (el && el !== document.body && guard++ < 8) {
        if (el.children.length > 1) break;
        el.style.pointerEvents = "none";
        el = el.parentElement;
    }
}

// ------------------------------------------------------------------------------
// Растяжение панели в Nodes 2.0 (Vue) с прижатием инфостроки к низу.
// Stretch panel in Nodes 2.0 (Vue) pinning the info bar to the bottom.
// ------------------------------------------------------------------------------
function layoutVue(node) {
    const st = node.__ags;
    if (!st?.panelEl?.isConnected) return;
    let el = st.panelEl.parentElement;
    while (el && el !== document.body && el.children.length === 1) {
        Object.assign(el.style, {
            display: "flex", flexDirection: "column", flex: "1 1 auto", height: "100%", minHeight: "0",
        });
        el = el.parentElement;
    }
    if (el && el !== document.body) Object.assign(el.style, { flex: "1 1 auto", minHeight: "0" });
    st.panelEl.style.height = "100%";
    st.panelEl.style.justifyContent = "flex-end";
}

// ------------------------------------------------------------------------------
// Замер базовой высоты нативных виджетов и синхронизация в Classic LiteGraph.
// Measure base native widget height and sync size in Classic LiteGraph.
// ------------------------------------------------------------------------------
function measureBase(node) {
    const st = node.__ags;
    if (!st) return [MIN_NODE_WIDTH, 120];
    const w = st.panelWidget;
    const orig = w ? w.computeSize : null;
    if (w) w.computeSize = () => [0, 0];
    let sz;
    try {
        sz = st.baseComputeSize ? st.baseComputeSize.call(node) : [MIN_NODE_WIDTH, 120];
    } finally {
        if (w) w.computeSize = orig;
    }
    return [Math.max(MIN_NODE_WIDTH, Number(sz?.[0]) || MIN_NODE_WIDTH), Math.ceil(Number(sz?.[1]) || 0)];
}

function syncClassicSize(node, preserveUserSize = true) {
    if (!node?.size || isVueMode(node) || node.flags?.collapsed) return;
    const st = node.__ags;
    if (!st || st.inSync) return;

    const base = measureBase(node);
    const minW = base[0];
    const minH = base[1] + PANEL_CLASSIC_H + CLASSIC_BOTTOM_GAP;
    const curW = Number(node.size[0]) || minW;
    const curH = Number(node.size[1]) || minH;
    const targetW = preserveUserSize ? Math.max(curW, minW) : minW;
    const targetH = preserveUserSize ? Math.max(curH, minH) : minH;

    if (st.panelEl) {
        st.panelEl.style.height = PANEL_CLASSIC_H + "px";
        st.panelEl.style.justifyContent = "flex-start";
    }
    if (Math.abs(curW - targetW) <= 1 && Math.abs(curH - targetH) <= 1) return;

    st.inSync = true;
    try {
        node.setSize([targetW, targetH]);
        node.setDirtyCanvas?.(true, true);
    } finally {
        st.inSync = false;
    }
}

// ------------------------------------------------------------------------------
// Чтение метаданных аудиофайла (длительность, частота, каналы) через WebAudio.
// Probe audio metadata (duration, sample rate, channels) via WebAudio API.
// ------------------------------------------------------------------------------
let audioCtx = null;
async function probeAudioMeta(node, url, reqId) {
    const st = node.__ags;
    if (!st) return;
    try {
        const resp = await fetch(url);
        if (!resp.ok || st.probeId !== reqId) return;
        const buf = await resp.arrayBuffer();
        if (st.probeId !== reqId) return;
        const Ctx = window.AudioContext || window.webkitAudioContext;
        if (!Ctx) return;
        if (!audioCtx) audioCtx = new Ctx();
        const decoded = await audioCtx.decodeAudioData(buf);
        if (st.probeId !== reqId) return;
        st.meta = {
            duration: decoded.duration || 0,
            sampleRate: decoded.sampleRate || 0,
            channels: decoded.numberOfChannels || 0,
        };
        setBarText(node, buildInfoText(node));
    } catch (_) {}
}

function updatePreview(node) {
    const st = node.__ags;
    if (!st) return;

    const file = String(getWidgetValue(node, "audio") || "").trim();
    if (hasConnectedInput(node, "input_audio") || String(getWidgetValue(node, "custom_path") || "").trim() || !file) {
        st.probeId += 1;
        st.meta = null;
        if (st.audioEl.hasAttribute("src")) {
            st.audioEl.removeAttribute("src");
            st.audioEl.load();
        }
        setBarText(node, buildInfoText(node));
        return;
    }

    const { subfolder, filename } = splitSubfolder(file);
    const query = `filename=${encodeURIComponent(filename)}&type=input` +
        (subfolder ? `&subfolder=${encodeURIComponent(subfolder)}` : "") + `&t=${Date.now()}`;
    const url = api.apiURL(`/view?${query}`);

    if (st.lastFile !== file) {
        st.lastFile = file;
        st.meta = null;
        st.audioEl.src = url;
        st.probeId += 1;
        probeAudioMeta(node, url, st.probeId);
    }
    setBarText(node, buildInfoText(node));
}

// ------------------------------------------------------------------------------
// Защита от двойного срабатывания drop (canvas + DOM) и поиск ноды под курсором.
// Double-drop guard (canvas + DOM) and node lookup under cursor.
// ------------------------------------------------------------------------------
let lastDropAt = 0;
function guardDrop() {
    const now = Date.now();
    if (now - lastDropAt < DROP_GUARD_MS) return false;
    lastDropAt = now;
    return true;
}

function getNodeAtEvent(e) {
    const canvas = app.canvas;
    if (!canvas?.graph) return null;
    const pos = canvas.convertEventToCanvasOffset?.(e) || canvas.convertEventToCanvas?.(e);
    if (!pos) return null;
    if (canvas.graph.getNodeOnPos) {
        const hit = canvas.graph.getNodeOnPos(pos[0], pos[1], canvas.graph.nodes);
        if (hit) return hit;
    }
    for (let i = (canvas.graph.nodes?.length || 0) - 1; i >= 0; i--) {
        const n = canvas.graph.nodes[i];
        if (n?.pos && n?.size && pos[0] >= n.pos[0] && pos[0] <= n.pos[0] + n.size[0] &&
            pos[1] >= n.pos[1] && pos[1] <= n.pos[1] + n.size[1]) return n;
    }
    return null;
}

let canvasDropBound = false;
function bindCanvasDrag() {
    if (canvasDropBound) return;
    const canvasEl = app.canvasEl || app.canvas?.canvas;
    if (!canvasEl) return;
    canvasDropBound = true;

    const clearAllDrag = () => {
        for (const n of app.canvas?.graph?.nodes || []) {
            if (n?.comfyClass === NODE_ID && n.__agsoftDrag) {
                n.__agsoftDrag = false;
                n.setDirtyCanvas(true, true);
            }
        }
    };

    canvasEl.addEventListener("dragover", (e) => {
        const n = getNodeAtEvent(e);
        if (n?.comfyClass === NODE_ID) {
            e.preventDefault();
            if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
            if (!n.__agsoftDrag) { n.__agsoftDrag = true; n.setDirtyCanvas(true, true); }
        }
    });
    canvasEl.addEventListener("dragleave", clearAllDrag);
    canvasEl.addEventListener("drop", (e) => {
        const n = getNodeAtEvent(e);
        if (n?.comfyClass === NODE_ID) {
            e.preventDefault();
            if (n.__agsoftDrag) { n.__agsoftDrag = false; n.setDirtyCanvas(true, true); }
            const f = e.dataTransfer?.files?.[0];
            if (f && isAudioFile(f) && n.__agsoftUpload && guardDrop()) n.__agsoftUpload(f);
        }
    });
}

// ------------------------------------------------------------------------------
// Инициализация единой панели ноды AGSoftLoadAudio.
// Initialize unified panel for AGSoftLoadAudio node.
// ------------------------------------------------------------------------------
function setupAudioNode(node) {
    if (!node || node.__ags) return;
    if ((node.comfyClass || node.type || node.constructor?.comfyClass) !== NODE_ID) return;
    const getAudioWidget = () => (node.widgets || []).find((w) => w.name === "audio");

    const panel = document.createElement("div");
    panel.style.cssText = `display:flex;flex-direction:column;justify-content:flex-start;gap:4px;` +
        `width:100%;height:${PANEL_CLASSIC_H}px;min-height:${PANEL_VUE_H}px;` +
        `padding:2px 0 4px 0;box-sizing:border-box;pointer-events:none;`;

    const uploadBtn = document.createElement("button");
    uploadBtn.textContent = "choose file to upload";
    uploadBtn.type = "button";
    uploadBtn.style.cssText = `width:100%;height:24px;min-height:24px;flex:0 0 24px;padding:0 8px;` +
        `cursor:pointer;border-radius:6px;border:1px solid #444;background:#2a2a2a;color:#ddd;` +
        `font-size:11px;line-height:22px;box-sizing:border-box;pointer-events:auto;` +
        `overflow:hidden;white-space:nowrap;text-overflow:ellipsis;`;

    const audioEl = document.createElement("audio");
    audioEl.controls = true;
    audioEl.preload = "metadata";
    audioEl.style.cssText = `width:100%;height:30px;min-height:30px;flex:0 0 30px;` +
        `outline:none;border-radius:6px;pointer-events:auto;`;

    const barEl = document.createElement("div");
    barEl.style.cssText =
        `display:block;width:100%;max-width:100%;height:${BAR_H}px;` +
        `min-height:${BAR_H}px;max-height:${BAR_H}px;line-height:${BAR_H}px;` +
        `flex:0 0 ${BAR_H}px;margin-top:6px;box-sizing:border-box;overflow:hidden;white-space:nowrap;` +
        `text-overflow:ellipsis;text-align:center;pointer-events:none;` +
        `font:600 10px ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;` +
        `border-radius:8px;padding:0 6px;background:#263238;color:#9ecbdd;`;
    barEl.textContent = "No audio selected";

    const fileInput = document.createElement("input");
    fileInput.type = "file";
    fileInput.accept = "audio/*,.wav,.mp3,.ogg,.flac,.m4a,.aac,.opus";
    fileInput.style.display = "none";
    document.body.appendChild(fileInput);

    panel.append(uploadBtn, audioEl, barEl);

    const st = {
        panelEl: panel, uploadBtn, audioEl, barEl, panelWidget: null, fileInput,
        baseComputeSize: node.computeSize, inSync: false, lastFile: null, meta: null, probeId: 0,
    };
    node.__ags = st;

    const panelWidget = node.addDOMWidget("agsoft_audio_panel", "agsoft_audio_panel", panel, {
        serialize: false, hideOnZoom: false,
        getHeight: () => (isVueMode(node) ? PANEL_VUE_H : PANEL_CLASSIC_H),
        getMinHeight: () => PANEL_VUE_H,
        getValue: () => "", setValue: () => {},
    });
    panelWidget.serialize = false;
    panelWidget.computeSize = (w) => [w, isVueMode(node) ? PANEL_VUE_H : PANEL_CLASSIC_H];
    st.panelWidget = panelWidget;

    audioEl.addEventListener("loadedmetadata", () => {
        if (!st.meta && Number.isFinite(audioEl.duration) && audioEl.duration > 0) {
            st.meta = { duration: audioEl.duration, sampleRate: 0, channels: 0 };
            setBarText(node, buildInfoText(node));
        }
    });

    const handleUpload = async (file) => {
        if (!file) return;
        uploadBtn.disabled = true;
        uploadBtn.textContent = "Uploading...";
        try {
            const body = new FormData();
            body.append("image", file, file.name);
            body.append("type", "input");
            body.append("overwrite", "true");
            const resp = await api.fetchApi("/upload/image", { method: "POST", body });
            if (!resp.ok) throw new Error("upload failed: " + resp.status);
            const data = await resp.json();
            const name = data.subfolder ? `${data.subfolder}/${data.name}` : (data.name || file.name);
            const aw = getAudioWidget();
            if (aw) {
                const vals = aw.options?.values || aw.values;
                if (Array.isArray(vals)) {
                    const clean = vals.filter((v) => String(v).trim() !== "");
                    if (!clean.includes(name)) { clean.push(name); clean.sort(); }
                    if (aw.options) aw.options.values = clean;
                }
                aw.value = name;
                aw.callback?.(name);
            }
            st.lastFile = null;
            updatePreview(node);
        } catch (err) {
            console.error("[AGSoft Load Audio] upload error:", err);
            uploadBtn.textContent = "Upload Error! See F12";
        } finally {
            setTimeout(() => { uploadBtn.disabled = false; uploadBtn.textContent = "choose file to upload"; }, 1200);
        }
    };

    node.__agsoftUpload = handleUpload;
    uploadBtn.addEventListener("click", (e) => { e.preventDefault(); fileInput.click(); });
    fileInput.addEventListener("change", () => {
        if (fileInput.files?.[0]) { handleUpload(fileInput.files[0]); fileInput.value = ""; }
    });

    // DOM drag&drop поверх панели / DOM drag&drop over the panel
    for (const el of [panel, audioEl, uploadBtn]) {
        el.addEventListener("dragover", (e) => {
            if (!e.dataTransfer || !Array.from(e.dataTransfer.types || []).includes("Files")) return;
            e.preventDefault();
            e.dataTransfer.dropEffect = "copy";
            node.__agsoftDrag = true;
            node.setDirtyCanvas(true, true);
        });
        el.addEventListener("dragleave", () => { node.__agsoftDrag = false; node.setDirtyCanvas(true, true); });
        el.addEventListener("drop", (e) => {
            node.__agsoftDrag = false;
            node.setDirtyCanvas(true, true);
            e.preventDefault();
            e.stopPropagation();
            const f = e.dataTransfer?.files?.[0];
            if (f && isAudioFile(f) && guardDrop()) handleUpload(f);
        });
    }

    // Подсветка рамки ноды при перетаскивании / Node border highlight while dragging
    const origDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function (ctx) {
        if (origDrawForeground) origDrawForeground.apply(this, arguments);
        if (this.__agsoftDrag && ctx) {
            ctx.save();
            ctx.strokeStyle = "#7fd4ff";
            ctx.lineWidth = 2;
            ctx.setLineDash([6, 4]);
            ctx.strokeRect(1, 1, this.size[0] - 2, this.size[1] - 2);
            ctx.restore();
        }
    };

    const bindCallbacks = () => {
        for (const w of node.widgets || []) {
            if (w === panelWidget || w.__agsHooked) continue;
            w.__agsHooked = true;
            const origCb = w.callback;
            w.callback = function () {
                const r = origCb?.apply(this, arguments);
                safe(() => updatePreview(node), "widget callback");
                return r;
            };
        }
    };
    bindCallbacks();

    node.computeSize = function () {
        const base = measureBase(this);
        return [base[0], base[1] + (isVueMode(this) ? PANEL_VUE_H : PANEL_CLASSIC_H + CLASSIC_BOTTOM_GAP)];
    };

    const origResize = node.onResize;
    node.onResize = function () {
        safe(() => origResize?.apply(this, arguments), "resize");
        isVueMode(this) ? safe(() => layoutVue(this), "vue") : safe(() => syncClassicSize(this, true), "classic");
    };

    const origConn = node.onConnectionsChange;
    node.onConnectionsChange = function (type) {
        safe(() => origConn?.apply(this, arguments), "connections");
        if (type === INPUT_TYPE) safe(() => updatePreview(this), "conn preview");
    };

    const origCfg = node.onConfigure;
    node.onConfigure = function () {
        safe(() => origCfg?.apply(this, arguments), "configure");
        st.lastFile = null;
        safe(() => updatePreview(this), "cfg preview");
        isVueMode(this) ? safe(() => layoutVue(this), "cfg vue") : safe(() => syncClassicSize(this, true), "cfg classic");
    };

    const origRemoved = node.onRemoved;
    node.onRemoved = function () {
        safe(() => origRemoved?.apply(this, arguments), "removed");
        fileInput.remove();
    };

    bindCanvasDrag();
    safe(() => passthrough(node), "passthrough");
    safe(() => updatePreview(node), "initial preview");
    setTimeout(() => {
        safe(() => bindCallbacks(), "deferred callbacks");
        safe(() => updatePreview(node), "deferred preview");
        isVueMode(node) ? safe(() => layoutVue(node), "def vue") : safe(() => syncClassicSize(node, false), "def classic");
        app.graph?.setDirtyCanvas(true);
    }, 50);
}

// ------------------------------------------------------------------------------
// Регистрация расширения в ComfyUI / ComfyUI extension registration.
// ------------------------------------------------------------------------------
app.registerExtension({
    name: "AGSoft.LoadAudio",
    setup() {
        bindCanvasDrag();
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== NODE_ID) return;
        const orig = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = orig?.apply(this, arguments);
            safe(() => setupAudioNode(this), "beforeRegisterNodeDef");
            return r;
        };
    },
    async nodeCreated(node) {
        safe(() => setupAudioNode(node), "nodeCreated");
    },
});

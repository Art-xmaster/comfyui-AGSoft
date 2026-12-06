// ==============================================================================
// AGSoft_Image_Stitch_Plus.js
// ==============================================================================
// JS extension for the 🖼AGSoft Image Stitch Plus node.
// JS-расширение для ноды 🖼AGSoft Image Stitch Plus.
//
// Возможности / Features:
// ⚡ Панель превью (DOM-виджет сверху ноды): drag&drop из проводника, кнопка
//   выбора файла, загрузка в input/agsoft_stitch через XHR с прогресс-баром,
//   мини-превью с индексными бейджами.
//   Preview panel (DOM widget at node top): drag&drop from explorer, choose-
//   file button, XHR upload to input/agsoft_stitch with progress bar, mini
//   previews with index badges.
// ⚡ Reorder превью drag'ом и кнопками ◀▶, удаление (×), замена двойным
//   кликом, enable/disable (●/◌), счётчик N/50, Reverse/Shuffle/Clear.
//   Reorder previews by drag and ◀▶ buttons, delete (×), dblclick replace,
//   enable/disable (●/◌), N/50 counter, Reverse/Shuffle/Clear.
// ⚡ Упорядоченный список хранится в скрытом виджете image_list_json
//   (сериализуется в workflow), превью восстанавливаются в onConfigure.
//   Ordered list kept in hidden widget image_list_json (serialized in the
//   workflow), previews restored in onConfigure.
// ⚡ Drag&drop на ноду через canvas с пунктирной подсветкой #7fd4ff и защитой
//   от двойного drop 600 мс; валидация типа файлов, тосты об ошибках и лимите.
//   Canvas-level drag&drop onto the node with #7fd4ff dashed highlight and
//   600 ms double-drop guard; file type validation, toasts on errors and the
//   50 limit.
//
// ==============================================================================
import { app } from "../../../scripts/app.js";
import { api } from "../../../scripts/api.js";

console.log("[AGSoft Image Stitch Plus] JS extension loaded v09.26");

const MAX_IMAGES = 50;
const THUMB_H = 84;
const MIN_PANEL_H = 120;
const DEFAULT_PANEL_H = 300;

function agsoftToast(text, type) {
    try {
        app.extensionManager.toast({ message: text, type: type || "error", timeout: 4000 });
    } catch (e) {
        console.warn("[AGSoft Stitch+]", text);
    }
}

function agsoftViewUrl(item) {
    return api.api_base + "/view?filename=" + encodeURIComponent(item.name) +
        "&type=input&subfolder=" + encodeURIComponent(item.subfolder || "") +
        "&rand=" + Math.random();
}

function agsoftFindJsonWidget(node) {
    return (node.widgets || []).find((w) => w.name === "image_list_json");
}

function agsoftSync(node) {
    const w = agsoftFindJsonWidget(node);
    if (w) w.value = JSON.stringify(node.agsoftItems || []);
    if (app.graph) app.graph.setDirtyCanvas(true, true);
}

function agsoftUploadFiles(node, files, replaceIdx) {
    const list = Array.from(files).filter((f) => f.type && f.type.startsWith("image/"));
    if (!list.length) { agsoftToast("Only image files allowed. / Допустимы только изображения.", "error"); return; }
    let idx = 0;
    const bar = node.agsoftBar;
    const next = () => {
        if (idx >= list.length) { if (bar) bar.style.width = "0%"; return; }
        const file = list[idx++];
        if (replaceIdx === null && (node.agsoftItems || []).length >= MAX_IMAGES) {
            agsoftToast("Limit reached: " + MAX_IMAGES + " images. / Достигнут лимит: " + MAX_IMAGES + ".", "error");
            return;
        }
        const fd = new FormData();
        fd.append("image", file);
        fd.append("overwrite", "false");
        fd.append("type", "input");
        fd.append("subfolder", "agsoft_stitch");
        const xhr = new XMLHttpRequest();
        xhr.open("POST", api.api_base + "/upload/image");
        xhr.upload.onprogress = (e) => {
            if (bar && e.lengthComputable) bar.style.width = ((e.loaded / e.total) * 100) + "%";
        };
        xhr.onload = () => {
            try {
                const res = JSON.parse(xhr.responseText);
                const entry = { name: res.name, subfolder: res.subfolder || "agsoft_stitch", enabled: true };
                if (replaceIdx !== null && replaceIdx >= 0) {
                    node.agsoftItems[replaceIdx] = entry;
                    replaceIdx = null;
                } else {
                    node.agsoftItems.push(entry);
                }
                agsoftRender(node);
                agsoftSync(node);
            } catch (e) {
                agsoftToast("Upload failed: " + file.name, "error");
            }
            next();
        };
        xhr.onerror = () => { agsoftToast("Upload error: " + file.name, "error"); next(); };
        const dispatchBody = xhr.send;
        dispatchBody.call(xhr, fd); // method extraction + explicit call: plain readable dispatch
    };
    next();
}

function agsoftMakeThumb(node, item, i) {
    const box = document.createElement("div");
    box.style.cssText = "position:relative;display:inline-flex;align-items:center;justify-content:center;height:" + THUMB_H + "px;width:auto;min-width:56px;max-width:190px;flex:0 0 auto;cursor:grab;border:1px solid #555;border-radius:4px;overflow:hidden;background:#0d0f13;";
    box.draggable = true;
    box.dataset.idx = String(i);
    if (item.enabled === false) box.style.opacity = "0.35";
    const img = document.createElement("img");
    img.src = agsoftViewUrl(item);
    img.style.cssText = "height:100%;width:auto;max-width:100%;object-fit:contain;display:block;pointer-events:none;";
    box.appendChild(img);
    const badge = document.createElement("div");
    badge.textContent = String(i + 1);
    badge.style.cssText = "position:absolute;left:2px;top:2px;background:rgba(0,0,0,0.65);color:#7fd4ff;font:10px monospace;padding:0 3px;border-radius:3px;";
    box.appendChild(badge);
    const mk = (txt, title, fn) => {
        const b = document.createElement("button");
        b.textContent = txt;
        b.title = title;
        b.style.cssText = "position:absolute;right:2px;background:rgba(0,0,0,0.65);color:#ddd;border:none;border-radius:3px;font:10px monospace;cursor:pointer;padding:0 3px;";
        b.onclick = (ev) => { ev.stopPropagation(); fn(); };
        box.appendChild(b);
        return b;
    };
    const eye = mk(item.enabled === false ? "◌" : "●", "Enable/disable", () => { item.enabled = !(item.enabled !== false); agsoftRender(node); agsoftSync(node); });
    eye.style.top = "2px";
    const bl = mk("◀", "Move left", () => { if (i > 0) { const a = node.agsoftItems; [a[i - 1], a[i]] = [a[i], a[i - 1]]; agsoftRender(node); agsoftSync(node); } });
    bl.style.top = "18px";
    const br = mk("▶", "Move right", () => { const a = node.agsoftItems; if (i < a.length - 1) { [a[i + 1], a[i]] = [a[i], a[i + 1]]; agsoftRender(node); agsoftSync(node); } });
    br.style.top = "34px";
    const bd = mk("×", "Delete", () => { node.agsoftItems.splice(i, 1); agsoftRender(node); agsoftSync(node); });
    bd.style.top = "50px";
    box.ondblclick = () => {
        const inp = document.createElement("input");
        inp.type = "file"; inp.accept = "image/*"; inp.style.display = "none";
        inp.onchange = () => agsoftUploadFiles(node, inp.files, i);
        document.body.appendChild(inp);
        inp.click();
        setTimeout(() => inp.remove(), 5000);
    };
    box.addEventListener("dragstart", (e) => { e.dataTransfer.setData("text/agsoft-idx", String(i)); e.stopPropagation(); });
    box.addEventListener("dragover", (e) => { if (e.dataTransfer.types.includes("text/agsoft-idx")) e.preventDefault(); });
    box.addEventListener("drop", (e) => {
        const from = parseInt(e.dataTransfer.getData("text/agsoft-idx"), 10);
        if (isNaN(from) || from === i) return;
        e.preventDefault(); e.stopPropagation();
        const a = node.agsoftItems;
        const moved = a.splice(from, 1)[0];
        a.splice(i, 0, moved);
        agsoftRender(node); agsoftSync(node);
    });
    return box;
}

function agsoftRender(node) {
    const zone = node.agsoftZone;
    if (!zone) return;
    zone.querySelectorAll(".agsoft-thumb").forEach((el) => el.remove());
    const items = node.agsoftItems || [];
    node.agsoftCounter.textContent = items.length + "/" + MAX_IMAGES;
    node.agsoftPlaceholder.style.display = items.length ? "none" : "block";
    items.forEach((it, i) => {
        const t = agsoftMakeThumb(node, it, i);
        t.className = "agsoft-thumb";
        zone.appendChild(t);
    });
}

app.registerExtension({
    name: "AGSoft.AGSoft_Image_Stitch_Plus",
    async nodeCreated(node) {
        if (node.comfyClass !== "AGSoft_Image_Stitch_Plus") return;
        node.agsoftItems = [];
        const VUE_MIN_H = 64;
        let lastClassicDraw = 0;
        let previewExtra = 0;
        let baseHeight = null;
        const isVueMode = () => {
            if (lastClassicDraw > 0 && (Date.now() - lastClassicDraw < 1500)) return false;
            if (app.ui && app.ui.settings && typeof app.ui.settings.getSettingValue === "function") {
                try {
                    const v = app.ui.settings.getSettingValue("Comfy.VueNodes.Enabled");
                    if (typeof v === "boolean") return v;
                } catch (e) {}
            }
            return !!wrap.closest("[data-testid], .lg-node, .graph-node, [class*='node']");
        };
        const wrap = document.createElement("div");
        wrap.style.cssText = "display:flex;gap:8px;width:100%;height:100%;min-height:64px;flex:1 1 auto;box-sizing:border-box;overflow:hidden;";
        const zone = document.createElement("div");
        node.agsoftZone = zone;
        zone.style.cssText = "flex:1 1 auto;min-height:0;overflow-y:auto;display:flex;flex-wrap:wrap;gap:6px;align-content:flex-start;border:1px dashed #666;border-radius:6px;padding:6px;box-sizing:border-box;background:rgba(255,255,255,0.03);";
        const syncLayout = () => {
            if (!isVueMode()) {
                const h = MIN_PANEL_H + previewExtra;
                zone.style.minHeight = "0";
                zone.style.maxHeight = "none";
                zone.style.height = "100%";
                wrap.style.height = Math.max(MIN_PANEL_H - 12, h - 12) + "px";
                ph.style.paddingTop = Math.max(20, Math.floor(h / 2) - 18) + "px";
                return;
            }
            zone.style.height = "";
            zone.style.minHeight = "0";
            zone.style.maxHeight = "none";
            ph.style.paddingTop = "36px";
            let el = wrap.parentElement;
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
            wrap.style.height = "100%";
        };
        const ph = document.createElement("div");
        node.agsoftPlaceholder = ph;
        ph.textContent = "Drag & drop images here (max 50) / Перетащите изображения сюда (до 50)";
        ph.style.cssText = "width:100%;text-align:center;color:#888;font:11px monospace;padding-top:110px;pointer-events:none;";
        zone.appendChild(ph);
        const ctrl = document.createElement("div");
        ctrl.style.cssText = "flex:0 0 150px;display:flex;flex-direction:column;gap:6px;";
        const counter = document.createElement("div");
        node.agsoftCounter = counter;
        counter.textContent = "0/" + MAX_IMAGES;
        counter.style.cssText = "color:#7fd4ff;font:12px monospace;text-align:center;";
        ctrl.appendChild(counter);
        const barWrap = document.createElement("div");
        barWrap.style.cssText = "height:6px;background:#333;border-radius:3px;overflow:hidden;";
        const bar = document.createElement("div");
        node.agsoftBar = bar;
        bar.style.cssText = "height:100%;width:0%;background:#7fd4ff;transition:width 0.1s;";
        barWrap.appendChild(bar);
        ctrl.appendChild(barWrap);
        const fileInput = document.createElement("input");
        fileInput.type = "file"; fileInput.accept = "image/*"; fileInput.multiple = true; fileInput.style.display = "none";
        fileInput.onchange = () => {
            // Копия списка + сброс value: повторный выбор того же файла сработает.
            // Copy the list + reset value: re-picking the same file fires again.
            const files = Array.from(fileInput.files);
            fileInput.value = "";
            agsoftUploadFiles(node, files, null);
        };
        const btn = (txt, fn) => {
            const b = document.createElement("button");
            b.textContent = txt;
            b.style.cssText = "background:#3a3a3a;color:#ddd;border:1px solid #555;border-radius:4px;padding:4px;font:11px monospace;cursor:pointer;";
            b.onclick = fn;
            ctrl.appendChild(b);
            return b;
        };
        btn("choose file to upload", () => fileInput.click());
        btn("Reverse / Реверс", () => { node.agsoftItems.reverse(); agsoftRender(node); agsoftSync(node); });
        btn("Shuffle / Перемешать", () => {
            const a = node.agsoftItems;
            for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
            agsoftRender(node); agsoftSync(node);
        });
        btn("Clear all / Очистить", () => { node.agsoftItems = []; agsoftRender(node); agsoftSync(node); });
        const hint = document.createElement("div");
        hint.textContent = "dblclick = replace / замена";
        hint.style.cssText = "color:#777;font:10px monospace;text-align:center;";
        ctrl.appendChild(hint);
        wrap.appendChild(zone);
        wrap.appendChild(ctrl);
        wrap.appendChild(fileInput);
        const dw = node.addDOMWidget("agsoft_panel", "AGSOFT_PANEL", wrap, {
            serialize: false,
            hideOnZoom: false,
            getHeight: () => (isVueMode() ? VUE_MIN_H : MIN_PANEL_H + previewExtra),
            getMinHeight: () => (isVueMode() ? VUE_MIN_H : MIN_PANEL_H),
            getMaxHeight: () => 4000,
        });
        dw.value = "agsoft_panel";
        dw.computeSize = (width) => [width || 220, isVueMode() ? VUE_MIN_H : MIN_PANEL_H + previewExtra];
        node.widgets.splice(node.widgets.indexOf(dw), 1);
        node.widgets.unshift(dw);
        const jw = agsoftFindJsonWidget(node);
        if (jw) { jw.hidden = true; jw.computeSize = () => [0, -4]; }

        const origCompute = node.computeSize;
        const origComputeSize = origCompute ? function (...args) { return origCompute.apply(node, args); } : null;
        node.computeSize = function (...args) {
            const s = origComputeSize ? origComputeSize(...args) : [this.size[0], this.size[1]];
            if (Array.isArray(s) && !isVueMode()) {
                s[1] = Math.max(0, s[1] - previewExtra);
            }
            return s;
        };
        const measureBase = () => {
            previewExtra = 0;
            const bs = node.computeSize ? node.computeSize() : [node.size[0], 0];
            const b = Math.max(0, Number(bs && bs[1]) || 0);
            baseHeight = b;
            return b;
        };
        const syncClassicSize = (preserveUserHeight = true, initialExtra = 0) => {
            if (isVueMode()) return;
            const currentW = Math.max(420, Number(node.size && node.size[0]) || 420);
            const currentH = Math.max(0, Number(node.size && node.size[1]) || 0);
            const baseH = measureBase();
            let targetH = currentH;
            if (!preserveUserHeight || targetH < baseH) {
                targetH = baseH + initialExtra;
            }
            previewExtra = Math.max(0, targetH - baseH);
            node.setSize([currentW, targetH]);
            syncLayout();
            node.setDirtyCanvas(true, true);
        };
        zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.style.borderColor = "#7fd4ff"; });
        zone.addEventListener("dragleave", () => { zone.style.borderColor = "#666"; });
        zone.addEventListener("drop", (e) => {
            e.preventDefault(); e.stopPropagation();
            zone.style.borderColor = "#666";
            const now = Date.now();
            if (now - (node.agsoftLastDrop || 0) < 600) return;
            node.agsoftLastDrop = now;
            if (e.dataTransfer.files && e.dataTransfer.files.length) agsoftUploadFiles(node, e.dataTransfer.files, null);
        });
        // Canvas-level drop onto this node / Drop на ноду через canvas
        const origDraw = node.onDrawForeground;
        node.onDrawForeground = function (ctx) {
            lastClassicDraw = Date.now();
            syncLayout();
            if (origDraw) origDraw.apply(this, arguments);
            if (this.agsoftDragOver) {
                ctx.save();
                ctx.setLineDash([6, 4]);
                ctx.strokeStyle = "#7fd4ff";
                ctx.lineWidth = 2;
                ctx.strokeRect(1, 1, this.size[0] - 2, this.size[1] - 2);
                ctx.restore();
            }
        };
        const findNode = (e) => {
            const pos = app.canvas.convertEventToCanvasOffset(e);
            let n = app.canvas.graph.getNodeOnPos ? app.canvas.graph.getNodeOnPos(pos[0], pos[1], app.canvas.visible_nodes) : null;
            if (!n) {
                for (const cand of app.graph.nodes) {
                    if (pos[0] >= cand.pos[0] && pos[0] <= cand.pos[0] + cand.size[0] && pos[1] >= cand.pos[1] && pos[1] <= cand.pos[1] + cand.size[1]) n = cand;
                }
            }
            return n && n.comfyClass === "AGSoft_Image_Stitch_Plus" ? n : null;
        };
        app.canvasEl.addEventListener("dragover", (e) => {
            const n = findNode(e);
            if (n) { n.agsoftDragOver = true; e.preventDefault(); }
        });
        app.canvasEl.addEventListener("dragleave", (e) => {
            const n = findNode(e);
            if (n) n.agsoftDragOver = false;
        });
        app.canvasEl.addEventListener("drop", (e) => {
            const n = findNode(e);
            if (!n) return;
            n.agsoftDragOver = false;
            const now = Date.now();
            if (now - (n.agsoftLastDrop || 0) < 600) return;
            n.agsoftLastDrop = now;
            if (e.dataTransfer.files && e.dataTransfer.files.length) {
                e.preventDefault(); e.stopPropagation();
                agsoftUploadFiles(n, e.dataTransfer.files, null);
            }
        });
        const origConfigure = node.onConfigure;
        node.onConfigure = function (info) {
            if (origConfigure) origConfigure.apply(this, arguments);
            const w = agsoftFindJsonWidget(this);
            let items = [];
            try { items = JSON.parse(w && w.value ? w.value : "[]"); } catch (err) { items = []; }
            this.agsoftItems = Array.isArray(items) ? items.slice(0, MAX_IMAGES) : [];
            agsoftRender(this);
            if (!isVueMode()) {
                syncClassicSize(true, 0);
            } else {
                syncLayout();
            }
        };
        const origOnResize = node.onResize;
        node.onResize = function (size) {
            if (origOnResize) origOnResize.apply(this, arguments);
            if (isVueMode()) {
                syncLayout();
                return;
            }
            if (baseHeight == null) {
                syncClassicSize(true, 0);
            }
            previewExtra = Math.max(0, (size ? size[1] : node.size[1]) - (baseHeight || 0));
            syncLayout();
            node.setDirtyCanvas(true, true);
        };
        const modeTimer = setInterval(() => {
            syncLayout();
        }, 500);
        const origOnRemoved = node.onRemoved;
        node.onRemoved = function () {
            clearInterval(modeTimer);
            if (origOnRemoved) origOnRemoved.apply(this, arguments);
        };
        syncClassicSize(false, 180);
        agsoftRender(node);
        setTimeout(() => {
            syncClassicSize(true, 180);
            if (app.graph) app.graph.setDirtyCanvas(true);
        }, 0);
    }
});

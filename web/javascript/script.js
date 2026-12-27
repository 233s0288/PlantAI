const API = "";
const MAX_BYTES = 5 * 1024 * 1024;

let token = sessionStorage.getItem("plantai_token") || "";
let currentUser = sessionStorage.getItem("plantai_user") || "";
let activeConversationId = null;
let allConversations = [];
let localHistory = [];
let streamController = null;
let previewObjectUrl = null;
let isSendingChat = false;
let isDiagnosing = false;
let cropMode = "auto"; // "auto" | "manual"
let selectedCrop = "auto";

const CROP_LABELS = {
    chile: "Chile",
    tomate: "Tomate",
    jitomate: "Tomate",
    auto: "Detectar auto",
};

function inferCropFromText(text = "") {
    const ref = String(text || "").trim().toLowerCase();
    if (!ref) return "";
    if (ref.startsWith("chile_")) return "chile";
    if (
        ref.startsWith("tomate_") ||
        ref.includes("colletotrichum") ||
        ref.includes("tizon") ||
        ref.includes("fusarium") ||
        ref.includes("medula")
    ) {
        return "tomate";
    }
    return "";
}

function normalizeCrop(value, intent = "", { allowAuto = true } = {}) {
    const raw = String(value || "").trim().toLowerCase();
    if (raw === "jitomate") return "tomate";
    if (raw === "chile" || raw === "tomate") return raw;
    if (raw === "auto") return allowAuto ? "auto" : "";

    const inferred = inferCropFromText(intent);
    if (inferred) return inferred;

    return allowAuto ? "auto" : "";
}

function formatCropLabel(crop, intent = "") {
    const key = normalizeCrop(crop, intent, { allowAuto: true });
    return CROP_LABELS[key] || (key.charAt(0).toUpperCase() + key.slice(1));
}

function formatDiagnosisLabel(label) {
    return String(label || "-").replace(/_/g, " ").trim();
}

function setSelectedCrop(crop, intent = "", { allowAuto = true, mode = null } = {}) {
    const nextCrop = normalizeCrop(crop, intent, { allowAuto });
    if (!nextCrop) return;
    selectedCrop = nextCrop;
    if (mode === "auto" || mode === "manual") {
        cropMode = mode;
    } else if (nextCrop === "auto") {
        cropMode = "auto";
    }
    document.querySelectorAll(".crop-btn").forEach((b) => {
        b.classList.toggle("active", b.dataset.crop === nextCrop);
    });
}

function getOutboundCrop() {
    if (cropMode === "auto") return "auto";
    return selectedCrop === "auto" ? "auto" : selectedCrop;
}

document.querySelectorAll(".crop-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
        const clicked = btn.dataset.crop || "auto";
        const mode = clicked === "auto" ? "auto" : "manual";
        setSelectedCrop(clicked, "", { allowAuto: true, mode });
        if (!activeConversationId) {
            const chatMeta = document.getElementById("chatMeta");
            if (chatMeta) chatMeta.textContent = `Hilo nuevo · Cultivo: ${formatCropLabel(selectedCrop)}`;
        }
    });
});

const authCard = document.getElementById("authCard");
const appSection = document.getElementById("appSection");
const userBadge = document.getElementById("userBadge");
const logoutBtn = document.getElementById("logoutBtn");
const chatThread = document.getElementById("chatThread");
const chatStatus = document.getElementById("chatStatus");
const stopChatBtn = document.getElementById("stopChatBtn");
const sendChatBtn = document.getElementById("sendChatBtn");
const diagSubmitBtn = document.querySelector("#diagnoseForm button[type='submit']");
const conversationList = document.getElementById("conversationList");
const searchConvInput = document.getElementById("searchConvInput");
const activeTitle = document.getElementById("activeTitle");
const renameActiveBtn = document.getElementById("renameActiveBtn");
const deleteActiveBtn = document.getElementById("deleteActiveBtn");

function authHeaders() {
    return token ? { Authorization: `Bearer ${token}` } : {};
}

function escapeHtml(text) {
    return String(text || "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
}

function truncateText(text, maxLen = 170) {
    const clean = String(text || "").replace(/\s+/g, " ").trim();
    if (clean.length <= maxLen) return clean;
    return `${clean.slice(0, maxLen - 1).trim()}…`;
}

async function safeJson(res) {
    const text = await res.text();
    if (!text) return {};
    try {
        return JSON.parse(text);
    } catch {
        return { detail: text };
    }
}

function splitMarkdownRow(line) {
    return line
        .trim()
        .replace(/^\|/, "")
        .replace(/\|$/, "")
        .split("|")
        .map((cell) => cell.trim());
}

function isMarkdownTableSeparator(line) {
    const cells = splitMarkdownRow(line);
    return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function formatInlineMarkdown(text) {
    return escapeHtml(text)
        .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
        .replace(/\*(.+?)\*/g, "<em>$1</em>")
        .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function renderMarkdownLite(mdText) {
    const blocks = String(mdText || "").split(/```([\s\S]*?)```/g);
    let html = "";

    for (let i = 0; i < blocks.length; i += 1) {
        if (i % 2 === 1) {
            html += `<pre><code>${escapeHtml(blocks[i].trim())}</code></pre>`;
            continue;
        }

        const lines = blocks[i].split("\n");
        let listType = null;
        let inQuote = false;
        let idx = 0;

        const closeBlocks = () => {
            if (listType) {
                html += `</${listType}>`;
                listType = null;
            }
            if (inQuote) {
                html += "</blockquote>";
                inQuote = false;
            }
        };

        while (idx < lines.length) {
            const line = lines[idx].trim();

            if (!line) {
                closeBlocks();
                idx += 1;
                continue;
            }

            if (
                idx + 1 < lines.length &&
                line.includes("|") &&
                isMarkdownTableSeparator(lines[idx + 1])
            ) {
                closeBlocks();
                const headers = splitMarkdownRow(line);
                const rows = [];
                idx += 2;
                while (idx < lines.length && lines[idx].trim().includes("|")) {
                    rows.push(splitMarkdownRow(lines[idx]));
                    idx += 1;
                }
                html += '<div class="table-wrap"><table><thead><tr>';
                headers.forEach((h) => {
                    html += `<th>${formatInlineMarkdown(h)}</th>`;
                });
                html += "</tr></thead><tbody>";
                rows.forEach((r) => {
                    html += "<tr>";
                    headers.forEach((_, colIdx) => {
                        html += `<td>${formatInlineMarkdown(r[colIdx] || "")}</td>`;
                    });
                    html += "</tr>";
                });
                html += "</tbody></table></div>";
                continue;
            }

            if (line.startsWith(">")) {
                if (listType) {
                    html += `</${listType}>`;
                    listType = null;
                }
                if (!inQuote) {
                    html += "<blockquote>";
                    inQuote = true;
                }
                html += `<p>${formatInlineMarkdown(line.replace(/^>\s?/, ""))}</p>`;
                idx += 1;
                continue;
            }

            if (inQuote) {
                html += "</blockquote>";
                inQuote = false;
            }

            if (line.startsWith("### ")) {
                closeBlocks();
                html += `<h4>${formatInlineMarkdown(line.slice(4))}</h4>`;
                idx += 1;
                continue;
            }

            const ulMatch = line.match(/^[-*]\s+(.+)$/);
            if (ulMatch) {
                if (listType !== "ul") {
                    if (listType) html += `</${listType}>`;
                    html += "<ul>";
                    listType = "ul";
                }
                html += `<li>${formatInlineMarkdown(ulMatch[1])}</li>`;
                idx += 1;
                continue;
            }

            const olMatch = line.match(/^\d+\.\s+(.+)$/);
            if (olMatch) {
                if (listType !== "ol") {
                    if (listType) html += `</${listType}>`;
                    html += "<ol>";
                    listType = "ol";
                }
                html += `<li>${formatInlineMarkdown(olMatch[1])}</li>`;
                idx += 1;
                continue;
            }

            closeBlocks();
            html += `<p>${formatInlineMarkdown(line)}</p>`;
            idx += 1;
        }

        closeBlocks();
    }

    return html;
}

function buildUpperDiagnosisSummary(mdText, intent, crop) {
    const text = String(mdText || "");
    const grabField = (label) => {
        const re = new RegExp(`\\*\\*${label}:\\*\\*\\s*(.+)`, "i");
        const m = text.match(re);
        return m ? m[1].trim() : "";
    };

    const loc = grabField("Localización");
    const sym = grabField("Síntomas y signos");
    const diff = grabField("Diagnóstico diferencial");

    const resolved = normalizeCrop(crop, intent, { allowAuto: false });
    const bullets = [];
    if (resolved) bullets.push(`- **Cultivo:** ${formatCropLabel(resolved, intent)}`);
    if (loc) bullets.push(`- **Localización:** ${truncateText(loc, 110)}`);
    if (sym) bullets.push(`- **Rasgo clave:** ${truncateText(sym, 165)}`);
    if (diff) bullets.push(`- **Diferencia rápida:** ${truncateText(diff, 140)}`);

    if (!bullets.length && intent) {
        bullets.push(`- **Caso activo:** ${formatDiagnosisLabel(intent)} (consulta el asistente abajo para detalle y manejo).`);
    }
    return bullets.join("\n");
}

function buildCitationDetails(citation) {
    const clean = String(citation || "").trim();
    if (!clean) return null;
    const details = document.createElement("details");
    details.className = "citation-box";
    const summaryLabel = clean.length > 90 ? "Referencia (ver detalle)" : "Referencia";
    details.innerHTML = `<summary>${escapeHtml(summaryLabel)}</summary><p>${escapeHtml(clean)}</p>`;
    return details;
}

function attachCitationOnce(container, citation) {
    if (!container || !citation || container.querySelector(".citation-box")) return;
    const details = buildCitationDetails(citation);
    if (details) container.appendChild(details);
}

function renderGradCamCard(container, data, originalSrc) {
    const host = container?.closest(".vision-panel") || container;
    if (!host || !data) return;
    document.querySelectorAll(".xai-gradcam-card").forEach((el) => el.remove());

    const gradcamSrc = data.gradcam_base64 || "";
    const warning = data.gradcam_warning || "";
    const confNum = Number(data.vision?.confidence ?? 0);
    const confPct = confNum <= 1 ? Math.round(confNum * 100) : Math.round(confNum);

    if (!gradcamSrc && !warning) return;

    const card = document.createElement("div");
    card.className = "xai-gradcam-card";

    const lowConfNote =
        confPct > 0 && confPct < 70
            ? `<p class="meta">Confianza baja/moderada (${confPct}%); contrasta el foco con el triaje.</p>`
            : "";

    if (!gradcamSrc) {
        card.innerHTML = `<p class="meta">${escapeHtml(warning)}</p>${lowConfNote}`;
        host.appendChild(card);
        return;
    }

    card.innerHTML = `
        <div class="xai-header">
            <strong>Explicabilidad (Grad-CAM)</strong>
            <div class="xai-toggle">
                <button type="button" class="secondary small active" data-mode="gradcam">Mapa Grad-CAM</button>
                <button type="button" class="secondary small" data-mode="original">Original</button>
            </div>
        </div>
        <img class="xai-preview" src="${gradcamSrc}" alt="Mapa de calor Grad-CAM" />
        <div class="xai-scale">
            <span>Baja</span>
            <div class="xai-scale-bar" aria-hidden="true"></div>
            <span>Alta activación</span>
        </div>
        ${lowConfNote}
    `;

    const img = card.querySelector(".xai-preview");
    const buttons = card.querySelectorAll(".xai-toggle button");
    buttons.forEach((btn) => {
        btn.addEventListener("click", () => {
            buttons.forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            img.src =
                btn.dataset.mode === "original" && originalSrc
                    ? originalSrc
                    : gradcamSrc;
        });
    });

    host.appendChild(card);
}

function appendMessageBubble({ role, content, intent = "", citation = "" }) {
    if (!chatThread) return null;
    const div = document.createElement("div");
    div.className = `msg ${role}`;

    const header = document.createElement("div");
    header.className = "msg-header";
    const label = role === "user" ? `Tú (${currentUser || "invitado"})` : "PlantAI";
    const meta = role === "assistant" && intent ? ` · ${formatDiagnosisLabel(intent)}` : "";
    header.innerHTML = `<span><strong>${escapeHtml(label)}</strong>${escapeHtml(meta)}</span>`;

    const copyBtn = document.createElement("button");
    copyBtn.type = "button";
    copyBtn.className = "secondary small";
    copyBtn.textContent = "Copiar";
    copyBtn.addEventListener("click", async () => {
        try {
            await navigator.clipboard?.writeText(body.innerText || content);
            copyBtn.textContent = "Copiado";
            setTimeout(() => (copyBtn.textContent = "Copiar"), 1200);
        } catch {
            copyBtn.textContent = "Error";
        }
    });
    header.appendChild(copyBtn);

    const body = document.createElement("div");
    body.className = "markdown-body";
    body.innerHTML = renderMarkdownLite(content);

    div.appendChild(header);
    div.appendChild(body);

    if (role === "assistant") attachCitationOnce(div, citation);

    chatThread.appendChild(div);
    chatThread.scrollTop = chatThread.scrollHeight;
    return { div, body };
}

function appendTriageChips(questions = []) {
    if (!chatThread) return;
    const list = (Array.isArray(questions) ? questions : []).filter(Boolean);
    if (!list.length) return;

    chatThread.querySelectorAll(".triage-chips-bar").forEach((el) => el.remove());

    const bar = document.createElement("div");
    bar.className = "triage-chips-bar";

    const firstQ = String(list[0]);
    const quickOptions = [
        { label: "Sí, coincide", text: `Sí, ${firstQ.replace(/^¿|\?$/g, "").toLowerCase()}` },
        { label: "No coincide", text: "No, no presenta ese síntoma" },
        { label: "Siguiente pregunta", text: "Continúa con la siguiente pregunta de triaje" },
        { label: "Ver manejo", text: "¿qué hago?" },
    ];

    quickOptions.forEach((opt) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "secondary small";
        btn.textContent = opt.label;
        btn.addEventListener("click", () => {
            const input = document.getElementById("chatMessage");
            if (!input || isSendingChat) return;
            input.value = opt.text;
            document.getElementById("chatForm")?.requestSubmit();
        });
        bar.appendChild(btn);
    });

    chatThread.appendChild(bar);
    chatThread.scrollTop = chatThread.scrollHeight;
}

function updateHeaderButtons() {
    const hasActive = Boolean(activeConversationId);
    if (renameActiveBtn) renameActiveBtn.disabled = !hasActive;
    if (deleteActiveBtn) deleteActiveBtn.disabled = !hasActive;
}

function renderConversationList() {
    if (!conversationList) return;
    const q = (searchConvInput?.value || "").trim().toLowerCase();
    const filtered = q
        ? allConversations.filter((c) => (c.title || "").toLowerCase().includes(q))
        : allConversations;

    conversationList.innerHTML = "";
    if (!filtered.length) {
        conversationList.innerHTML = '<li class="meta" style="padding: 8px;">Sin conversaciones</li>';
        return;
    }

    filtered.forEach((conv) => {
        const li = document.createElement("li");
        li.className = `conv-item${conv.id === activeConversationId ? " active" : ""}`;

        const titleSpan = document.createElement("span");
        titleSpan.className = "conv-title";
        titleSpan.textContent = conv.title || `Conversación #${conv.id}`;
        titleSpan.addEventListener("click", () => openConversation(conv.id));

        const actions = document.createElement("div");
        actions.className = "conv-actions";

        const editBtn = document.createElement("button");
        editBtn.type = "button";
        editBtn.className = "icon-btn";
        editBtn.title = "Renombrar";
        editBtn.textContent = "✎";
        editBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            renameConv(conv.id, conv.title || "");
        });

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "icon-btn";
        delBtn.title = "Eliminar";
        delBtn.textContent = "🗑";
        delBtn.addEventListener("click", (e) => {
            e.stopPropagation();
            deleteConv(conv.id);
        });

        actions.appendChild(editBtn);
        actions.appendChild(delBtn);
        li.appendChild(titleSpan);
        li.appendChild(actions);
        conversationList.appendChild(li);
    });
}

async function renameConv(convId, currentTitle) {
    const next = prompt("Nuevo título para la conversación:", currentTitle);
    if (next === null) return;
    const trimmed = next.trim();
    if (!trimmed) return;

    const res = await fetch(`${API}/session/conversations/${convId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({ title: trimmed }),
    });
    if (!res.ok) {
        alert("No se pudo renombrar la conversación.");
        return;
    }
    await loadConversations(activeConversationId);
}

async function deleteConv(convId) {
    if (!confirm("¿Eliminar esta conversación y sus mensajes?")) return;
    const res = await fetch(`${API}/session/conversations/${convId}`, {
        method: "DELETE",
        headers: authHeaders(),
    });
    if (!res.ok) {
        alert("No se pudo eliminar la conversación.");
        return;
    }
    if (activeConversationId === convId) {
        startNewChat();
    }
    await loadConversations();
}

function resetDiagnosisPanel() {
    const diagError = document.getElementById("diagError");
    const fallbackBox = document.getElementById("visionFallbackBox");
    const emptyBox = document.getElementById("visionEmpty");
    const resultBox = document.getElementById("diagResult");
    const cajaMapaCalor = document.getElementById("resHeatmapBox");
    const imgMapaCalor = document.getElementById("resHeatmapImg");
    const img = document.getElementById("imagePreview");
    const placeholder = document.getElementById("dropzonePlaceholder");
    const fileInput = document.getElementById("imageFile");
    if (diagError) diagError.textContent = "";
    fallbackBox?.classList.add("hidden");
    resultBox?.classList.add("hidden");
    document.querySelectorAll(".xai-gradcam-card").forEach((el) => el.remove());
    if (imgMapaCalor) imgMapaCalor.src = "";
    cajaMapaCalor?.classList.add("hidden");
    emptyBox?.classList.remove("hidden");
    if (fileInput) fileInput.value = "";
    if (previewObjectUrl) {
        URL.revokeObjectURL(previewObjectUrl);
        previewObjectUrl = null;
    }
    if (img) {
        img.src = "";
        img.classList.add("hidden");
    }
    placeholder?.classList.remove("hidden");
}

function startNewChat() {
    streamController?.abort();
    activeConversationId = null;
    localHistory = [];
    if (chatThread) chatThread.innerHTML = "";
    if (activeTitle) activeTitle.textContent = "Nuevo diagnóstico";
    setSelectedCrop("auto", "", { allowAuto: true, mode: "auto" });
    const chatMeta = document.getElementById("chatMeta");
    if (chatMeta) chatMeta.textContent = `Hilo nuevo · Cultivo: ${formatCropLabel(selectedCrop)}`;
    resetDiagnosisPanel();
    updateHeaderButtons();
    renderConversationList();
}

function clearStaleSession() {
    token = "";
    currentUser = "";
    sessionStorage.removeItem("plantai_token");
    sessionStorage.removeItem("plantai_user");
    syncSessionUI();
}

async function loadConversations(selectId = null) {
    if (!token) return;
    const res = await fetch(`${API}/session/conversations`, { headers: authHeaders() });
    if (res.status === 401) {
        clearStaleSession();
        return;
    }
    if (!res.ok) return;
    const data = await safeJson(res);
    allConversations = data.items || [];

    const targetId = selectId ?? activeConversationId ?? null;
    if (targetId && allConversations.some((c) => c.id === targetId)) {
        activeConversationId = targetId;
        const conv = allConversations.find((c) => c.id === targetId);
        if (activeTitle) activeTitle.textContent = conv.title || `Conversación #${targetId}`;
    }
    updateHeaderButtons();
    renderConversationList();
}

async function openConversation(convId) {
    if (!token || !convId) return;
    const res = await fetch(`${API}/session/conversations/${convId}/messages`, {
        headers: authHeaders(),
    });
    if (res.status === 401) {
        clearStaleSession();
        return;
    }
    if (!res.ok) return;
    const data = await safeJson(res);
    activeConversationId = convId;
    localHistory = (data.items || []).map((m) => ({
        role: m.role,
        content: m.content,
        intent: m.intent || "",
    }));

    if (chatThread) {
        chatThread.innerHTML = "";
        (data.items || []).forEach((m) => {
            appendMessageBubble({
                role: m.role,
                content: m.content,
                intent: m.intent || "",
                citation: m.citation || "",
            });
        });
    }

    const conv = data.conversation || {};
    const factCrop = String(conv.collected_facts?.cultivo || "").trim().toLowerCase();
    const convCrop = normalizeCrop(conv.crop || factCrop, conv.active_intent || "", { allowAuto: true });
    setSelectedCrop(convCrop || "auto", conv.active_intent || "", {
        allowAuto: true,
        mode: convCrop === "auto" ? "auto" : "manual",
    });
    if (activeTitle) activeTitle.textContent = conv.title || `Conversación #${convId}`;
    const chatMeta = document.getElementById("chatMeta");
    if (chatMeta) {
        chatMeta.textContent = `Hilo #${convId} · Cultivo: ${formatCropLabel(selectedCrop, conv.active_intent || "")} · Tema: ${formatDiagnosisLabel(conv.active_intent || "sin tema")}`;
    }
    updateHeaderButtons();
    renderConversationList();
}

function syncSessionUI() {
    if (token && currentUser) {
        authCard?.classList.add("hidden");
        appSection?.classList.remove("hidden");
        if (userBadge) userBadge.textContent = currentUser;
        setSelectedCrop(selectedCrop, "", { allowAuto: true, mode: cropMode });
        loadConversations();
    } else {
        authCard?.classList.remove("hidden");
        appSection?.classList.add("hidden");
        if (userBadge) userBadge.textContent = "Sin sesión";
    }
}

async function checkHealth() {
    try {
        const res = await fetch(`${API}/health`);
        const data = await safeJson(res);
        let vText = "Visión: pendiente";
        if (data.vision_ready && data.vision_chile_ready) {
            vText = "Visión: tomate y chile";
        } else if (data.vision_ready) {
            vText = "Visión: tomate";
        } else if (data.vision_chile_ready) {
            vText = "Visión: chile";
        }
        const hBadge = document.getElementById("healthBadge");
        const vBadge = document.getElementById("visionBadge");
        if (hBadge) hBadge.textContent = `API ok · ${vText}`;
        if (vBadge) vBadge.textContent = vText;
    } catch {
        const hBadge = document.getElementById("healthBadge");
        if (hBadge) hBadge.textContent = "API sin conexión";
    }
}

/* Eventos */
document.getElementById("loginForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const authError = document.getElementById("authError");
    if (authError) authError.textContent = "";
    const username = document.getElementById("username")?.value.trim() || "";
    const password = document.getElementById("password")?.value || "";
    const res = await fetch(`${API}/session/login`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ username, password }),
    });
    const data = await safeJson(res);
    if (!res.ok) {
        if (authError) authError.textContent = data.detail || "Error al iniciar sesión.";
        return;
    }
    token = data.token || "";
    currentUser = data.username || "";
    sessionStorage.setItem("plantai_token", token);
    sessionStorage.setItem("plantai_user", currentUser);
    syncSessionUI();
});

logoutBtn?.addEventListener("click", async () => {
    await fetch(`${API}/session/logout`, { method: "POST", headers: authHeaders() });
    allConversations = [];
    startNewChat();
    clearStaleSession();
});

document.getElementById("newChatBtn")?.addEventListener("click", startNewChat);
searchConvInput?.addEventListener("input", renderConversationList);

renameActiveBtn?.addEventListener("click", () => {
    if (!activeConversationId) return;
    const conv = allConversations.find((c) => c.id === activeConversationId);
    renameConv(activeConversationId, conv?.title || "");
});

deleteActiveBtn?.addEventListener("click", () => {
    if (!activeConversationId) return;
    deleteConv(activeConversationId);
});

/* Vista previa de imagen */
document.getElementById("imageFile")?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    const img = document.getElementById("imagePreview");
    const placeholder = document.getElementById("dropzonePlaceholder");
    if (!file || !img || !placeholder) return;
    if (previewObjectUrl) URL.revokeObjectURL(previewObjectUrl);
    previewObjectUrl = URL.createObjectURL(file);
    img.src = previewObjectUrl;
    img.classList.remove("hidden");
    placeholder.classList.add("hidden");
});

/* Diagnóstico visual */
document.getElementById("diagnoseForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (isDiagnosing) return;

    const errEl = document.getElementById("diagError");
    const fallbackBox = document.getElementById("visionFallbackBox");
    const fallbackText = document.getElementById("visionFallbackText");
    const emptyBox = document.getElementById("visionEmpty");
    const resultBox = document.getElementById("diagResult");
    if (errEl) errEl.textContent = "";
    fallbackBox?.classList.add("hidden");

    const file = document.getElementById("imageFile")?.files?.[0];
    if (!file) {
        if (errEl) errEl.textContent = "Selecciona una imagen primero.";
        return;
    }
    if (!/\.(jpe?g|png)$/i.test(file.name)) {
        if (errEl) errEl.textContent = "Solo se permiten archivos JPG, JPEG o PNG.";
        return;
    }
    if (file.size > MAX_BYTES) {
        if (errEl) errEl.textContent = "El archivo supera el límite de 5 MB.";
        return;
    }

    const fd = new FormData();
    fd.append("crop", getOutboundCrop());
    fd.append("file", file);
    const diagNote =
        document.getElementById("diagMessage")?.value || "Diagnóstico visual de la muestra enviada";
    fd.append("message", diagNote);
    if (activeConversationId) {
        fd.append("conversation_id", String(activeConversationId));
    }

    isDiagnosing = true;
    if (diagSubmitBtn) diagSubmitBtn.disabled = true;

    try {
        const res = await fetch(`${API}/diagnose`, {
            method: "POST",
            headers: authHeaders(),
            body: fd,
        });
        if (res.status === 401) {
            clearStaleSession();
            return;
        }
        const data = await safeJson(res);

        if (res.status === 503) {
            emptyBox?.classList.add("hidden");
            resultBox?.classList.add("hidden");
            if (fallbackText) {
                fallbackText.textContent =
                    "El modelo de visión aún no está disponible en este equipo. Puedes continuar la consulta abajo en el asistente.";
            }
            fallbackBox?.classList.remove("hidden");
            return;
        }

        if (!res.ok) {
            if (errEl) errEl.textContent = data.detail || "No se pudo analizar la imagen.";
            return;
        }

        const vision = data.vision || {};
        const diag = data.diagnosis || {};
        const confNum = Number(vision.confidence ?? 0);
        const confPct = confNum <= 1 ? Math.round(confNum * 100) : Math.round(confNum);

        const visualLabel = vision.label || "-";
        const finalIntent = diag.intent || visualLabel;
        const headerIntent =
            diag.intent && diag.intent !== "consulta_general" ? diag.intent : visualLabel;
        const inferredVisionCrop = inferCropFromText(`${visualLabel} ${headerIntent}`);

        const resolvedCrop =
            inferredVisionCrop ||
            normalizeCrop(data.crop || diag.crop || selectedCrop, headerIntent, {
                allowAuto: true,
            }) ||
            "auto";

        if (resolvedCrop === "tomate" || resolvedCrop === "chile") {
            setSelectedCrop(resolvedCrop, headerIntent, { allowAuto: true, mode: "manual" });
        }

        const displayLabel =
            vision.low_confidence && visualLabel !== "-"
                ? `${formatDiagnosisLabel(visualLabel)} (hipótesis)`
                : formatDiagnosisLabel(finalIntent);

        emptyBox?.classList.add("hidden");
        resultBox?.classList.remove("hidden");
        document.getElementById("resLabel").textContent = displayLabel;
        document.getElementById("resConf").textContent = `${confPct}%`;
        document.getElementById("resConfBar").style.width = `${Math.min(100, Math.max(0, confPct))}%`;

        const candBox = document.getElementById("resCandidates");
        if (candBox) {
            const cands = Array.isArray(vision.candidates) ? vision.candidates : [];
            candBox.innerHTML = "";
            if (cands.length > 0) {
                const labelEl = document.createElement("span");
                labelEl.className = "candidates-label";
                labelEl.textContent = "Top-3:";
                candBox.appendChild(labelEl);
                cands.slice(0, 3).forEach((cand, idx) => {
                    const cNum = Number(cand.confidence ?? 0);
                    const cPct = cNum <= 1 ? Math.round(cNum * 100) : Math.round(cNum);
                    const chip = document.createElement("span");
                    chip.className = `candidate-chip${idx === 0 ? " top" : ""}`;
                    chip.textContent = `${formatDiagnosisLabel(cand.label || "-")} · ${cPct}%`;
                    candBox.appendChild(chip);
                });
                candBox.classList.remove("hidden");
            } else {
                candBox.classList.add("hidden");
            }
        }

        const cajaMapaCalor = document.getElementById("resHeatmapBox");
        const imgMapaCalor = document.getElementById("resHeatmapImg");
        const hasGradCamPayload = Boolean(data.gradcam_base64 || data.gradcam_warning);
        if (cajaMapaCalor && imgMapaCalor) {
            if (vision.heatmap && !hasGradCamPayload) {
                imgMapaCalor.src = vision.heatmap;
                cajaMapaCalor.classList.remove("hidden");
            } else {
                imgMapaCalor.src = "";
                cajaMapaCalor.classList.add("hidden");
            }
        }

        const compactSummary = buildUpperDiagnosisSummary(diag.reply || "", headerIntent, resolvedCrop);
        document.getElementById("resReply").innerHTML = renderMarkdownLite(compactSummary);
        document.getElementById("resCitation").textContent = diag.citation || "";
        renderGradCamCard(resultBox, data, previewObjectUrl);

        const warnEl = document.getElementById("resWarn");
        if (warnEl) {
            if (vision.low_confidence || diag.needs_triage) {
                warnEl.textContent = "Confianza baja o muestra ambigua: responde las preguntas de triaje abajo.";
                warnEl.classList.remove("hidden");
            } else {
                warnEl.classList.add("hidden");
            }
        }

        const questions = Array.isArray(diag.triage_questions) ? diag.triage_questions : [];
        const qList = document.getElementById("resQuestions");
        if (qList) {
            qList.innerHTML = "";
            questions.forEach((q) => {
                const li = document.createElement("li");
                li.textContent = q;
                qList.appendChild(li);
            });
        }

        if (diag.conversation_id) {
            activeConversationId = diag.conversation_id;
            const chatMeta = document.getElementById("chatMeta");
            if (chatMeta) {
                chatMeta.textContent = `Hilo #${activeConversationId} · Cultivo: ${formatCropLabel(resolvedCrop, headerIntent)} · Tema: ${formatDiagnosisLabel(headerIntent)}`;
            }
            await loadConversations(activeConversationId);
        }

        const needsSession = Boolean(vision.low_confidence || diag.needs_triage) && questions.length > 0;
        const chatContextNote = needsSession
            ? `Hipótesis en revisión: **${displayLabel}** (${confPct}% · *${formatCropLabel(resolvedCrop, headerIntent)}*).\n\n**Pregunta para continuar:** ${questions[0]}`
            : `Caso vinculado: **${displayLabel}** (${confPct}% de confianza, cultivo: *${formatCropLabel(resolvedCrop, headerIntent)}*). Pregunta *"¿qué hago?"* para ver el manejo escalonado.`;

        appendMessageBubble({
            role: "assistant",
            content: chatContextNote,
            intent: headerIntent,
            citation: diag.citation || "",
        });
        if (needsSession) {
            appendTriageChips(questions);
        }
        localHistory.push({
            role: "assistant",
            content: chatContextNote,
            intent: headerIntent,
        });

        if (token && vision.label) {
            await fetch(`${API}/session/history`, {
                method: "POST",
                headers: { "Content-Type": "application/json", ...authHeaders() },
                body: JSON.stringify({
                    filename: data.filename || file.name,
                    predicted_label: vision.label,
                    confidence: confNum,
                    crop: resolvedCrop,
                }),
            });
        }
    } finally {
        isDiagnosing = false;
        if (diagSubmitBtn) diagSubmitBtn.disabled = false;
    }
});

/* Enter para enviar */
document.getElementById("chatMessage")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        if (!isSendingChat) document.getElementById("chatForm")?.requestSubmit();
    }
});

stopChatBtn?.addEventListener("click", () => streamController?.abort());

document.getElementById("chatForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (isSendingChat) return;

    const input = document.getElementById("chatMessage");
    const message = input?.value.trim() || "";
    if (!message) return;

    const outboundCrop = getOutboundCrop();

    input.value = "";
    appendMessageBubble({ role: "user", content: message });
    localHistory.push({ role: "user", content: message });

    const assistantSlot = appendMessageBubble({
        role: "assistant",
        content: "",
        intent: "pensando...",
    });

    isSendingChat = true;
    streamController = new AbortController();
    chatStatus?.classList.remove("hidden");
    stopChatBtn?.classList.remove("hidden");
    if (sendChatBtn) sendChatBtn.disabled = true;

    let fullReply = "";
    let doneMeta = null;

    try {
        const res = await fetch(`${API}/chat/stream`, {
            method: "POST",
            headers: { "Content-Type": "application/json", ...authHeaders() },
            signal: streamController.signal,
            body: JSON.stringify({
                message,
                conversation_id: activeConversationId,
                history: localHistory.slice(-10),
                crop: outboundCrop,
            }),
        });

        if (res.status === 401) {
            clearStaleSession();
            return;
        }
        if (!res.ok || !res.body) throw new Error("Stream no disponible");

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let currentEvent = "message";

        while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const parts = buffer.split("\n\n");
            buffer = parts.pop() || "";

            for (const part of parts) {
                const lines = part.split("\n");
                let dataStr = "";
                for (const line of lines) {
                    if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
                    if (line.startsWith("data:")) dataStr += line.slice(5).trim();
                }
                if (!dataStr) continue;
                let parsed;
                try {
                    parsed = JSON.parse(dataStr);
                } catch {
                    continue;
                }
                if (currentEvent === "delta") {
                    fullReply += parsed.delta || "";
                    if (assistantSlot?.body) assistantSlot.body.innerHTML = renderMarkdownLite(fullReply);
                    if (chatThread) chatThread.scrollTop = chatThread.scrollHeight;
                } else if (currentEvent === "done") {
                    doneMeta = parsed;
                }
            }
        }

        if (doneMeta) {
            if (doneMeta.conversation_id) activeConversationId = doneMeta.conversation_id;
            const factCrop = String(doneMeta.facts?.cultivo || "").trim().toLowerCase();
            const resolvedCrop = normalizeCrop(
                doneMeta.crop || factCrop || "",
                doneMeta.intent || "",
                { allowAuto: true }
            );
            if (resolvedCrop === "chile" || resolvedCrop === "tomate") {
                setSelectedCrop(resolvedCrop, doneMeta.intent || "", { allowAuto: true, mode: cropMode });
            }
            const headerStrong = assistantSlot?.div?.querySelector(".msg-header span");
            if (headerStrong) {
                headerStrong.innerHTML = `<strong>PlantAI</strong> · ${escapeHtml(formatDiagnosisLabel(doneMeta.intent || ""))}`;
            }
            const cropForMeta = resolvedCrop || selectedCrop;
            const chatMeta = document.getElementById("chatMeta");
            if (chatMeta) {
                chatMeta.textContent = `Hilo #${activeConversationId} · Cultivo: ${formatCropLabel(cropForMeta, doneMeta.intent || "")} · Tema: ${formatDiagnosisLabel(doneMeta.intent || "consulta_general")}`;
            }
            attachCitationOnce(assistantSlot?.div, doneMeta.citation);
            const nextQuestions = Array.isArray(doneMeta.triage_questions) ? doneMeta.triage_questions : [];
            if (nextQuestions.length > 0) {
                appendTriageChips(nextQuestions);
            }
            if (token && activeConversationId) await loadConversations(activeConversationId);
        }
        localHistory.push({ role: "assistant", content: fullReply, intent: doneMeta?.intent || "" });
    } catch (err) {
        if (err?.name === "AbortError") {
            const stopped = `${fullReply}\n\n*(Generación detenida por el usuario.)*`;
            if (assistantSlot?.body) assistantSlot.body.innerHTML = renderMarkdownLite(stopped);
            localHistory.push({ role: "assistant", content: stopped, intent: "" });
        } else {
            const fallbackRes = await fetch(`${API}/chat`, {
                method: "POST",
                headers: { "Content-Type": "application/json", ...authHeaders() },
                body: JSON.stringify({
                    message,
                    conversation_id: activeConversationId,
                    history: localHistory.slice(-10),
                    crop: outboundCrop,
                }),
            });
            if (fallbackRes.status === 401) {
                clearStaleSession();
                return;
            }
            const fallbackData = await safeJson(fallbackRes);
            fullReply = fallbackData.reply || fallbackData.detail || "No se pudo completar la consulta.";
            if (assistantSlot?.body) assistantSlot.body.innerHTML = renderMarkdownLite(fullReply);
            attachCitationOnce(assistantSlot?.div, fallbackData.citation);
            if (fallbackData.conversation_id) activeConversationId = fallbackData.conversation_id;
            const factCrop = String(fallbackData.facts?.cultivo || "").trim().toLowerCase();
            const resolvedCrop = normalizeCrop(
                fallbackData.crop || factCrop || "",
                fallbackData.intent || "",
                { allowAuto: true }
            );
            if (resolvedCrop === "chile" || resolvedCrop === "tomate") {
                setSelectedCrop(resolvedCrop, fallbackData.intent || "", { allowAuto: true, mode: cropMode });
            }
            const cropForMeta = resolvedCrop || selectedCrop;
            const chatMeta = document.getElementById("chatMeta");
            if (chatMeta) {
                chatMeta.textContent = `Hilo #${activeConversationId} · Cultivo: ${formatCropLabel(cropForMeta, fallbackData.intent || "")} · Tema: ${formatDiagnosisLabel(fallbackData.intent || "consulta_general")}`;
            }
            const nextQuestions = Array.isArray(fallbackData.triage_questions)
                ? fallbackData.triage_questions
                : [];
            if (nextQuestions.length > 0) {
                appendTriageChips(nextQuestions);
            }
            localHistory.push({ role: "assistant", content: fullReply, intent: fallbackData.intent || "" });
            await loadConversations(activeConversationId);
        }
    } finally {
        isSendingChat = false;
        streamController = null;
        chatStatus?.classList.add("hidden");
        stopChatBtn?.classList.add("hidden");
        if (sendChatBtn) sendChatBtn.disabled = false;
    }
});

checkHealth();
syncSessionUI();
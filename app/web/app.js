(() => {
  const STORAGE_KEY = 'cloud_ai_studio_api_key';

  const state = {
    apiKey: '',
    bootstrap: null,
    chatHistory: [],
    chatAbort: null,
    visionDataUrl: '',
    imgTask: 'txt2img',
    initImageB64: '',
    activeJobId: null,
    maskTool: 'brush',
    maskDrawing: false,
    loraWeights: {},
    galleryItems: [],
    galleryBlobUrls: {},
    activeGalleryId: null,
  };

  const els = {
    shell: document.getElementById('app-shell'),
    authModal: document.getElementById('auth-modal'),
    authForm: document.getElementById('auth-form'),
    authInput: document.getElementById('auth-key-input'),
    authError: document.getElementById('auth-error'),
    statusDot: document.getElementById('status-dot'),
    modelTitle: document.getElementById('model-title'),
    modeBadge: document.getElementById('mode-badge'),
    loraPill: document.getElementById('lora-summary-pill'),
    btnToggleInspector: document.getElementById('btn-toggle-inspector'),
    btnChangeKey: document.getElementById('btn-change-key'),
    vramText: document.getElementById('vram-text'),
    vramFill: document.getElementById('vram-bar-fill'),
    perfText: document.getElementById('perf-text'),

    textWorkbench: document.getElementById('text-workbench'),
    textInspector: document.getElementById('text-inspector'),
    chatFeed: document.getElementById('chat-feed'),
    chatForm: document.getElementById('chat-form'),
    chatInput: document.getElementById('chat-input'),
    btnSendChat: document.getElementById('btn-send-chat'),
    btnStopChat: document.getElementById('btn-stop-chat'),
    btnRegenChat: document.getElementById('btn-regen-chat'),
    sysPrompt: document.getElementById('sys-prompt'),
    visionUploadLabel: document.getElementById('vision-upload-label'),
    visionFileInput: document.getElementById('vision-file-input'),
    visionPreviewRow: document.getElementById('vision-preview-row'),
    visionPreviewImg: document.getElementById('vision-preview-img'),
    btnClearVision: document.getElementById('btn-clear-vision'),
    unslothUrlBox: document.getElementById('unsloth-url-box'),
    unslothKeyBox: document.getElementById('unsloth-key-box'),
    btnCopyUnsloth: document.getElementById('btn-copy-unsloth'),
    btnTestUnsloth: document.getElementById('btn-test-unsloth'),
    unslothTestStatus: document.getElementById('unsloth-test-status'),

    imageWorkbench: document.getElementById('image-workbench'),
    imageInspector: document.getElementById('image-inspector'),
    imagePlaceholder: document.getElementById('image-placeholder'),
    activeImg: document.getElementById('active-generated-img'),
    imgProgressBar: document.getElementById('image-progress-bar'),
    imgProgressLabel: document.getElementById('image-progress-label'),
    imgProgressFill: document.getElementById('image-progress-fill'),
    imgErrorBanner: document.getElementById('image-error-banner'),
    btnCancelImg: document.getElementById('btn-cancel-image'),
    imgMetaActions: document.getElementById('image-meta-actions'),
    activeImgMeta: document.getElementById('active-image-meta'),
    btnReuseSeed: document.getElementById('btn-reuse-seed'),
    btnSendToImg2Img: document.getElementById('btn-send-to-img2img'),
    btnDeleteImg: document.getElementById('btn-delete-img'),
    btnDownloadPng: document.getElementById('btn-download-png'),
    galleryStrip: document.getElementById('gallery-strip'),
    imageForm: document.getElementById('image-form'),
    imgPrompt: document.getElementById('img-prompt'),
    imgNegPrompt: document.getElementById('img-neg-prompt'),
    btnGenerateImg: document.getElementById('btn-generate-img'),
    img2imgControls: document.getElementById('img2img-controls'),
    inpaintControls: document.getElementById('inpaint-controls'),
    initImageInput: document.getElementById('init-image-input'),
    initDropzone: document.getElementById('init-dropzone'),
    initPreviewWrap: document.getElementById('init-preview-wrap'),
    initPreviewImg: document.getElementById('init-preview-img'),
    btnClearInitImg: document.getElementById('btn-clear-init-img'),
    paramSize: document.getElementById('param-size'),
    customSizeRow: document.getElementById('custom-size-row'),
    textLoraCard: document.getElementById('text-lora-card'),
    textLoraList: document.getElementById('text-lora-list'),
    loraWarningBanner: document.getElementById('lora-warning-banner'),
    loraSlidersList: document.getElementById('lora-sliders-list'),
    maskCanvas: document.getElementById('maskCanvas'),
  };

  function extractHashKey() {
    const hash = window.location.hash || '';
    const match = hash.match(/key=([^&]+)/);
    if (match && match[1]) {
      const key = decodeURIComponent(match[1]);
      localStorage.setItem(STORAGE_KEY, key);
      history.replaceState(null, '', window.location.pathname + window.location.search);
      return key;
    }
    return localStorage.getItem(STORAGE_KEY) || '';
  }

  function authHeaders(extra = {}) {
    return {
      Authorization: 'Bearer ' + state.apiKey,
      ...extra,
    };
  }

  async function apiFetch(url, options = {}) {
    const resp = await fetch(url, {
      ...options,
      headers: authHeaders(options.headers || {}),
    });
    if (resp.status === 401) {
      showAuthModal('API Key không hợp lệ hoặc đã hết hạn.');
      throw new Error('Unauthorized');
    }
    return resp;
  }

  function showAuthModal(msg = '') {
    els.authModal.classList.remove('hidden');
    if (msg) {
      els.authError.textContent = msg;
      els.authError.classList.remove('hidden');
    } else {
      els.authError.classList.add('hidden');
    }
    els.authInput.focus();
  }

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');
  }

  function renderRichContent(rawText, explicitReasoning = '') {
    let reasoning = explicitReasoning || '';
    let main = rawText || '';

    const thinkMatch = main.match(/<think>([\s\S]*?)(?:<\/think>|$)/i);
    if (thinkMatch) {
      reasoning = (reasoning ? reasoning + '\n' : '') + thinkMatch[1].trim();
      main = main.replace(/<think>[\s\S]*?(?:<\/think>|$)/i, '').trim();
    }

    let html = '';
    if (reasoning) {
      html += `<details class="think-block"><summary>Quá trình suy luận</summary><div class="think-content">${escapeHtml(reasoning)}</div></details>`;
    }

    const parts = main.split(/```(\w*)\n?([\s\S]*?)```/g);
    for (let i = 0; i < parts.length; i += 3) {
      const prose = (parts[i] || '').trim();
      if (prose) {
        const formatted = escapeHtml(prose)
          .replace(/`([^`]+)`/g, '<code>$1</code>')
          .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
          .replace(/\n/g, '<br>');
        html += `<p>${formatted}</p>`;
      }
      if (i + 2 < parts.length) {
        const lang = parts[i + 1] || 'code';
        const code = parts[i + 2] || '';
        html += `<div class="code-wrap"><div class="code-head"><span>${escapeHtml(lang)}</span><button type="button" class="btn-ghost copy-code-btn">Sao chép</button></div><pre><code>${escapeHtml(code)}</code></pre></div>`;
      }
    }
    return html || '<p></p>';
  }

  function updateVramDisplay(gpu, engStats) {
    if (!gpu) return;
    if (gpu.vram_total_mb > 0) {
      const usedGb = (gpu.vram_used_mb / 1024).toFixed(1);
      const totalGb = (gpu.vram_total_mb / 1024).toFixed(1);
      const pct = Math.min(100, Math.round((gpu.vram_used_mb / gpu.vram_total_mb) * 100));
      els.vramText.textContent = `${usedGb} / ${totalGb} GB`;
      els.vramFill.style.width = `${pct}%`;
    } else {
      els.vramText.textContent = 'CPU Mode';
      els.vramFill.style.width = '12%';
    }
    if (engStats) {
      if (engStats.mode === 'text' && engStats.tokens_per_sec) {
        els.perfText.textContent = `Tốc độ gần nhất: ${engStats.tokens_per_sec} tok/s`;
      } else if (engStats.mode === 'image' && engStats.last_gen_sec) {
        els.perfText.textContent = `Ảnh gần nhất: ${engStats.last_gen_sec}s`;
      }
      if (els.loraWarningBanner) {
        if (engStats.lora_warning) {
          els.loraWarningBanner.textContent = engStats.lora_warning;
          els.loraWarningBanner.classList.remove('hidden');
        } else {
          els.loraWarningBanner.classList.add('hidden');
        }
      }
    }
  }

  async function pollStats() {
    if (!state.apiKey) return;
    try {
      const resp = await apiFetch('/api/system/stats');
      if (resp.ok) {
        const data = await resp.json();
        updateVramDisplay(data.gpu, data.engine);
      }
    } catch (_) {}
  }

  function bindRangeLabel(inputId, valId, suffix = '') {
    const inp = document.getElementById(inputId);
    const out = document.getElementById(valId);
    if (!inp || !out) return;
    const sync = () => {
      out.textContent = inp.value + suffix;
    };
    inp.addEventListener('input', sync);
    sync();
  }

  function initLoraSliders(loras) {
    if (!loras || !loras.length) return;
    els.loraSlidersList.innerHTML = '';
    loras.forEach((lora) => {
      state.loraWeights[lora.name] = lora.weight;
      const row = document.createElement('div');
      row.className = 'slider-field';
      row.innerHTML = `<label><span>${escapeHtml(lora.name)}</span><span class="mono-val">${lora.weight}</span></label><input type="range" min="0" max="1.5" step="0.05" value="${lora.weight}" />`;
      const range = row.querySelector('input');
      const valSpan = row.querySelector('.mono-val');
      range.addEventListener('input', () => {
        const v = parseFloat(range.value);
        state.loraWeights[lora.name] = v;
        valSpan.textContent = v.toFixed(2);
      });
      els.loraSlidersList.appendChild(row);
    });
  }

  function setInitImage(dataUrl) {
    state.initImageB64 = dataUrl || '';
    if (state.initImageB64) {
      els.initPreviewImg.src = state.initImageB64;
      els.initPreviewWrap.classList.remove('hidden');
      els.maskCanvas.style.backgroundImage = `url(${state.initImageB64})`;
    } else {
      els.initPreviewWrap.classList.add('hidden');
      els.maskCanvas.style.backgroundImage = 'none';
    }
  }

  function loadInitFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setInitImage(String(reader.result || ''));
    reader.readAsDataURL(file);
  }

  function initMaskCanvas() {
    const canvas = els.maskCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const drawAt = (e) => {
      if (!state.maskDrawing) return;
      const rect = canvas.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * canvas.width;
      const y = ((e.clientY - rect.top) / rect.height) * canvas.height;
      const size = parseInt(document.getElementById('param-brush').value, 10) || 24;
      ctx.save();
      if (state.maskTool === 'brush') {
        ctx.globalCompositeOperation = 'source-over';
        ctx.fillStyle = 'rgba(255, 255, 255, 0.85)';
      } else {
        ctx.globalCompositeOperation = 'destination-out';
        ctx.fillStyle = 'rgba(0, 0, 0, 1)';
      }
      ctx.beginPath();
      ctx.arc(x, y, size / 2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };

    canvas.addEventListener('pointerdown', (e) => {
      state.maskDrawing = true;
      drawAt(e);
    });
    window.addEventListener('pointerup', () => {
      state.maskDrawing = false;
    });
    canvas.addEventListener('pointermove', drawAt);
  }

  async function getGalleryBlobUrl(itemId) {
    if (state.galleryBlobUrls[itemId]) return state.galleryBlobUrls[itemId];
    const resp = await apiFetch(`/api/image/gallery/${encodeURIComponent(itemId)}/file`);
    if (!resp.ok) return null;
    const blob = await resp.blob();
    const objUrl = URL.createObjectURL(blob);
    state.galleryBlobUrls[itemId] = objUrl;
    return objUrl;
  }

  async function loadGallery() {
    try {
      const resp = await apiFetch('/api/image/gallery');
      if (!resp.ok) return;
      const data = await resp.json();
      state.galleryItems = data.items || [];
      const activeIds = new Set(state.galleryItems.map((it) => it.id));
      Object.keys(state.galleryBlobUrls).forEach((cachedId) => {
        if (!activeIds.has(cachedId)) {
          URL.revokeObjectURL(state.galleryBlobUrls[cachedId]);
          delete state.galleryBlobUrls[cachedId];
        }
      });
      renderGalleryStrip();
      if (state.galleryItems.length && els.activeImg.classList.contains('hidden')) {
        await showGalleryItem(state.galleryItems[0]);
      }
    } catch (_) {}
  }

  async function showGalleryItem(item) {
    const objUrl = await getGalleryBlobUrl(item.id);
    if (!objUrl) return;
    state.activeGalleryId = item.id;
    els.imagePlaceholder.classList.add('hidden');
    els.activeImg.src = objUrl;
    els.activeImg.classList.remove('hidden');
    els.imgMetaActions.classList.remove('hidden');
    els.activeImgMeta.textContent = `Seed: ${item.seed} · ${item.width}×${item.height}`;
    els.btnDownloadPng.href = objUrl;
    els.btnDownloadPng.download = `${item.id}.png`;
    els.btnReuseSeed.onclick = () => {
      document.getElementById('param-seed').value = item.seed;
      els.imgPrompt.value = item.prompt || '';
      els.imgNegPrompt.value = item.negative_prompt || '';
    };
    els.btnSendToImg2Img.onclick = async () => {
      const blob = await (await fetch(objUrl)).blob();
      const reader = new FileReader();
      reader.onload = () => {
        setInitImage(String(reader.result || ''));
        selectImageTask('img2img');
      };
      reader.readAsDataURL(blob);
    };
    els.btnDeleteImg.onclick = async () => {
      const del = await apiFetch(`/api/image/gallery/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
      if (del.ok) {
        if (state.galleryBlobUrls[item.id]) {
          URL.revokeObjectURL(state.galleryBlobUrls[item.id]);
          delete state.galleryBlobUrls[item.id];
        }
        els.activeImg.classList.add('hidden');
        els.imgMetaActions.classList.add('hidden');
        els.imagePlaceholder.classList.remove('hidden');
        await loadGallery();
      }
    };
  }

  function renderGalleryStrip() {
    els.galleryStrip.innerHTML = '';
    state.galleryItems.forEach((item, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'thumb-btn' + ((state.activeGalleryId ? state.activeGalleryId === item.id : idx === 0) ? ' active' : '');
      btn.title = item.prompt;
      const img = document.createElement('img');
      btn.appendChild(img);
      getGalleryBlobUrl(item.id)
        .then((objUrl) => {
          if (objUrl) img.src = objUrl;
        })
        .catch(() => {});
      btn.addEventListener('click', () => {
        els.galleryStrip.querySelectorAll('.thumb-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        showGalleryItem(item);
      });
      els.galleryStrip.appendChild(btn);
    });
  }

  function selectImageTask(task) {
    state.imgTask = task;
    document.querySelectorAll('.seg-tab').forEach((tab) => {
      tab.classList.toggle('active', tab.dataset.imgTask === task);
    });
    els.img2imgControls.classList.toggle('hidden', task === 'txt2img');
    els.inpaintControls.classList.toggle('hidden', task !== 'inpaint');
  }

  async function sendChatMessage(isRegen = false) {
    const userText = els.chatInput.value.trim();
    if (!isRegen && !userText && !state.visionDataUrl) return;

    if (!isRegen) {
      let content = userText;
      if (state.visionDataUrl) {
        content = [
          { type: 'text', text: userText || 'Mô tả ảnh này' },
          { type: 'image_url', image_url: { url: state.visionDataUrl } },
        ];
      }
      const msgIdx = state.chatHistory.length;
      state.chatHistory.push({ role: 'user', content });
      const userDiv = document.createElement('div');
      userDiv.className = 'msg-row';
      userDiv.dataset.msgIdx = String(msgIdx);
      userDiv.innerHTML = `<div class="msg-user-wrap"><div class="msg-user">${escapeHtml(userText || '[Ảnh đính kèm]')}</div><button type="button" class="btn-ghost edit-msg-btn">Sửa</button></div>`;
      if (els.chatFeed.querySelector('.empty-stage')) els.chatFeed.innerHTML = '';
      els.chatFeed.appendChild(userDiv);
      els.chatInput.value = '';
      state.visionDataUrl = '';
      els.visionPreviewRow.classList.add('hidden');
    } else if (state.chatHistory.length && state.chatHistory[state.chatHistory.length - 1].role === 'assistant') {
      state.chatHistory.pop();
      const rows = els.chatFeed.querySelectorAll('.msg-row');
      if (rows.length) rows[rows.length - 1].remove();
    }

    const aiRow = document.createElement('div');
    aiRow.className = 'msg-row';
    const aiBubble = document.createElement('div');
    aiBubble.className = 'msg-ai';
    aiBubble.innerHTML = '<p>Đang phản hồi...</p>';
    aiRow.appendChild(aiBubble);
    els.chatFeed.appendChild(aiRow);
    els.chatFeed.scrollTop = els.chatFeed.scrollHeight;

    const messages = [];
    const sys = els.sysPrompt.value.trim();
    if (sys) messages.push({ role: 'system', content: sys });
    messages.push(...state.chatHistory);

    state.chatAbort = new AbortController();
    els.btnStopChat.classList.remove('hidden');
    els.btnSendChat.disabled = true;

    let fullContent = '';
    let fullReasoning = '';

    try {
      const resp = await apiFetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: state.chatAbort.signal,
        body: JSON.stringify({
          model: 'default',
          messages,
          stream: true,
          stream_options: { include_usage: true },
          temperature: parseFloat(document.getElementById('param-temp').value),
          top_p: parseFloat(document.getElementById('param-top-p').value),
          top_k: parseInt(document.getElementById('param-top-k').value, 10),
          max_tokens: parseInt(document.getElementById('param-max-tokens').value, 10),
          repeat_penalty: parseFloat(document.getElementById('param-rep').value),
        }),
      });

      if (!resp.ok) {
        let detail = `HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          detail = errJson.error?.message || errJson.detail || detail;
        } catch (_) {}
        throw new Error(detail);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith('data:')) continue;
          const payload = trimmed.slice(5).trim();
          if (payload === '[DONE]') continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed.choices?.[0]?.delta || {};
            if (delta.reasoning_content) fullReasoning += delta.reasoning_content;
            if (delta.content) fullContent += delta.content;
            aiBubble.innerHTML = renderRichContent(fullContent, fullReasoning);
            els.chatFeed.scrollTop = els.chatFeed.scrollHeight;
          } catch (_) {}
        }
      }
      state.chatHistory.push({ role: 'assistant', content: fullContent });
      els.btnRegenChat.classList.remove('hidden');
    } catch (err) {
      if (err.name !== 'AbortError') {
        aiBubble.innerHTML = `<p class="error-text">Lỗi kết nối API: ${escapeHtml(err.message)}</p>`;
      }
    } finally {
      els.btnStopChat.classList.add('hidden');
      els.btnSendChat.disabled = false;
      state.chatAbort = null;
      pollStats();
    }
  }

  function exportMaskBase64() {
    const src = els.maskCanvas;
    const out = document.createElement('canvas');
    out.width = src.width;
    out.height = src.height;
    const octx = out.getContext('2d');
    octx.fillStyle = '#000000';
    octx.fillRect(0, 0, out.width, out.height);
    octx.drawImage(src, 0, 0);
    return out.toDataURL('image/png');
  }

  async function submitImageJob() {
    const prompt = els.imgPrompt.value.trim();
    if (!prompt) return;

    let w = 1024;
    let h = 1024;
    if (els.paramSize.value === 'custom') {
      w = parseInt(document.getElementById('param-custom-w').value, 10) || 1024;
      h = parseInt(document.getElementById('param-custom-h').value, 10) || 1024;
    } else {
      [w, h] = els.paramSize.value.split('x').map((n) => parseInt(n, 10));
    }
    const loras = Object.entries(state.loraWeights).map(([name, scale]) => ({ name, scale }));
    const maskB64 = state.imgTask === 'inpaint' ? exportMaskBase64() : '';

    els.imgErrorBanner.classList.add('hidden');
    els.btnGenerateImg.disabled = true;
    els.imgProgressBar.classList.remove('hidden');
    els.imgProgressFill.style.width = '0%';
    els.imgProgressLabel.textContent = 'Đang đưa vào hàng đợi GPU...';

    try {
      const resp = await apiFetch('/api/image/jobs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          task: state.imgTask,
          prompt,
          negative_prompt: els.imgNegPrompt.value.trim(),
          loras,
          sampler: document.getElementById('param-sampler').value,
          steps: parseInt(document.getElementById('param-steps').value, 10),
          cfg_scale: parseFloat(document.getElementById('param-cfg').value),
          width: w,
          height: h,
          seed: parseInt(document.getElementById('param-seed').value, 10),
          batch_size: parseInt(document.getElementById('param-batch').value, 10),
          init_image_b64: state.initImageB64,
          mask_image_b64: maskB64,
          strength: parseFloat(document.getElementById('param-strength').value),
        }),
      });
      if (!resp.ok) {
        let msg = `Không thể tạo job (HTTP ${resp.status})`;
        try {
          const errData = await resp.json();
          msg = errData.detail?.[0]?.msg || errData.detail || msg;
        } catch (_) {}
        throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
      }
      const job = await resp.json();
      if (!job.job_id) throw new Error('Phản hồi thiếu job_id.');
      state.activeJobId = job.job_id;

      while (true) {
        await new Promise((r) => setTimeout(r, 350));
        const jr = await apiFetch(`/api/image/jobs/${encodeURIComponent(state.activeJobId)}`);
        if (!jr.ok) {
          throw new Error(`Không thể đọc tiến độ (HTTP ${jr.status})`);
        }
        const status = await jr.json();
        const pct = Math.round((status.progress || 0) * 100);
        els.imgProgressFill.style.width = `${pct}%`;
        els.imgProgressLabel.textContent =
          status.status === 'running'
            ? `Bước ${status.step} / ${status.total_steps} (${pct}%)`
            : `Trạng thái: ${status.status}`;

        if (status.status === 'done') {
          await loadGallery();
          if (status.images && status.images.length) {
            await showGalleryItem(status.images[0]);
          }
          break;
        }
        if (status.status === 'cancelled' || status.status === 'error') {
          if (status.error) throw new Error(status.error);
          break;
        }
      }
    } catch (err) {
      els.imgErrorBanner.textContent = `Lỗi tạo ảnh: ${err.message}`;
      els.imgErrorBanner.classList.remove('hidden');
    } finally {
      els.btnGenerateImg.disabled = false;
      els.imgProgressBar.classList.add('hidden');
      state.activeJobId = null;
      pollStats();
    }
  }

  async function bootStudio() {
    if (!state.apiKey) {
      showAuthModal();
      return;
    }
    try {
      const resp = await apiFetch('/api/bootstrap');
      if (!resp.ok) return;
      const data = await resp.json();
      state.bootstrap = data;
      els.authModal.classList.add('hidden');
      els.statusDot.classList.add('ready');
      els.modelTitle.textContent = data.model_id;
      els.modeBadge.textContent = data.mode === 'text' ? 'Chế độ Text (OpenAI/Unsloth)' : `Chế độ Ảnh (${data.model_family.toUpperCase()})`;

      if (data.loras && data.loras.length) {
        els.loraPill.textContent = `${data.loras.length} LoRA`;
        els.loraPill.classList.remove('hidden');
      }

      updateVramDisplay(data.gpu, data.stats);

      if (data.mode === 'text') {
        els.textWorkbench.classList.remove('hidden');
        els.textInspector.classList.remove('hidden');
        els.imageWorkbench.classList.add('hidden');
        els.imageInspector.classList.add('hidden');
        els.unslothUrlBox.textContent = data.unsloth_base_url;
        els.unslothKeyBox.textContent = data.api_key_masked;
        if (data.loras && data.loras.length) {
          els.textLoraCard.classList.remove('hidden');
          els.textLoraList.innerHTML = data.loras
            .map((l) => `<span class="lora-chip">${escapeHtml(l.name)} (${l.weight})</span>`)
            .join('');
        }
        if (data.features?.vision) els.visionUploadLabel.classList.remove('hidden');
      } else {
        els.imageWorkbench.classList.remove('hidden');
        els.imageInspector.classList.remove('hidden');
        els.textWorkbench.classList.add('hidden');
        els.textInspector.classList.add('hidden');
        initLoraSliders(data.loras);
        initMaskCanvas();
        await loadGallery();
      }
    } catch (_) {}
  }

  // Bind Events
  els.authForm.addEventListener('submit', (e) => {
    e.preventDefault();
    const val = els.authInput.value.trim();
    if (!val) return;
    state.apiKey = val;
    localStorage.setItem(STORAGE_KEY, val);
    bootStudio();
  });

  els.btnChangeKey.addEventListener('click', () => showAuthModal());

  function syncRailActive() {
    const collapsed = els.shell.classList.contains('inspector-collapsed');
    document.querySelector('[data-rail-tab="workspace"]')?.classList.toggle('active', collapsed);
    document.querySelector('[data-rail-tab="inspector"]')?.classList.toggle('active', !collapsed);
  }

  els.btnToggleInspector.addEventListener('click', () => {
    const collapsed = els.shell.classList.toggle('inspector-collapsed');
    els.btnToggleInspector.textContent = collapsed ? 'Hiện thông số' : 'Ẩn thông số';
    syncRailActive();
  });

  document.querySelectorAll('[data-rail-tab]').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.railTab === 'inspector') {
        els.btnToggleInspector.click();
      } else if (btn.dataset.railTab === 'workspace') {
        if (els.shell.classList.contains('inspector-collapsed')) {
          els.shell.classList.remove('inspector-collapsed');
          els.btnToggleInspector.textContent = 'Ẩn thông số';
        }
        document.querySelectorAll('.rail-btn[data-rail-tab]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      }
    });
  });

  els.chatForm.addEventListener('submit', (e) => {
    e.preventDefault();
    sendChatMessage(false);
  });

  els.chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendChatMessage(false);
    }
  });

  els.btnStopChat.addEventListener('click', () => {
    if (state.chatAbort) state.chatAbort.abort();
  });

  els.btnRegenChat.addEventListener('click', () => sendChatMessage(true));

  els.chatFeed.addEventListener('click', (e) => {
    const copyBtn = e.target.closest('.copy-code-btn');
    if (copyBtn) {
      const code = copyBtn.closest('.code-wrap')?.querySelector('code')?.textContent || '';
      navigator.clipboard.writeText(code).then(() => {
        copyBtn.textContent = 'Đã chép';
        setTimeout(() => { copyBtn.textContent = 'Sao chép'; }, 1400);
      }).catch(() => {
        copyBtn.textContent = 'Không chép được';
        setTimeout(() => { copyBtn.textContent = 'Sao chép'; }, 1500);
      });
      return;
    }

    const editBtn = e.target.closest('.edit-msg-btn');
    if (editBtn) {
      const row = editBtn.closest('.msg-row');
      const idx = parseInt(row?.dataset.msgIdx || '-1', 10);
      if (idx >= 0 && state.chatHistory[idx]) {
        const entry = state.chatHistory[idx].content;
        els.chatInput.value = typeof entry === 'string' ? entry : (entry?.[0]?.text || '');
        state.chatHistory = state.chatHistory.slice(0, idx);
        while (row && row.nextSibling) row.nextSibling.remove();
        if (row) row.remove();
        els.chatInput.focus();
      }
    }
  });

  els.visionFileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.visionDataUrl = String(reader.result || '');
      els.visionPreviewImg.src = state.visionDataUrl;
      els.visionPreviewRow.classList.remove('hidden');
    };
    reader.readAsDataURL(file);
  });

  els.btnClearVision.addEventListener('click', () => {
    state.visionDataUrl = '';
    els.visionPreviewRow.classList.add('hidden');
  });

  els.btnCopyUnsloth.addEventListener('click', () => {
    const text = `Base URL: ${els.unslothUrlBox.textContent}\nAPI Key: ${state.apiKey}`;
    navigator.clipboard.writeText(text).then(() => {
      els.btnCopyUnsloth.textContent = 'Đã chép';
      setTimeout(() => { els.btnCopyUnsloth.textContent = 'Sao chép cho Unsloth'; }, 1500);
    }).catch(() => {
      els.unslothTestStatus.textContent = 'Trình duyệt chặn clipboard, hãy bôi đen và chép thủ công.';
    });
  });

  els.btnTestUnsloth.addEventListener('click', async () => {
    els.unslothTestStatus.textContent = 'Đang gọi /v1/models...';
    try {
      const r = await apiFetch('/v1/models');
      const d = await r.json();
      els.unslothTestStatus.textContent = `Kết nối tốt (${d.data?.[0]?.id || 'OK'})`;
    } catch (err) {
      els.unslothTestStatus.textContent = `Lỗi: ${err.message}`;
    }
  });

  document.querySelectorAll('.seg-tab').forEach((tab) => {
    tab.addEventListener('click', () => selectImageTask(tab.dataset.imgTask));
  });

  els.initImageInput.addEventListener('change', (e) => {
    loadInitFile(e.target.files?.[0]);
  });

  if (els.initDropzone) {
    els.initDropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      els.initDropzone.classList.add('drag-over');
    });
    els.initDropzone.addEventListener('dragleave', () => {
      els.initDropzone.classList.remove('drag-over');
    });
    els.initDropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      els.initDropzone.classList.remove('drag-over');
      loadInitFile(e.dataTransfer?.files?.[0]);
    });
  }

  if (els.btnClearInitImg) {
    els.btnClearInitImg.addEventListener('click', () => setInitImage(''));
  }

  els.paramSize.addEventListener('change', () => {
    els.customSizeRow.classList.toggle('hidden', els.paramSize.value !== 'custom');
  });

  document.getElementById('btn-mask-brush').addEventListener('click', (e) => {
    state.maskTool = 'brush';
    e.target.classList.add('active-tool');
    document.getElementById('btn-mask-eraser').classList.remove('active-tool');
  });
  document.getElementById('btn-mask-eraser').addEventListener('click', (e) => {
    state.maskTool = 'eraser';
    e.target.classList.add('active-tool');
    document.getElementById('btn-mask-brush').classList.remove('active-tool');
  });
  document.getElementById('btn-mask-clear').addEventListener('click', () => {
    const ctx = els.maskCanvas.getContext('2d');
    ctx.clearRect(0, 0, els.maskCanvas.width, els.maskCanvas.height);
  });

  els.imageForm.addEventListener('submit', (e) => {
    e.preventDefault();
    submitImageJob();
  });

  els.btnCancelImg.addEventListener('click', async () => {
    if (state.activeJobId) {
      await apiFetch(`/api/image/jobs/${encodeURIComponent(state.activeJobId)}/cancel`, { method: 'POST' });
    }
  });

  bindRangeLabel('param-temp', 'val-temp');
  bindRangeLabel('param-top-p', 'val-top-p');
  bindRangeLabel('param-top-k', 'val-top-k');
  bindRangeLabel('param-max-tokens', 'val-max-tokens');
  bindRangeLabel('param-rep', 'val-rep');
  bindRangeLabel('param-strength', 'val-strength');
  bindRangeLabel('param-brush', 'val-brush', ' px');
  bindRangeLabel('param-steps', 'val-steps');
  bindRangeLabel('param-cfg', 'val-cfg');

  state.apiKey = extractHashKey();
  bootStudio();
  setInterval(pollStats, 3500);
})();

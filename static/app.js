/* ============================================================
   AuraGuard AI — Voice Deepfake Detector  |  app.js
   ============================================================ */

(function () {
    'use strict';

    /* ── DOM References ─────────────────────────────────────── */
    const chipStacking   = document.getElementById('chip-stacking');
    const chipCnn        = document.getElementById('chip-cnn');

    // Tabs
    const tabBtns        = document.querySelectorAll('.tab');
    const paneRecord     = document.getElementById('pane-record');
    const paneUpload     = document.getElementById('pane-upload');

    // Record pane
    const canvas         = document.getElementById('waveform-canvas');
    const ctx2d          = canvas.getContext('2d');
    const vizHint        = document.getElementById('viz-hint');
    const timerBadge     = document.getElementById('timer-badge');
    const recordBtn      = document.getElementById('record-btn');
    const recordBtnLabel = document.getElementById('record-btn-label');
    const recSvgMic      = document.getElementById('rec-svg-mic');
    const recSvgStop     = document.getElementById('rec-svg-stop');

    // Upload pane
    const dropZone       = document.getElementById('drop-zone');
    const browseBtn      = document.getElementById('browse-btn');
    const fileInput      = document.getElementById('file-input');
    const fileCard       = document.getElementById('file-card');
    const fileCardName   = document.getElementById('file-card-name');
    const fileCardSize   = document.getElementById('file-card-size');
    const fileCardRemove = document.getElementById('file-card-remove');

    // Preview & Analyze
    const previewRow     = document.getElementById('preview-row');
    const audioPreview   = document.getElementById('audio-preview');
    const analyzeBtn     = document.getElementById('analyze-btn');

    // Results
    const idleState      = document.getElementById('idle-state');
    const loadingState   = document.getElementById('loading-state');
    const resultState    = document.getElementById('result-state');

    const verdictBanner  = document.getElementById('verdict-banner');
    const verdictIcon    = document.getElementById('verdict-icon');
    const verdictLabel   = document.getElementById('verdict-label');
    const verdictSublabel= document.getElementById('verdict-sublabel');

    const gaugeArc       = document.getElementById('gauge-arc');
    const gaugePct       = document.getElementById('gauge-pct');

    const stackingBadge  = document.getElementById('stacking-badge');
    const stackingBar    = document.getElementById('stacking-bar');
    const stackingConf   = document.getElementById('stacking-conf-text');

    const cnnBadge       = document.getElementById('cnn-badge');
    const cnnBar         = document.getElementById('cnn-bar');
    const cnnConf        = document.getElementById('cnn-conf-text');

    const tfNotice       = document.getElementById('tf-notice');
    const reanalyzeBtn   = document.getElementById('reanalyze-btn');

    /* ── State ───────────────────────────────────────────────── */
    let currentTab   = 'record';
    let audioBlob    = null;
    let isRecording  = false;

    // Recording internals
    let audioCtx, analyserNode, micStream, scriptProc, micSource;
    let leftChannel  = [];
    let recLength    = 0;
    let sampleRate   = 44100;
    const BUFFER     = 2048;
    const MAX_SEC    = 30;

    let timerInterval = null;
    let startTime     = 0;

    // idle wave animation frame
    let idleAnimId = null;

    /* ── Canvas resize ───────────────────────────────────────── */
    function resizeCanvas() {
        const dpr = window.devicePixelRatio || 1;
        canvas.width  = canvas.offsetWidth  * dpr;
        canvas.height = canvas.offsetHeight * dpr;
        ctx2d.scale(dpr, dpr);
    }
    resizeCanvas();
    window.addEventListener('resize', resizeCanvas);

    /* ── Idle wave ───────────────────────────────────────────── */
    function drawIdleWave() {
        if (isRecording) return;
        const w = canvas.offsetWidth;
        const h = canvas.offsetHeight;
        ctx2d.clearRect(0, 0, w, h);

        ctx2d.lineWidth   = 1.5;
        ctx2d.strokeStyle = 'rgba(124, 58, 237, 0.15)';
        ctx2d.beginPath();
        const t = Date.now() * 0.002;
        for (let x = 0; x <= w; x++) {
            const y = h / 2 + Math.sin(x * 0.03 + t) * 5
                             + Math.sin(x * 0.015 + t * 0.7) * 3;
            x === 0 ? ctx2d.moveTo(x, y) : ctx2d.lineTo(x, y);
        }
        ctx2d.stroke();
        idleAnimId = requestAnimationFrame(drawIdleWave);
    }
    drawIdleWave();

    /* ── Live waveform ───────────────────────────────────────── */
    function drawLiveWave() {
        if (!isRecording) return;
        const w = canvas.offsetWidth;
        const h = canvas.offsetHeight;
        const buf = new Uint8Array(analyserNode.frequencyBinCount);
        analyserNode.getByteTimeDomainData(buf);

        ctx2d.clearRect(0, 0, w, h);

        const grad = ctx2d.createLinearGradient(0, 0, w, 0);
        grad.addColorStop(0,   '#7c3aed');
        grad.addColorStop(0.5, '#a855f7');
        grad.addColorStop(1,   '#ec4899');

        ctx2d.lineWidth   = 2.5;
        ctx2d.strokeStyle = grad;
        ctx2d.shadowBlur  = 12;
        ctx2d.shadowColor = 'rgba(168, 85, 247, 0.6)';
        ctx2d.beginPath();

        const slice = w / buf.length;
        let x = 0;
        for (let i = 0; i < buf.length; i++) {
            const y = (buf[i] / 128) * h / 2;
            i === 0 ? ctx2d.moveTo(x, y) : ctx2d.lineTo(x, y);
            x += slice;
        }
        ctx2d.lineTo(w, h / 2);
        ctx2d.stroke();
        ctx2d.shadowBlur = 0;

        requestAnimationFrame(drawLiveWave);
    }

    /* ── Recording ───────────────────────────────────────────── */
    async function startRecording() {
        leftChannel = [];
        recLength   = 0;

        try {
            micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } catch (err) {
            vizHint.querySelector('span').textContent = 'Microphone permission denied.';
            return;
        }

        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        audioCtx    = new AudioCtx();
        sampleRate  = audioCtx.sampleRate;

        analyserNode = audioCtx.createAnalyser();
        analyserNode.fftSize = 1024;

        micSource = audioCtx.createMediaStreamSource(micStream);
        scriptProc = audioCtx.createScriptProcessor(BUFFER, 1, 1);

        scriptProc.onaudioprocess = (e) => {
            leftChannel.push(new Float32Array(e.inputBuffer.getChannelData(0)));
            recLength += BUFFER;
        };

        micSource.connect(analyserNode);
        micSource.connect(scriptProc);
        scriptProc.connect(audioCtx.destination);

        isRecording = true;
        cancelAnimationFrame(idleAnimId);
        ctx2d.shadowBlur = 0;

        // UI updates
        recordBtn.classList.add('is-recording');
        recordBtnLabel.textContent = 'Stop Recording';
        recSvgMic.classList.add('hidden');
        recSvgStop.classList.remove('hidden');
        vizHint.classList.add('hidden');

        startTime = Date.now();
        timerInterval = setInterval(() => {
            const s  = Math.floor((Date.now() - startTime) / 1000);
            const mm = String(Math.floor(s / 60)).padStart(2, '0');
            const ss = String(s % 60).padStart(2, '0');
            timerBadge.textContent = `${mm}:${ss}`;
            if (s >= MAX_SEC) stopRecording();
        }, 1000);

        drawLiveWave();
    }

    function stopRecording() {
        if (!isRecording) return;
        isRecording = false;
        clearInterval(timerInterval);

        scriptProc.disconnect();
        micSource.disconnect();
        micStream.getTracks().forEach(t => t.stop());
        audioCtx.close();

        // Encode WAV
        const samples = flattenBuffers(leftChannel, recLength);
        audioBlob = encodePCMtoWAV(samples, sampleRate);

        const url = URL.createObjectURL(audioBlob);
        audioPreview.src = url;
        previewRow.classList.remove('hidden');
        analyzeBtn.disabled = false;

        // Reset record button UI
        recordBtn.classList.remove('is-recording');
        recordBtnLabel.textContent = 'Start Recording';
        recSvgMic.classList.remove('hidden');
        recSvgStop.classList.add('hidden');
        vizHint.classList.remove('hidden');
        vizHint.querySelector('span').textContent = 'Voice captured — ready to analyze';

        drawIdleWave();
    }

    recordBtn.addEventListener('click', () => {
        isRecording ? stopRecording() : startRecording();
    });

    /* ── WAV encoder ─────────────────────────────────────────── */
    function flattenBuffers(bufs, len) {
        const out = new Float32Array(len);
        let off = 0;
        bufs.forEach(b => { out.set(b, off); off += b.length; });
        return out;
    }

    function encodePCMtoWAV(samples, sr) {
        const buf  = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buf);
        const wStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };

        wStr(0,  'RIFF');
        view.setUint32(4,  36 + samples.length * 2, true);
        wStr(8,  'WAVE');
        wStr(12, 'fmt ');
        view.setUint32(16, 16,   true);
        view.setUint16(20, 1,    true);   // PCM
        view.setUint16(22, 1,    true);   // mono
        view.setUint32(24, sr,   true);
        view.setUint32(28, sr*2, true);
        view.setUint16(32, 2,    true);
        view.setUint16(34, 16,   true);
        wStr(36, 'data');
        view.setUint32(40, samples.length * 2, true);

        let idx = 44;
        samples.forEach(s => {
            const v = Math.max(-1, Math.min(1, s));
            view.setInt16(idx, v < 0 ? v * 0x8000 : v * 0x7FFF, true);
            idx += 2;
        });
        return new Blob([view], { type: 'audio/wav' });
    }

    /* ── Tab switching ───────────────────────────────────────── */
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;
            if (tab === currentTab) return;
            currentTab = tab;

            tabBtns.forEach(b => b.classList.toggle('active', b.dataset.tab === tab));
            paneRecord.classList.toggle('active', tab === 'record');
            paneUpload.classList.toggle('active', tab === 'upload');

            resetInput();
        });
    });

    function resetInput() {
        audioBlob = null;
        analyzeBtn.disabled = true;
        previewRow.classList.add('hidden');
        audioPreview.src = '';

        if (isRecording) stopRecording();
        timerBadge.textContent = '00:00';
        vizHint.querySelector('span').textContent = 'Click Record to start';
        vizHint.classList.remove('hidden');

        fileInput.value = '';
        fileCard.classList.add('hidden');
        dropZone.classList.remove('hidden');
    }

    /* ── Upload / drag-and-drop ─────────────────────────────── */
    browseBtn.addEventListener('click', (e) => { e.stopPropagation(); fileInput.click(); });
    dropZone.addEventListener('click', () => fileInput.click());

    ['dragenter', 'dragover'].forEach(ev => {
        dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.add('over'); });
    });
    ['dragleave', 'drop'].forEach(ev => {
        dropZone.addEventListener(ev, e => { e.preventDefault(); dropZone.classList.remove('over'); });
    });
    dropZone.addEventListener('drop', e => {
        const file = e.dataTransfer.files[0];
        if (file) handleFile(file);
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files[0]) handleFile(fileInput.files[0]);
    });

    function handleFile(file) {
        if (!file.type.startsWith('audio/') && !/\.(wav|mp3|ogg|m4a|flac|aac)$/i.test(file.name)) {
            alert('Please select a valid audio file (WAV, MP3, OGG, M4A, FLAC).');
            return;
        }
        audioBlob = file;
        fileCardName.textContent = file.name;
        fileCardSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';
        dropZone.classList.add('hidden');
        fileCard.classList.remove('hidden');

        audioPreview.src = URL.createObjectURL(file);
        previewRow.classList.remove('hidden');
        analyzeBtn.disabled = false;
    }

    fileCardRemove.addEventListener('click', () => {
        resetInput();
        // Make sure the upload pane is showing the drop zone
        fileCard.classList.add('hidden');
        dropZone.classList.remove('hidden');
    });

    /* ── Analyze ─────────────────────────────────────────────── */
    analyzeBtn.addEventListener('click', runAnalysis);
    reanalyzeBtn.addEventListener('click', () => {
        showState('idle');
        resetInput();
        // Switch back to the current tab's input
    });

    async function runAnalysis() {
        if (!audioBlob) return;

        showState('loading');
        analyzeBtn.disabled = true;

        const form = new FormData();
        const fileName = audioBlob.name || 'recording.wav';
        form.append('file', audioBlob, fileName);

        try {
            const resp = await fetch('/predict', { method: 'POST', body: form });
            const data = await resp.json();

            if (data.error) {
                alert('Server error: ' + data.error);
                showState('idle');
            } else {
                renderResults(data);
                showState('result');
            }
        } catch (err) {
            console.error(err);
            alert('Cannot connect to server. Is python main.py running?');
            showState('idle');
        } finally {
            analyzeBtn.disabled = false;
        }
    }

    /* ── Render results ─────────────────────────────────────── */
    function renderResults(data) {
        const isFake   = data.final_verdict === 'SPOOFED';
        const confPct  = data.confidence_pct ?? 85;   // fallback
        const stackRes = data.stacking_result;
        const stackConf= data.stacking_confidence ?? confPct;
        const hfRes    = data.hf_result;             // 'REAL'|'FAKE'|'DISABLED'
        const hfConf   = data.hf_confidence ?? confPct;

        /* ─ Verdict banner ─ */
        verdictBanner.className = 'verdict-banner ' + (isFake ? 'fake' : 'real');

        if (isFake) {
            verdictIcon.innerHTML = svgAlert();
            verdictLabel.textContent    = 'SPOOFED / FAKE VOICE';
            verdictSublabel.textContent = 'Synthetic artifacts detected in the voice signal.';
        } else {
            verdictIcon.innerHTML = svgCheck();
            verdictLabel.textContent    = 'BONA FIDE / REAL VOICE';
            verdictSublabel.textContent = 'No deepfake signatures detected. Voice appears authentic.';
        }

        /* ─ Gauge ─ */
        const circumference = 314; // 2π×50
        const offset = circumference - (circumference * confPct / 100);
        gaugeArc.style.strokeDashoffset = offset;
        gaugeArc.style.stroke = isFake
            ? 'url(#gauge-grad-fake)'
            : 'url(#gauge-grad-real)';
        gaugePct.textContent = confPct.toFixed(1) + '%';

        /* ─ Stacking score ─ */
        const sIsFake = stackRes === 'FAKE';
        stackingBadge.textContent = stackRes;
        stackingBadge.className   = 'score-verdict ' + (sIsFake ? 'v-fake' : 'v-real');
        stackingBar.className     = 'score-bar-fill ' + (sIsFake ? 'fake' : 'real');
        // animate after a small tick
        setTimeout(() => { stackingBar.style.width = Math.min(stackConf, 100).toFixed(1) + '%'; }, 60);
        stackingConf.textContent = stackConf.toFixed(1) + '%';

        /* ─ HF Wav2Vec2 score ─ */
        if (hfRes === 'DISABLED') {
            cnnBadge.textContent = 'LOADING';
            cnnBadge.className   = 'score-verdict v-off';
            cnnBar.className     = 'score-bar-fill off';
            setTimeout(() => { cnnBar.style.width = '30%'; }, 60);
            cnnConf.textContent  = 'Not loaded';
            tfNotice.classList.remove('hidden');
        } else {
            const hIsFake = hfRes === 'FAKE';
            cnnBadge.textContent = hfRes;
            cnnBadge.className   = 'score-verdict ' + (hIsFake ? 'v-fake' : 'v-real');
            cnnBar.className     = 'score-bar-fill ' + (hIsFake ? 'fake' : 'real');
            setTimeout(() => { cnnBar.style.width = hfConf.toFixed(1) + '%'; }, 60);
            cnnConf.textContent  = hfConf.toFixed(1) + '%';
            tfNotice.classList.add('hidden');
        }
    }

    /* ── Show/hide states ────────────────────────────────────── */
    function showState(s) {
        idleState.classList.toggle('hidden',    s !== 'idle');
        loadingState.classList.toggle('hidden', s !== 'loading');
        resultState.classList.toggle('hidden',  s !== 'result');
    }

    /* ── SVG icons (inline) ──────────────────────────────────── */
    function svgCheck() {
        return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"
                     stroke-linecap="round" stroke-linejoin="round" width="22" height="22">
                    <polyline points="20 6 9 17 4 12"/>
                </svg>`;
    }
    function svgAlert() {
        return `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"
                     stroke-linecap="round" stroke-linejoin="round" width="22" height="22">
                    <path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/>
                    <line x1="12" y1="9" x2="12" y2="13"/>
                    <line x1="12" y1="17" x2="12.01" y2="17"/>
                </svg>`;
    }

    /* ── Server Status ───────────────────────────────────────── */
    async function checkStatus() {
        try {
            const resp = await fetch('/status');
            const data = await resp.json();

            setChip(chipStacking, data.stacking_loaded);
            setChip(chipCnn, data.hf_model_loaded);

            if (!data.hf_model_loaded) {
                tfNotice.classList.remove('hidden');
            } else {
                tfNotice.classList.add('hidden');
            }
        } catch (e) {
            chipStacking.classList.add('off');
            chipCnn.classList.add('off');
        }
    }

    function setChip(el, loaded) {
        el.classList.remove('ok', 'off');
        el.classList.add(loaded ? 'ok' : 'off');
    }

    checkStatus();
    // Refresh status every 30 seconds
    setInterval(checkStatus, 30000);

})();

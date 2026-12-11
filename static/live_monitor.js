document.addEventListener("DOMContentLoaded", () => {
    const viewport = document.getElementById("monitorViewport");
    const video = document.getElementById("monitorVideo");
    const overlay = document.getElementById("monitorOverlay");
    const canvas = document.getElementById("monitorCanvas");
    const statusBadge = document.getElementById("monitorStatusBadge");
    const feedList = document.getElementById("monitorFeedList");
    const emptyState = document.getElementById("monitorEmptyState");
    const flashOverlay = document.getElementById("alertFlashOverlay");
    const confidenceSlider = document.getElementById("confidenceSlider");
    const confidenceValue = document.getElementById("confidenceValue");

    if (!viewport || !video || !overlay || !canvas) return;

    const intervalMs = parseInt(viewport.dataset.intervalMs || "800", 10);
    const modelReady = viewport.dataset.modelReady === "true";
    const sessionId = crypto.randomUUID();
    const MAX_FEED_ITEMS = 10;
    const ALERT_COOLDOWN_MS = 5000;
    let inFlight = false;
    let confidenceThreshold = confidenceSlider ? parseInt(confidenceSlider.value, 10) / 100 : 0.6;
    let alertActive = false;
    let lastAlertAt = 0;
    let audioCtx = null;

    if (confidenceSlider && confidenceValue) {
        confidenceSlider.addEventListener("input", () => {
            confidenceValue.textContent = confidenceSlider.value;
            confidenceThreshold = parseInt(confidenceSlider.value, 10) / 100;
        });
    }

    // Browsers block audio autoplay until a user gesture occurs. Unlock the
    // synthesized AudioContext on the first user interaction (e.g. camera
    // permission click or page click) so later dog-alert alarms are not blocked.
    function unlockAudio() {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        if (!AudioCtx) return;
        if (!audioCtx) {
            audioCtx = new AudioCtx();
        }
        if (audioCtx.state === "suspended") {
            audioCtx.resume().catch(() => {});
        }
    }
    document.addEventListener("click", unlockAudio, { once: true });

    function playAlertTone() {
        unlockAudio();
        if (!audioCtx) return;
        try {
            const osc = audioCtx.createOscillator();
            const gain = audioCtx.createGain();
            osc.type = "square";
            osc.frequency.setValueAtTime(880, audioCtx.currentTime);
            gain.gain.setValueAtTime(0.15, audioCtx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.35);
            osc.connect(gain);
            gain.connect(audioCtx.destination);
            osc.start();
            osc.stop(audioCtx.currentTime + 0.35);
        } catch (err) {
            console.warn("Alert audio playback failed:", err);
        }
    }

    function triggerCrimsonFlash() {
        if (!flashOverlay) return;
        flashOverlay.style.transition = "opacity 150ms ease-in";
        flashOverlay.style.opacity = "1";
        setTimeout(() => {
            flashOverlay.style.transition = "opacity 500ms ease-out";
            flashOverlay.style.opacity = "0";
        }, 250);
    }

    function clearOverlay() {
        const ctx = overlay.getContext("2d");
        if (ctx) {
            ctx.clearRect(0, 0, overlay.width, overlay.height);
        }
    }

    function drawDetectionBox(box, species, confidence) {
        overlay.width = video.videoWidth || overlay.clientWidth;
        overlay.height = video.videoHeight || overlay.clientHeight;
        const ctx = overlay.getContext("2d");
        if (!ctx) return;

        ctx.clearRect(0, 0, overlay.width, overlay.height);
        const [x, y, w, h] = box;

        ctx.strokeStyle = "#00ff9d";
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);

        const label = `${species} (${(confidence * 100).toFixed(1)}%)`;
        ctx.font = "bold 14px monospace";
        const textWidth = ctx.measureText(label).width;
        const labelY = Math.max(22, y - 6);

        ctx.fillStyle = "rgba(10, 12, 14, 0.8)";
        ctx.fillRect(x, labelY - 18, textWidth + 12, 22);
        ctx.fillStyle = "#00ff9d";
        ctx.fillText(label, x + 6, labelY - 3);
    }

    function appendLoggedDetection(species, confidence) {
        if (emptyState && emptyState.parentNode) {
            emptyState.remove();
        }
        const item = document.createElement("li");
        item.style.cssText = "padding: 0.6rem 0.85rem; background: rgba(255,255,255,0.04); border: 1px solid rgba(0,255,157,0.2); border-radius: 8px; display: flex; justify-content: space-between; font-size: 0.875rem;";
        const timeStr = new Date().toLocaleTimeString();
        item.innerHTML = `<span><strong>${species}</strong> · ${(confidence * 100).toFixed(1)}%</span><span style="color: var(--text-muted); font-family: monospace;">${timeStr}</span>`;
        feedList.prepend(item);

        while (feedList.children.length > MAX_FEED_ITEMS) {
            feedList.removeChild(feedList.lastElementChild);
        }
    }

    async function pollFrame() {
        if (!modelReady || inFlight || video.readyState < 2 || !video.videoWidth) {
            return;
        }
        inFlight = true;
        try {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            const ctx = canvas.getContext("2d");
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = canvas.toDataURL("image/jpeg", 0.85);

            const res = await fetch("/api/motion_frame", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    session_id: sessionId,
                    image: imageData,
                    confidence_threshold: confidenceThreshold,
                }),
            });
            if (!res.ok) return;

            const data = await res.json();
            if (data.motion_detected && data.box) {
                drawDetectionBox(data.box, data.species || "unknown", data.confidence || 0);
                if (data.logged) {
                    appendLoggedDetection(data.species, data.confidence);
                }
                if (data.is_alert) {
                    const now = Date.now();
                    if (!alertActive || (now - lastAlertAt) >= ALERT_COOLDOWN_MS) {
                        playAlertTone();
                        triggerCrimsonFlash();
                        alertActive = true;
                        lastAlertAt = now;
                    }
                } else {
                    alertActive = false;
                }
            } else {
                alertActive = false;
                clearOverlay();
            }
        } catch (err) {
            console.warn("Live monitor poll error:", err);
        } finally {
            inFlight = false;
        }
    }

    async function startCamera() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            if (statusBadge) statusBadge.textContent = "CAMERA API UNAVAILABLE";
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
                audio: false,
            });
            video.srcObject = stream;
            await video.play();
            setInterval(pollFrame, intervalMs);
        } catch (err) {
            console.warn("Camera access denied or unavailable:", err);
            if (statusBadge) statusBadge.textContent = "CAMERA UNAVAILABLE";
        }
    }

    startCamera();
});

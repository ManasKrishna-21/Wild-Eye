/**
 * WildEye Live Scan HUD Controller
 *
 * Implements:
 * - 4 independent L-shaped corner brackets that snap/resize with trailing glow
 * - Floating mono green telemetry readouts with typewriter-in effect
 * - Match sequence: bracket sharp scale pulse (~150ms), vertical laser scanline sweep,
 *   tactical synthesized audio chirp, haptic vibration
 * - Post-capture slide-up bottom sheet with complete taxonomy dossier
 * - Built-in simulation fallback stream for headless or camera-less environments
 */

const video = document.getElementById('hudVideo');
const canvas = document.getElementById('hudCanvas');
const simCanvas = document.getElementById('hudSimCanvas');
const captureBtn = document.getElementById('hudCaptureBtn');
const captureBtnLabel = document.getElementById('captureBtnLabel');
const simToggleBtn = document.getElementById('simModeToggleBtn');
const audioToggleBtn = document.getElementById('audioToggleBtn');

const trackingBox = document.getElementById('hudTrackingBox');
const floatingReadout = document.getElementById('hudFloatingReadout');
const line1 = document.getElementById('typewriterLine1');
const line2 = document.getElementById('typewriterLine2');
const line3 = document.getElementById('typewriterLine3');
const scanline = document.getElementById('hudScanline');
const bottomSheet = document.getElementById('hudBottomSheet');

let audioEnabled = true;
let isSimulating = false;
let simInterval = null;
let currentStream = null;
let currentMatchData = null;

// Initialize Web Audio Context for tactical feedback
let audioCtx = null;
function playTacticalChirp() {
    if (!audioEnabled) return;
    try {
        if (!audioCtx) {
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }
        if (audioCtx.state === 'suspended') {
            audioCtx.resume();
        }
        const osc = audioCtx.createOscillator();
        const gain = audioCtx.createGain();

        osc.type = 'sine';
        osc.frequency.setValueAtTime(880, audioCtx.currentTime); // A5
        osc.frequency.exponentialRampToValueAtTime(1760, audioCtx.currentTime + 0.12); // sweep to A6

        gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.15);

        osc.connect(gain);
        gain.connect(audioCtx.destination);

        osc.start();
        osc.stop(audioCtx.currentTime + 0.15);
    } catch (e) {
        // Audio error silently handled
    }
}

// Audio Toggle Button
if (audioToggleBtn) {
    audioToggleBtn.addEventListener('click', () => {
        audioEnabled = !audioEnabled;
        audioToggleBtn.querySelector('span').textContent = `AUDIO: ${audioEnabled ? 'ON' : 'OFF'}`;
        if (audioEnabled) playTacticalChirp();
    });
}

// Camera initialization
function initCamera() {
    navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } } })
        .then(stream => {
            currentStream = stream;
            video.srcObject = stream;
            video.style.display = 'block';
            if (simCanvas) simCanvas.style.display = 'none';
            isSimulating = false;
            updateStatusText("CAMERA STREAM ACTIVE · 30 FPS");
        })
        .catch(err => {
            console.warn("Webcam unavailable, initiating tactical simulation mode:", err.message);
            activateSimulationMode();
        });
}

// Tactical Simulation Mode
function activateSimulationMode() {
    isSimulating = true;
    if (currentStream) {
        currentStream.getTracks().forEach(t => t.stop());
    }
    video.style.display = 'none';
    if (simCanvas) {
        simCanvas.style.display = 'block';
        startSimulationLoop();
    }
    updateStatusText("SIMULATION MODE · WILDLIFE RADAR");
    if (simToggleBtn) {
        simToggleBtn.querySelector('span').textContent = "SWITCH TO CAMERA";
    }
}

// Toggle between camera and simulation
if (simToggleBtn) {
    simToggleBtn.addEventListener('click', () => {
        if (isSimulating) {
            initCamera();
            simToggleBtn.querySelector('span').textContent = "DEMO SIMULATION";
        } else {
            activateSimulationMode();
        }
    });
}

// Render dynamic simulation scene onto canvas
function startSimulationLoop() {
    if (simInterval) clearInterval(simInterval);
    const ctx = simCanvas.getContext('2d');

    let x = 300, y = 200, dx = 1.5, dy = 1;
    simInterval = setInterval(() => {
        simCanvas.width = window.innerWidth;
        simCanvas.height = window.innerHeight;

        // Dark forest-night backdrop
        ctx.fillStyle = '#080C09';
        ctx.fillRect(0, 0, simCanvas.width, simCanvas.height);

        // Subtle topographic grid
        ctx.strokeStyle = 'rgba(15, 107, 74, 0.12)';
        ctx.lineWidth = 1;
        for (let i = 0; i < simCanvas.width; i += 60) {
            ctx.beginPath();
            ctx.moveTo(i, 0);
            ctx.lineTo(i, simCanvas.height);
            ctx.stroke();
        }
        for (let j = 0; j < simCanvas.height; j += 60) {
            ctx.beginPath();
            ctx.moveTo(0, j);
            ctx.lineTo(simCanvas.width, j);
            ctx.stroke();
        }

        // Draw animated target silhouette
        x += dx;
        y += dy;
        if (x < 150 || x > simCanvas.width - 250) dx = -dx;
        if (y < 120 || y > simCanvas.height - 250) dy = -dy;

        // Target thermal signature
        const radGrd = ctx.createRadialGradient(x, y, 10, x, y, 90);
        radGrd.addColorStop(0, 'rgba(57, 255, 136, 0.25)');
        radGrd.addColorStop(0.5, 'rgba(15, 107, 74, 0.15)');
        radGrd.addColorStop(1, 'transparent');
        ctx.fillStyle = radGrd;
        ctx.beginPath();
        ctx.arc(x, y, 90, 0, Math.PI * 2);
        ctx.fill();

        // Target center identifier
        ctx.strokeStyle = 'rgba(57, 255, 136, 0.4)';
        ctx.strokeRect(x - 40, y - 40, 80, 80);

        // Smoothly adjust tracking box position slightly towards simulated target
        const boxX = x;
        const boxY = y;
        trackingBox.style.left = `${boxX}px`;
        trackingBox.style.top = `${boxY}px`;
    }, 40);
}

function updateStatusText(txt) {
    const pill = document.getElementById('hudStatusPill');
    if (pill) {
        pill.innerHTML = `<span class="beacon-dot"></span><span>${txt}</span>`;
    }
}

// Typewriter Effect Function
function typeWriter(element, text, speed = 25) {
    return new Promise(resolve => {
        element.textContent = '';
        element.style.display = 'block';
        let idx = 0;
        function charStep() {
            if (idx < text.length) {
                element.textContent += text.charAt(idx);
                idx++;
                setTimeout(charStep, speed);
            } else {
                resolve();
            }
        }
        charStep();
    });
}

// Handle Capture & Classify Click
if (captureBtn) {
    captureBtn.addEventListener('click', async () => {
        captureBtn.disabled = true;
        captureBtnLabel.textContent = "CLASSIFYING…";
        trackingBox.classList.add('tracking-active');

        // Telemetry readout sequence
        await typeWriter(line1, "ANALYZING TAXONOMY…", 20);
        line2.style.display = 'none';
        line3.style.display = 'none';

        if (isSimulating) {
            // Simulated capture
            setTimeout(() => {
                fetch('/api/simulate_detection', { method: 'POST' })
                    .then(res => res.json())
                    .then(data => onConfirmedMatch(data))
                    .catch(err => {
                        console.error("Simulation error", err);
                        captureBtn.disabled = false;
                        captureBtnLabel.textContent = "SCAN & IDENTIFY";
                    });
            }, 400);
        } else {
            // Live webcam capture
            const ctx = canvas.getContext('2d');
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const imageData = canvas.toDataURL('image/jpeg', 0.88);

            fetch('/api/classify_frame', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: imageData })
            })
            .then(res => res.json())
            .then(data => {
                if (data.error) {
                    typeWriter(line1, `ERROR: ${data.error}`, 15);
                    captureBtn.disabled = false;
                    captureBtnLabel.textContent = "SCAN & IDENTIFY";
                    return;
                }
                data.image_url = data.image_url || canvas.toDataURL('image/jpeg', 0.8);
                onConfirmedMatch(data);
            })
            .catch(err => {
                typeWriter(line1, `ERR: ${err.message}`, 15);
                captureBtn.disabled = false;
                captureBtnLabel.textContent = "SCAN & IDENTIFY";
            });
        }
    });
}

// On Confirmed Match: Trigger Pulse, Scanline, Audio, Typewriter & Bottom Sheet
async function onConfirmedMatch(data) {
    currentMatchData = data;

    // 1. Trigger bracket pulse (sharp scale + glow flash ~150ms)
    trackingBox.classList.add('match-pulse');
    setTimeout(() => {
        trackingBox.classList.remove('match-pulse');
    }, 250);

    // 2. Trigger thin vertical laser scanline sweep
    if (scanline) {
        scanline.classList.remove('sweeping');
        void scanline.offsetWidth; // trigger reflow
        scanline.classList.add('sweeping');
    }

    // 3. Haptic vibration tick (if supported)
    if (navigator.vibrate) {
        navigator.vibrate([40, 20, 40]);
    }

    // 4. Tactical audio chirp
    playTacticalChirp();

    // 5. Short typewriter-in sequence for floating telemetry lines
    const confPct = (data.confidence * (data.confidence > 1 ? 1 : 100)).toFixed(1);
    await typeWriter(line2, `SPECIES: ${data.scientific}`, 18);
    await typeWriter(line3, `CONFIDENCE: ${confPct}% MATCH`, 18);

    // 6. Populate and slide up bottom sheet
    document.getElementById('sheetSpeciesName').textContent = data.display_name;
    document.getElementById('sheetScientific').textContent = `${data.scientific} · ${data.order}`;
    document.getElementById('sheetConfidencePct').textContent = `${confPct}%`;
    document.getElementById('sheetConfidenceBar').style.width = `${confPct}%`;
    document.getElementById('sheetIucnBadge').textContent = `IUCN: ${data.status}`;

    const rareBadge = document.getElementById('sheetRareBadge');
    if (data.rare) {
        rareBadge.style.display = 'inline-flex';
    } else {
        rareBadge.style.display = 'none';
    }

    const thumbImg = document.getElementById('sheetThumbImg');
    if (data.image_url) {
        thumbImg.src = data.image_url;
    }

    const metaText = document.getElementById('sheetCaptureMeta');
    metaText.textContent = `Captured at ${data.timestamp} · Optical Station 01`;

    bottomSheet.classList.add('sheet-open');

    captureBtn.disabled = false;
    captureBtnLabel.textContent = "SCAN & IDENTIFY";
}

// Close bottom sheet
function closeBottomSheet() {
    bottomSheet.classList.remove('sheet-open');
}

// Confirm Log Sighting from bottom sheet
function confirmLogSighting() {
    const logBtn = document.getElementById('sheetLogBtn');
    logBtn.textContent = "✓ SIGHTING LOGGED";
    logBtn.style.background = "#0F6B4A";
    logBtn.style.color = "#E8F5EE";
    setTimeout(() => {
        closeBottomSheet();
        logBtn.textContent = "LOG THIS SIGHTING";
        logBtn.style.background = "";
        logBtn.style.color = "";
    }, 1200);
}

// Start camera or simulation upon loading
window.addEventListener('load', () => {
    initCamera();
});

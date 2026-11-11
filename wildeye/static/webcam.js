// Live Capture page: grabs the browser's webcam feed and sends a single
// frame to /api/classify_frame on click. Runs entirely client-side except
// for that one POST -- no continuous streaming, by design (see Section 8
// of the build spec: click-to-capture was chosen over continuous polling
// for reliability across browsers/permission states).

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const captureBtn = document.getElementById('captureBtn');
const resultDiv = document.getElementById('result');

function renderResult(html) {
    resultDiv.innerHTML = html;
}

navigator.mediaDevices.getUserMedia({ video: true })
    .then(stream => { video.srcObject = stream; })
    .catch(err => {
        renderResult(`<strong>Camera access denied or unavailable:</strong> ${err.message}`);
        if (captureBtn) captureBtn.disabled = true;
    });

if (captureBtn) {
    captureBtn.addEventListener('click', () => {
        const ctx = canvas.getContext('2d');
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
        const imageData = canvas.toDataURL('image/jpeg', 0.85);

        renderResult('Classifying…');
        captureBtn.disabled = true;

        fetch('/api/classify_frame', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: imageData })
        })
            .then(res => res.json().then(data => ({ status: res.status, data })))
            .then(({ status, data }) => {
                if (status !== 200) {
                    renderResult(`<strong>Error:</strong> ${data.error || 'classification failed'}`);
                    return;
                }
                const pct = (data.confidence * 100).toFixed(1);
                const loggedNote = data.logged
                    ? '<span class="badge">logged</span>'
                    : '<span class="badge badge-warn">not logged — below confidence threshold</span>';
                renderResult(`<strong>${data.species}</strong> (${pct}%) ${loggedNote}`);
            })
            .catch(err => {
                renderResult(`<strong>Request failed:</strong> ${err.message}`);
            })
            .finally(() => {
                captureBtn.disabled = false;
            });
    });
}

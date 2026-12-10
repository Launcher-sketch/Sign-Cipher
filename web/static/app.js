const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const picker = document.getElementById("alphabetPicker");
const letterImage = document.getElementById("letterImage");
const selectedLetter = document.getElementById("selectedLetter");
const selectedHint = document.getElementById("selectedHint");
const previewIndex = document.getElementById("previewIndex");

function chooseLetter(letter) {
  const index = letters.indexOf(letter);
  if (index < 0) return;
  document.querySelectorAll(".letter-button").forEach((button) => {
    const active = button.dataset.letter === letter;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  });
  selectedLetter.textContent = letter;
  selectedHint.textContent = `Alphabet reference for ${letter}`;
  previewIndex.textContent = `${String(index + 1).padStart(2, "0")} / 26`;
  letterImage.src = `/api/signs/${letter}`;
  letterImage.alt = `Sign language alphabet reference for letter ${letter}`;
}
letters.forEach((letter) => {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "letter-button";
  button.textContent = letter;
  button.dataset.letter = letter;
  button.setAttribute("aria-label", `View letter ${letter}`);
  button.setAttribute("aria-pressed", "false");
  button.addEventListener("click", () => chooseLetter(letter));
  picker.appendChild(button);
});
chooseLetter("A");

const indicator = document.getElementById("apiIndicator");
const apiStatus = document.getElementById("apiStatus");
fetch("/api/health").then(r => { if (!r.ok) throw new Error(); return r.json(); })
  .then(data => {
    indicator.classList.add("online");
    apiStatus.textContent = data.recognition_ready ? "Recognition service online" : "Website online · recognition dataset unavailable";
  })
  .catch(() => { indicator.classList.add("offline"); apiStatus.textContent = "Project status unavailable"; });

const menuToggle = document.getElementById("menuToggle");
const nav = document.querySelector(".desktop-nav");
menuToggle.addEventListener("click", () => {
  const isOpen = nav.classList.toggle("open");
  menuToggle.setAttribute("aria-expanded", String(isOpen));
});
nav.querySelectorAll("a").forEach(link => link.addEventListener("click", () => {
  nav.classList.remove("open");
  menuToggle.setAttribute("aria-expanded", "false");
}));

// Text-to-sign and browser speech output.
const signInput = document.getElementById("signInput");
const signSequence = document.getElementById("signSequence");
function renderSigns(value) {
  const chars = value.toUpperCase().replace(/[^A-Z ]/g, "").slice(0, 120);
  signSequence.replaceChildren();
  if (!chars.trim()) {
    signSequence.innerHTML = '<span class="sequence-empty">Enter letters A–Z to see their reference images.</span>';
    return;
  }
  [...chars].forEach(char => {
    if (char === " ") {
      const gap = document.createElement("span");
      gap.className = "sequence-space";
      gap.setAttribute("aria-label", "word space");
      signSequence.appendChild(gap);
      return;
    }
    const item = document.createElement("figure");
    item.className = "sequence-item";
    const img = document.createElement("img");
    img.src = `/api/signs/${char}`;
    img.alt = `Alphabet sign reference ${char}`;
    img.loading = "lazy";
    const caption = document.createElement("figcaption");
    caption.textContent = char;
    item.append(img, caption);
    signSequence.appendChild(item);
  });
}
document.getElementById("showSigns").addEventListener("click", () => renderSigns(signInput.value));
document.getElementById("speakText").addEventListener("click", () => {
  if (!("speechSynthesis" in window)) return alert("Text-to-speech is not supported in this browser.");
  const text = signInput.value.trim();
  if (!text) return;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
});

// Optional browser speech recognition; support varies by browser.
const speechMessage = document.getElementById("speechMessage");
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
const speechButton = document.getElementById("startSpeech");
if (!SpeechRecognition) {
  speechButton.disabled = true;
  speechMessage.textContent = "Speech recognition is not available in this browser. Try a supported Chromium browser.";
} else {
  const recognition = new SpeechRecognition();
  recognition.lang = "en-IN";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;
  recognition.onstart = () => { speechButton.disabled = true; speechMessage.textContent = "Listening…"; };
  recognition.onresult = event => {
    const spoken = event.results[0][0].transcript;
    signInput.value = spoken;
    renderSigns(spoken);
    speechMessage.textContent = `Heard: “${spoken}”`;
  };
  recognition.onerror = event => { speechMessage.textContent = `Speech input error: ${event.error}`; };
  recognition.onend = () => { speechButton.disabled = false; };
  speechButton.addEventListener("click", () => {
    try { recognition.start(); } catch (_) { speechMessage.textContent = "Speech recognition is already starting."; }
  });
}

// Camera-based hand landmark extraction and matching against the existing two-hand dataset.
const video = document.getElementById("cameraVideo");
const cameraPlaceholder = document.getElementById("cameraPlaceholder");
const cameraMessage = document.getElementById("cameraMessage");
const cameraState = document.getElementById("cameraState");
const startCameraButton = document.getElementById("startCamera");
const stopCameraButton = document.getElementById("stopCamera");
const currentPrediction = document.getElementById("currentPrediction");
const predictionConfidence = document.getElementById("predictionConfidence");
const recognizedText = document.getElementById("recognizedText");
let cameraStream = null;
let handLandmarker = null;
let animationId = null;
let lastInferenceAt = 0;
let lastVideoTime = -1;
let lastCandidate = "";
let stableFrames = 0;
let lastAddedAt = 0;
let sentence = "";

function normalizeLandmarks(landmarks) {
  const points = landmarks.map(p => [1 - p.x, p.y, p.z]);
  const origin = points[0];
  const moved = points.map(p => [p[0]-origin[0], p[1]-origin[1], p[2]-origin[2]]);
  const scale = Math.max(...moved.map(p => Math.max(Math.abs(p[0]), Math.abs(p[1]))));
  if (scale > 0) moved.forEach(p => { p[0] /= scale; p[1] /= scale; p[2] /= scale; });
  return moved.flat();
}
function makeFeatureVector(result) {
  const left = Array(63).fill(0);
  const right = Array(63).fill(0);
  (result.landmarks || []).forEach((landmarks, index) => {
    const side = result.handedness?.[index]?.[0]?.categoryName?.toLowerCase();
    const values = normalizeLandmarks(landmarks);
    // The desktop training pipeline mirrored the selfie frame before extraction.
    // Mirror X and swap handedness here to keep the same feature convention.
    if (side === "left") right.splice(0, 63, ...values);
    else if (side === "right") left.splice(0, 63, ...values);
  });
  return [...left, ...right];
}
async function predictFeatures(features) {
  const response = await fetch("/api/predict", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features })
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail || "Recognition service error");
  }
  return response.json();
}
async function loadHandLandmarker() {
  if (handLandmarker) return handLandmarker;
  cameraMessage.textContent = "Loading browser hand-tracking model…";
  // Import the documented ESM bundle explicitly; the package root is not a
  // reliable browser module URL on all CDN/browser combinations.
  // Try the pinned jsDelivr build first, then its version-resolved build,
  // and finally UNPKG. Keep the WASM path on the matching package CDN.
  const cdnBases = [
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22",
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision",
    "https://unpkg.com/@mediapipe/tasks-vision@0.10.22"
  ];
  let vision = null;
  let lastLoadError = null;
  for (const base of cdnBases) {
    try {
      vision = await import(`${base}/vision_bundle.mjs`);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${base}/wasm`);
      handLandmarker = await vision.HandLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task" },
        runningMode: "VIDEO", numHands: 2,
        minHandDetectionConfidence: 0.55, minHandPresenceConfidence: 0.55, minTrackingConfidence: 0.55
      });
      return handLandmarker;
    } catch (error) {
      lastLoadError = error;
      vision = null;
    }
  }
  throw new Error(`Could not load the hand-tracking library. Check your internet connection or try again later. ${lastLoadError?.message || ""}`);
}
async function processCameraFrame() {
  if (!cameraStream || !handLandmarker) return;
  if (video.readyState >= 2 && video.currentTime !== lastVideoTime && performance.now() - lastInferenceAt > 180) {
    lastVideoTime = video.currentTime;
    lastInferenceAt = performance.now();
    const result = handLandmarker.detectForVideo(video, lastInferenceAt);
    const handCount = result.landmarks?.length || 0;
    if (handCount) {
      cameraMessage.textContent = `${handCount} hand(s) detected. Hold an alphabet sign steadily.`;
      try {
        const prediction = await predictFeatures(makeFeatureVector(result));
        const label = prediction.label || "UNKNOWN";
        currentPrediction.textContent = label;
        const distanceText = Number.isFinite(prediction.distance)
          ? ` · distance ${prediction.distance.toFixed(2)}`
          : "";
        const alternativesText = Array.isArray(prediction.alternatives)
          ? ` · closest classes: ${prediction.alternatives.map(item => `${item.label} (${Number(item.distance).toFixed(2)})`).join(", ")}`
          : "";
        predictionConfidence.textContent = prediction.confidence != null
          ? `Match confidence: ${Math.round(prediction.confidence * 100)}% · ${prediction.samples} samples${distanceText}${alternativesText}`
          : "No confident match";
        if (label === "UNKNOWN") {
          cameraMessage.textContent = `Hand detected, but no close trained match yet (distance ${Number.isFinite(prediction.distance) ? prediction.distance.toFixed(2) : "unavailable"}; limit 1.50). Try a sign included in the training set.`;
        } else if (Array.isArray(prediction.alternatives) && prediction.alternatives.length > 1) {
          cameraMessage.textContent = `Comparing sign shapes. Closest classes: ${prediction.alternatives.map(item => item.label).join(", ")}.`;
        }
        if (label !== "UNKNOWN" && label !== "NO DATA" && label === lastCandidate) stableFrames++;
        else { lastCandidate = label; stableFrames = 0; }
        if (label !== "UNKNOWN" && label !== "NO DATA" && stableFrames >= 8 && Date.now() - lastAddedAt > 1400) {
          sentence += label;
          lastAddedAt = Date.now();
          stableFrames = 0;
          recognizedText.textContent = sentence;
        }
      } catch (error) {
        cameraMessage.textContent = error.message;
      }
    } else {
      currentPrediction.textContent = "—";
      predictionConfidence.textContent = "Show one or two hands in the frame";
      cameraMessage.textContent = "No hands detected yet.";
      lastCandidate = ""; stableFrames = 0;
    }
  }
  animationId = requestAnimationFrame(processCameraFrame);
}
async function startCamera() {
  startCameraButton.disabled = true;
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access requires HTTPS and a supported browser.");
    await loadHandLandmarker();
    cameraStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user", width: { ideal: 960 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = cameraStream;
    await video.play();
    cameraPlaceholder.hidden = true;
    cameraState.textContent = "CAMERA ON";
    cameraState.classList.add("active");
    stopCameraButton.disabled = false;
    cameraMessage.textContent = "Camera is running. Hold a trained alphabet sign in view.";
    animationId = requestAnimationFrame(processCameraFrame);
  } catch (error) {
    cameraMessage.textContent = error.name === "NotAllowedError"
      ? "Camera permission was blocked. Allow camera access in your browser's site settings and try again."
      : error.message;
    if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
    cameraStream = null;
    startCameraButton.disabled = false;
  }
}
function stopCamera() {
  if (animationId) cancelAnimationFrame(animationId);
  animationId = null;
  if (cameraStream) cameraStream.getTracks().forEach(track => track.stop());
  cameraStream = null;
  video.srcObject = null;
  cameraPlaceholder.hidden = false;
  cameraState.textContent = "CAMERA OFF";
  cameraState.classList.remove("active");
  startCameraButton.disabled = false;
  stopCameraButton.disabled = true;
  cameraMessage.textContent = "Camera stopped. Your camera stream has been released.";
  currentPrediction.textContent = "—";
  predictionConfidence.textContent = "Waiting for a hand";
}
startCameraButton.addEventListener("click", startCamera);
stopCameraButton.addEventListener("click", stopCamera);
document.getElementById("clearRecognized").addEventListener("click", () => {
  sentence = ""; recognizedText.textContent = "Your letters will appear here.";
});
document.getElementById("copyRecognized").addEventListener("click", async () => {
  if (!sentence) return;
  try { await navigator.clipboard.writeText(sentence); cameraMessage.textContent = "Recognized text copied."; }
  catch (_) { cameraMessage.textContent = "Clipboard access is unavailable in this browser."; }
});
window.addEventListener("pagehide", stopCamera);

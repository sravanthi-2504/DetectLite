/**
 * DetectLite Studio -- Interactive Frontend Logic
 */

// State
let currentImageSrc = null;
let currentSampleId = null;
let currentDetections = [];
let hoveredDetectionIndex = -1;
let showLabels = true;
let isComparing = false;

// VOC 20-Class Benchmark Data
const VOC_BENCHMARK_DATA = [
  { class: "Cat", baseline: 63.8, v4: 82.21, zero320: 80.12, diagnosis: "Strong representation" },
  { class: "Aeroplane", baseline: 60.1, v4: 79.52, zero320: 77.40, diagnosis: "Strong representation" },
  { class: "Train", baseline: 59.4, v4: 78.81, zero320: 76.15, diagnosis: "Strong representation" },
  { class: "Bus", baseline: 57.2, v4: 75.71, zero320: 74.02, diagnosis: "Strong representation" },
  { class: "Person", baseline: 52.8, v4: 74.62, zero320: 72.80, diagnosis: "High spatial recall" },
  { class: "Bicycle", baseline: 50.3, v4: 71.19, zero320: 68.90, diagnosis: "Fine geometry preserved" },
  { class: "Dog", baseline: 51.2, v4: 69.91, zero320: 67.45, diagnosis: "Moderate variation" },
  { class: "Motorbike", baseline: 48.7, v4: 67.87, zero320: 65.20, diagnosis: "Moderate variation" },
  { class: "Bird", baseline: 44.5, v4: 64.44, zero320: 62.10, diagnosis: "Small scales present" },
  { class: "Tvmonitor", baseline: 43.1, v4: 62.53, zero320: 60.30, diagnosis: "Context dependent" },
  { class: "Car", baseline: 44.0, v4: 62.24, zero320: 61.15, diagnosis: "Scale variation" },
  { class: "Horse", baseline: 42.6, v4: 61.40, zero320: 59.80, diagnosis: "Pose variation" },
  { class: "Sheep", baseline: 38.9, v4: 59.40, zero320: 65.52, diagnosis: "Gained +6.1% with 320px res" },
  { class: "Boat", baseline: 34.2, v4: 47.79, zero320: 44.90, diagnosis: "Background clutter" },
  { class: "Sofa", baseline: 32.1, v4: 46.31, zero320: 43.20, diagnosis: "Aspect ratio bottleneck (CIoU target)" },
  { class: "Diningtable", baseline: 29.8, v4: 42.91, zero320: 40.10, diagnosis: "Occlusion & high aspect ratio (CIoU target)" },
  { class: "Cow", baseline: 28.5, v4: 40.02, zero320: 38.40, diagnosis: "Context & low sample count" },
  { class: "Pottedplant", baseline: 25.1, v4: 37.15, zero320: 35.80, diagnosis: "Small object bottleneck (P2 target)" },
  { class: "Chair", baseline: 22.4, v4: 33.28, zero320: 34.42, diagnosis: "Small object bottleneck (P2 target)" },
  { class: "Bottle", baseline: 18.2, v4: 28.27, zero320: 29.55, diagnosis: "Small object bottleneck (P2 target)" },
];

document.addEventListener("DOMContentLoaded", () => {
  initSamples();
  initDragAndDrop();
  populateBenchmarkTable();
  setupCanvasInteraction();
});

// Tab Navigation
function switchTab(tabId) {
  document.querySelectorAll(".nav-tab").forEach(tab => tab.classList.remove("active"));
  document.querySelectorAll(".tab-section").forEach(sec => sec.classList.remove("active"));

  document.getElementById(`tab-${tabId}`).classList.add("active");
  document.getElementById(`section-${tabId}`).classList.add("active");

  if (tabId === "compare" && currentImageSrc && !isComparing) {
    runComparison();
  }
}

// Load Preloaded Samples
async function initSamples() {
  try {
    const res = await fetch("/api/samples");
    const data = await res.json();
    const gallery = document.getElementById("samples-gallery");
    gallery.innerHTML = "";

    data.samples.forEach((sample, idx) => {
      const chip = document.createElement("div");
      chip.className = `sample-chip ${idx === 0 ? "active" : ""}`;
      chip.id = `sample-${sample.id.replace(".jpg", "")}`;
      chip.innerHTML = `
        <img src="samples/${sample.id}" class="sample-thumbnail" alt="${sample.title}">
        <span class="sample-name">${sample.title}</span>
        <span class="sample-category">${sample.category}</span>
      `;
      chip.onclick = () => selectSample(sample.id, chip);
      gallery.appendChild(chip);
    });

    if (data.samples.length > 0) {
      selectSample(data.samples[0].id);
    }
  } catch (err) {
    console.error("Failed to load samples:", err);
  }
}

// Select Sample
function selectSample(sampleId, chipElement = null) {
  document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
  if (chipElement) {
    chipElement.classList.add("active");
  } else {
    const el = document.getElementById(`sample-${sampleId.replace(".jpg", "")}`);
    if (el) el.classList.add("active");
  }

  currentSampleId = sampleId;
  const imgUrl = `samples/${sampleId}`;
  loadImage(imgUrl, () => {
    triggerDetection();
  });
}

// Load Image into Canvas
function loadImage(src, callback) {
  const img = document.getElementById("source-image");
  const emptyState = document.getElementById("empty-state");

  img.onload = () => {
    currentImageSrc = src;
    emptyState.style.display = "none";
    img.style.display = "block";
    syncCanvasSize();
    if (callback) callback();
  };
  img.src = src;
}

// Sync overlay canvas with source image natural size
function syncCanvasSize() {
  const img = document.getElementById("source-image");
  const canvas = document.getElementById("overlay-canvas");
  if (!img || !img.naturalWidth || !img.naturalHeight) return;

  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  canvas.style.width = "100%";
  canvas.style.height = "100%";
}

window.addEventListener("resize", () => {
  syncCanvasSize();
  drawOverlay();
});

// Drag & Drop
function initDragAndDrop() {
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");

  dropZone.onclick = () => fileInput.click();

  ["dragenter", "dragover"].forEach(evtName => {
    dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropZone.style.borderColor = "var(--accent-cyan)";
      dropZone.style.background = "rgba(6, 182, 212, 0.1)";
    });
  });

  ["dragleave", "drop"].forEach(evtName => {
    dropZone.addEventListener(evtName, (e) => {
      e.preventDefault();
      dropZone.style.borderColor = "";
      dropZone.style.background = "";
    });
  });

  dropZone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) {
      processFile(files[0]);
    }
  });
}

function handleFileUpload(event) {
  const file = event.target.files[0];
  if (file) processFile(file);
}

function processFile(file) {
  const reader = new FileReader();
  reader.onload = (e) => {
    currentSampleId = null;
    document.querySelectorAll(".sample-chip").forEach(c => c.classList.remove("active"));
    loadImage(e.target.result, () => {
      triggerDetection();
    });
  };
  reader.readAsDataURL(file);
}

// Trigger Object Detection API
async function triggerDetection() {
  if (!currentImageSrc) return;

  const modelId = document.getElementById("select-model").value;
  const scoreThreshold = parseFloat(document.getElementById("slider-confidence").value);
  const nmsIoU = parseFloat(document.getElementById("slider-nms").value);
  const imageSize = parseInt(document.getElementById("select-resolution").value);

  showLoading(true);
  document.getElementById("status-display").textContent = "Inferencing on Apple Silicon MPS...";

  try {
    const payload = {
      model_id: modelId,
      score_threshold: scoreThreshold,
      nms_iou: nmsIoU,
      image_size: imageSize,
    };

    if (currentSampleId) {
      payload.sample_id = currentSampleId;
    } else {
      payload.image_base64 = currentImageSrc;
    }

    const res = await fetch("/api/detect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (data.status === "success") {
      currentDetections = data.detections;
      updatePerfDisplay(data);
      drawOverlay();
      renderDetectionsList();
      renderClassChips();
      document.getElementById("status-display").textContent = `Ready (${data.device.toUpperCase()})`;
    } else {
      alert("Detection error: " + data.message);
    }
  } catch (err) {
    console.error("Detection request failed:", err);
    document.getElementById("status-display").textContent = "Inference Failed";
  } finally {
    showLoading(false);
  }
}

function updatePerfDisplay(data) {
  document.getElementById("latency-val").textContent = `${data.latency_ms} ms`;
  document.getElementById("fps-val").textContent = `${data.fps} FPS`;
  document.getElementById("count-val").textContent = data.count;
  document.getElementById("objects-count").textContent = `${data.count} Objects`;
}

function showLoading(show) {
  const overlay = document.getElementById("loading-overlay");
  overlay.className = show ? "loading-overlay active" : "loading-overlay";
}

// Draw Bounding Boxes on Overlay Canvas
function drawOverlay() {
  const canvas = document.getElementById("overlay-canvas");
  const img = document.getElementById("source-image");
  if (!canvas || !img || !img.naturalWidth) return;

  syncCanvasSize();

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const baseFontSize = Math.max(12, Math.round(canvas.width * 0.024));
  const tagHeight = baseFontSize + 8;

  currentDetections.forEach((det, idx) => {
    const [x1, y1, x2, y2] = det.box;
    const rw = x2 - x1;
    const rh = y2 - y1;

    const isHovered = (idx === hoveredDetectionIndex);
    const color = det.color || "#06b6d4";

    // Box stroke
    ctx.save();
    ctx.lineWidth = isHovered ? Math.max(4, Math.round(canvas.width * 0.008)) : Math.max(2, Math.round(canvas.width * 0.005));
    ctx.strokeStyle = color;
    if (isHovered) {
      ctx.shadowColor = color;
      ctx.shadowBlur = 14;
    }
    ctx.strokeRect(x1, y1, rw, rh);

    // Subtle box fill
    ctx.fillStyle = isHovered ? `${color}38` : `${color}18`;
    ctx.fillRect(x1, y1, rw, rh);

    // Label Tag
    if (showLabels) {
      const tagText = `${det.class} ${det.score_pct}`;
      ctx.font = `600 ${baseFontSize}px Inter, -apple-system, sans-serif`;
      const textWidth = ctx.measureText(tagText).width;
      const tagY = Math.max(0, y1 - tagHeight);

      // Tag pill background
      ctx.fillStyle = color;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(x1, tagY, textWidth + 12, tagHeight, 4);
      } else {
        ctx.rect(x1, tagY, textWidth + 12, tagHeight);
      }
      ctx.fill();

      // Tag text
      ctx.fillStyle = "#ffffff";
      ctx.fillText(tagText, x1 + 6, tagY + baseFontSize);
    }
    ctx.restore();
  });
}

// Render Detections List in Right Sidebar
function renderDetectionsList() {
  const container = document.getElementById("detections-list");
  container.innerHTML = "";

  if (currentDetections.length === 0) {
    container.innerHTML = `
      <div style="padding: 24px; text-align: center; color: var(--text-muted); font-size: 13px;">
        No objects detected above threshold. Try lowering the confidence slider.
      </div>
    `;
    return;
  }

  currentDetections.forEach((det, idx) => {
    const card = document.createElement("div");
    card.className = "detection-card";
    card.id = `det-card-${idx}`;
    card.style.borderLeftColor = det.color;

    card.innerHTML = `
      <div class="card-top">
        <span class="card-class">
          <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${det.color}"></span>
          ${det.class}
        </span>
        <span class="card-score">${det.score_pct}</span>
      </div>
      <div class="coords-box">
        <div class="coords-row">
          <span class="coords-label">Box [x1, y1, x2, y2]:</span>
          <span class="coords-val">[${det.box.join(", ")}]</span>
        </div>
        <div class="coords-row">
          <span class="coords-label">Normalized:</span>
          <span class="coords-val">[${det.box_normalized.join(", ")}]</span>
        </div>
      </div>
      <div class="card-dims">
        <span>Size: ${det.width} × ${det.height} px</span>
        <span>Ratio: ${det.aspect_ratio}</span>
        <span>Area: ${det.area} px²</span>
      </div>
    `;

    card.onmouseenter = () => {
      hoveredDetectionIndex = idx;
      card.classList.add("highlighted");
      drawOverlay();
    };

    card.onmouseleave = () => {
      hoveredDetectionIndex = -1;
      card.classList.remove("highlighted");
      drawOverlay();
    };

    container.appendChild(card);
  });
}

// Render Filter Chips
function renderClassChips() {
  const container = document.getElementById("active-class-chips");
  container.innerHTML = "";

  const classCounts = {};
  currentDetections.forEach(d => {
    classCounts[d.class] = (classCounts[d.class] || 0) + 1;
  });

  Object.entries(classCounts).forEach(([cls, count]) => {
    const det = currentDetections.find(d => d.class === cls);
    const chip = document.createElement("span");
    chip.className = "class-chip";
    chip.style.background = `${det.color}33`;
    chip.style.border = `1px solid ${det.color}88`;
    chip.innerHTML = `
      <span class="chip-dot" style="background:${det.color}"></span>
      ${cls} (${count})
    `;
    container.appendChild(chip);
  });
}

// Canvas Mouse Hover Interaction
function setupCanvasInteraction() {
  const canvas = document.getElementById("overlay-canvas");
  const img = document.getElementById("source-image");

  canvas.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    // Convert screen coordinates to natural image pixel space
    const mouseX = (e.clientX - rect.left) * (canvas.width / rect.width);
    const mouseY = (e.clientY - rect.top) * (canvas.height / rect.height);

    let hitIndex = -1;
    // Check in reverse order so topmost detection gets priority
    for (let i = currentDetections.length - 1; i >= 0; i--) {
      const [x1, y1, x2, y2] = currentDetections[i].box;
      if (mouseX >= x1 && mouseX <= x2 && mouseY >= y1 && mouseY <= y2) {
        hitIndex = i;
        break;
      }
    }

    if (hitIndex !== hoveredDetectionIndex) {
      hoveredDetectionIndex = hitIndex;
      drawOverlay();

      document.querySelectorAll(".detection-card").forEach((c, idx) => {
        if (idx === hitIndex) {
          c.classList.add("highlighted");
          c.scrollIntoView({ behavior: "smooth", block: "nearest" });
        } else {
          c.classList.remove("highlighted");
        }
      });
    }
  });

  canvas.addEventListener("mouseleave", () => {
    hoveredDetectionIndex = -1;
    drawOverlay();
    document.querySelectorAll(".detection-card").forEach(c => c.classList.remove("highlighted"));
  });
}

// Control Sliders
function onConfidenceChange(val) {
  document.getElementById("val-confidence").textContent = parseFloat(val).toFixed(2);
  const btnClean = document.getElementById("preset-clean");
  const btnAll = document.getElementById("preset-all");
  if (btnClean) btnClean.classList.toggle("active", Math.abs(parseFloat(val) - 0.26) < 0.02);
  if (btnAll) btnAll.classList.toggle("active", Math.abs(parseFloat(val) - 0.15) < 0.02);
  triggerDetection();
}

function onNMSChange(val) {
  document.getElementById("val-nms").textContent = parseFloat(val).toFixed(2);
  triggerDetection();
}

function onResolutionChange(val) {
  document.getElementById("val-resolution").textContent = `${val}×${val}`;
  triggerDetection();
}

function applyPreset(mode) {
  const confSlider = document.getElementById("slider-confidence");
  const resSelect = document.getElementById("select-resolution");
  const btnClean = document.getElementById("preset-clean");
  const btnAll = document.getElementById("preset-all");

  if (mode === "standard") {
    confSlider.value = 0.26;
    document.getElementById("val-confidence").textContent = "0.26";
    resSelect.value = "224";
    document.getElementById("val-resolution").textContent = "224×224";
    if (btnClean) btnClean.classList.add("active");
    if (btnAll) btnAll.classList.remove("active");
  } else if (mode === "all") {
    confSlider.value = 0.15;
    document.getElementById("val-confidence").textContent = "0.15";
    resSelect.value = "320";
    document.getElementById("val-resolution").textContent = "320×320";
    if (btnAll) btnAll.classList.add("active");
    if (btnClean) btnClean.classList.remove("active");
  }
  triggerDetection();
}

function onModelChange() {
  triggerDetection();
}

function toggleLabels() {
  showLabels = !showLabels;
  drawOverlay();
}

// Export JSON
function exportDetectionsJSON() {
  const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(currentDetections, null, 2));
  const downloadAnchor = document.createElement("a");
  downloadAnchor.setAttribute("href", dataStr);
  downloadAnchor.setAttribute("download", `detectlite_detections_${Date.now()}.json`);
  document.body.appendChild(downloadAnchor);
  downloadAnchor.click();
  downloadAnchor.remove();
}

// Dual Model Comparison
async function runComparison() {
  if (!currentImageSrc) {
    alert("Please select or upload an image first.");
    return;
  }

  isComparing = true;
  const imgA = document.getElementById("img-compare-a");
  const imgB = document.getElementById("img-compare-b");
  imgA.src = currentImageSrc;
  imgB.src = currentImageSrc;

  try {
    const payload = {
      score_threshold: parseFloat(document.getElementById("slider-confidence").value),
      nms_iou: parseFloat(document.getElementById("slider-nms").value),
      image_size: 224, // Native 224px evaluation for fair apples-to-apples comparison
    };
    if (currentSampleId) {
      payload.sample_id = currentSampleId;
    } else {
      payload.image_base64 = currentImageSrc;
    }

    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();
    if (data.status === "success") {
      drawCompareCanvas("canvas-compare-a", imgA, data.model_a.result.detections);
      drawCompareCanvas("canvas-compare-b", imgB, data.model_b.result.detections);

      document.getElementById("cnt-compare-a").textContent = data.model_a.result.count;
      document.getElementById("cnt-compare-b").textContent = data.model_b.result.count;

      const avgConfA = calcAvgConf(data.model_a.result.detections);
      const avgConfB = calcAvgConf(data.model_b.result.detections);
      document.getElementById("conf-compare-a").textContent = avgConfA;
      document.getElementById("conf-compare-b").textContent = avgConfB;
    }
  } catch (err) {
    console.error("Comparison failed:", err);
  }
}

function calcAvgConf(dets) {
  if (!dets || dets.length === 0) return "--";
  const sum = dets.reduce((acc, d) => acc + d.score, 0);
  return `${((sum / dets.length) * 100).toFixed(1)}%`;
}

function drawCompareCanvas(canvasId, imgEl, detections) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !imgEl) return;

  const render = () => {
    if (!imgEl.naturalWidth || !imgEl.naturalHeight) return;

    canvas.width = imgEl.naturalWidth;
    canvas.height = imgEl.naturalHeight;
    canvas.style.width = "100%";
    canvas.style.height = "100%";

    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const baseFontSize = Math.max(12, Math.round(canvas.width * 0.024));
    const tagHeight = baseFontSize + 8;

    detections.forEach(det => {
      const [x1, y1, x2, y2] = det.box;
      const rw = x2 - x1;
      const rh = y2 - y1;
      const color = det.color || "#06b6d4";

      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, Math.round(canvas.width * 0.005));
      ctx.strokeRect(x1, y1, rw, rh);

      ctx.fillStyle = `${color}25`;
      ctx.fillRect(x1, y1, rw, rh);

      const tagText = `${det.class} ${det.score_pct}`;
      ctx.font = `600 ${baseFontSize}px Inter, sans-serif`;
      const textWidth = ctx.measureText(tagText).width;
      const tagY = Math.max(0, y1 - tagHeight);

      ctx.fillStyle = color;
      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(x1, tagY, textWidth + 10, tagHeight, 4);
      } else {
        ctx.rect(x1, tagY, textWidth + 10, tagHeight);
      }
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.fillText(tagText, x1 + 5, tagY + baseFontSize);
    });
  };

  if (imgEl.complete && imgEl.naturalWidth > 0) {
    render();
  } else {
    imgEl.onload = render;
  }
}

// Populate VOC2012 Benchmark Table
function populateBenchmarkTable() {
  const tbody = document.getElementById("per-class-tbody");
  tbody.innerHTML = "";

  VOC_BENCHMARK_DATA.forEach(row => {
    const tr = document.createElement("tr");
    const delta = row.v4 - row.baseline;
    const deltaClass = delta > 0 ? "accent-green" : "accent-rose";
    const deltaSign = delta > 0 ? "+" : "";

    tr.innerHTML = `
      <td><strong>${row.class}</strong></td>
      <td>${row.baseline.toFixed(1)}%</td>
      <td><strong>${row.v4.toFixed(1)}%</strong></td>
      <td class="${deltaClass}"><strong>${deltaSign}${delta.toFixed(1)}%</strong></td>
      <td>${row.zero320.toFixed(1)}%</td>
      <td><span style="font-size:12px;color:var(--text-muted);">${row.diagnosis}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

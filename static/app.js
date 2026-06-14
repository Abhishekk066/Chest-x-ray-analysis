document.addEventListener("DOMContentLoaded", () => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const uploadPrompt = document.getElementById("uploadPrompt");
  const previewWrap = document.getElementById("previewWrap");
  const imagePreview = document.getElementById("imagePreview");
  const previewFilename = document.getElementById("previewFilename");
  const removeBtn = document.getElementById("removeBtn");
  const analyzeBtn = document.getElementById("analyzeBtn");

  const stateIdle = document.getElementById("stateIdle");
  const stateLoading = document.getElementById("stateLoading");
  const stateResults = document.getElementById("stateResults");
  const loadingStep = document.getElementById("loadingStep");
  const progressFill = document.getElementById("progressFill");

  const verdictCard = document.getElementById("verdictCard");
  const verdictIcon = document.getElementById("verdictIcon");
  const verdictLabel = document.getElementById("verdictLabel");
  const verdictSub = document.getElementById("verdictSub");

  const gaugeFill = document.getElementById("gaugeFill");
  const gaugeNum = document.getElementById("gaugeNum");
  const rawProb = document.getElementById("rawProb");
  const inferenceClass = document.getElementById("inferenceClass");
  const analysisTime = document.getElementById("analysisTime");
  const decisionThreshold = document.getElementById("decisionThreshold");
  const metricsRow = document.getElementById("metricsRow");
  const probBarSection = document.getElementById("probBarSection");

  const probBarNormal = document.getElementById("probBarNormal");
  const probNormalPct = document.getElementById("probNormalPct");
  const probPneumoniaPct = document.getElementById("probPneumoniaPct");

  const normalSamples = document.getElementById("normalSamples");
  const pneumoniaSamples = document.getElementById("pneumoniaSamples");
  const dismissBanner = document.getElementById("dismissBanner");

  let activeFile = null;
  const CIRCUMFERENCE = 2 * Math.PI * 50;
  initParticles();
  loadSamples();

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(
      evt,
      (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("dragover");
      },
      false,
    );
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(
      evt,
      (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("dragover");
      },
      false,
    );
  });

  dropzone.addEventListener("drop", (e) => {
    const files = e.dataTransfer.files;
    if (files.length > 0) handleFile(files[0]);
  });

  dropzone.addEventListener("click", (e) => {
    if (e.target === fileInput) return;
    if (!e.target.closest("#removeBtn")) fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
  });

  removeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile();
  });

  analyzeBtn.addEventListener("click", () => {
    if (activeFile) runAnalysis(activeFile);
  });

  function handleFile(file) {
    if (!file.type.startsWith("image/")) {
      showToast("Please select an image file (PNG, JPG, JPEG)", "error");
      return;
    }

    activeFile = file;
    previewFilename.textContent = file.name;

    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      uploadPrompt.classList.add("hidden");
      previewWrap.classList.remove("hidden");
      analyzeBtn.disabled = false;
      runAnalysis(file);
    };
    reader.readAsDataURL(file);
  }

  function clearFile() {
    activeFile = null;
    fileInput.value = "";
    imagePreview.src = "#";
    previewWrap.classList.add("hidden");
    uploadPrompt.classList.remove("hidden");
    analyzeBtn.disabled = true;

    stateResults.classList.add("hidden");
    stateLoading.classList.add("hidden");
    stateIdle.classList.remove("hidden");
  }

  const loadingSteps = [
    "Preprocessing & normalizing pixels...",
    "Resizing to 224×224 input tensor...",
    "Running CNN forward pass...",
    "Extracting feature maps (Conv blocks)...",
    "Global average pooling...",
    "Dense layer classification...",
    "Computing sigmoid probability...",
    "Generating diagnostic output...",
  ];

  async function runAnalysis(file) {
    stateIdle.classList.add("hidden");
    stateResults.classList.add("hidden");
    stateLoading.classList.remove("hidden");
    const startTime = performance.now();
    let stepIdx = 0;
    progressFill.style.width = "0%";

    const stepInterval = setInterval(() => {
      stepIdx = (stepIdx + 1) % loadingSteps.length;
      loadingStep.textContent = loadingSteps[stepIdx];
      progressFill.style.width = `${Math.min(90, (stepIdx / loadingSteps.length) * 100)}%`;
    }, 350);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });

      clearInterval(stepInterval);
      progressFill.style.width = "100%";

      if (!response.ok) {
        const err = await response.json();
        throw new Error(err.detail || "Analysis failed");
      }

      const data = await response.json();
      const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);

      await new Promise((r) => setTimeout(r, 400));

      showResults(data, elapsed);
    } catch (err) {
      clearInterval(stepInterval);
      stateLoading.classList.add("hidden");
      stateIdle.classList.remove("hidden");
      showToast(`Error: ${err.message}`, "error");
    }
  }

  function showResults(data, elapsed) {
    stateLoading.classList.add("hidden");
    stateResults.classList.remove("hidden");

    const label = data.prediction;

    if (label === "NOT_XRAY") {
      showNotXray();
      return;
    }

    metricsRow.classList.remove("hidden");
    probBarSection.classList.remove("hidden");
    if (typeof data.threshold === "number") {
      decisionThreshold.textContent = data.threshold.toFixed(4);
    }

    const confidence = data.confidence;
    const probability = data.probability;
    const isNormal = label === "NORMAL";

    verdictCard.className =
      "verdict-card " + (isNormal ? "normal" : "pneumonia");

    if (isNormal) {
      verdictIcon.innerHTML = '<i class="fa-solid fa-shield-halved"></i>';
      verdictLabel.textContent = "NORMAL";
      verdictSub.textContent = "No pneumonia patterns detected in this scan";
    } else {
      verdictIcon.innerHTML =
        '<i class="fa-solid fa-triangle-exclamation"></i>';
      verdictLabel.textContent = "PNEUMONIA";
      verdictSub.textContent =
        "Potential pneumonia indicators detected requires clinical review";
    }

    const offset = CIRCUMFERENCE - (confidence / 100) * CIRCUMFERENCE;
    gaugeFill.style.stroke = isNormal ? "var(--normal)" : "var(--danger)";
    gaugeFill.style.strokeDashoffset = offset;
    animateNumber(gaugeNum, confidence, 0);

    rawProb.textContent = probability.toFixed(4);
    inferenceClass.textContent = label;
    inferenceClass.style.color = isNormal ? "var(--normal)" : "var(--danger)";
    analysisTime.textContent = `${elapsed}s`;
    const normalPct = (1 - probability) * 100;
    const pneumoniaPct = probability * 100;
    probBarNormal.style.width = `${normalPct}%`;
    probNormalPct.textContent = `${normalPct.toFixed(1)}%`;
    probPneumoniaPct.textContent = `${pneumoniaPct.toFixed(1)}%`;
  }

  function showNotXray() {
    verdictCard.className = "verdict-card notxray";
    verdictIcon.innerHTML = '<i class="fa-solid fa-image-slash"></i>';
    verdictLabel.textContent = "NOT A CHEST X-RAY";
    verdictSub.textContent = "Input rejected — no diagnosis was run";
    metricsRow.classList.add("hidden");
    probBarSection.classList.add("hidden");
  }

  function animateNumber(el, target, decimals = 1) {
    let current = 0;
    const duration = 900;
    const step = 16;
    const steps = duration / step;
    const inc = target / steps;

    const timer = setInterval(() => {
      current += inc;
      if (current >= target) {
        el.textContent = target.toFixed(decimals);
        clearInterval(timer);
      } else {
        el.textContent = current.toFixed(decimals);
      }
    }, step);
  }

  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      if (!res.ok) throw new Error("Could not fetch samples");
      const samples = await res.json();

      normalSamples.innerHTML = "";
      pneumoniaSamples.innerHTML = "";

      if (samples.NORMAL.length > 0) {
        samples.NORMAL.forEach((url, i) => {
          normalSamples.appendChild(createSampleCard(url, "NORMAL", i + 1));
        });
      } else {
        normalSamples.innerHTML =
          '<span style="font-size:0.75rem;color:var(--text-3)">No samples found</span>';
      }

      if (samples.PNEUMONIA.length > 0) {
        samples.PNEUMONIA.forEach((url, i) => {
          pneumoniaSamples.appendChild(
            createSampleCard(url, "PNEUMONIA", i + 1),
          );
        });
      } else {
        pneumoniaSamples.innerHTML =
          '<span style="font-size:0.75rem;color:var(--text-3)">No samples found</span>';
      }
    } catch (e) {
      console.error("Sample loading error:", e);
      normalSamples.innerHTML =
        '<span style="font-size:0.75rem;color:var(--text-3)">Error loading</span>';
      pneumoniaSamples.innerHTML =
        '<span style="font-size:0.75rem;color:var(--text-3)">Error loading</span>';
    }
  }

  function createSampleCard(url, type, index) {
    const card = document.createElement("div");
    card.className = "sample-card";
    card.title = `Analyze ${type} sample #${index}`;

    card.innerHTML = `
            <img src="${url}" alt="${type} Sample ${index}" loading="lazy">
            <div class="sample-overlay ${type.toLowerCase()}-overlay">
                <i class="fa-solid fa-${type === "NORMAL" ? "circle-check" : "virus"}" style="font-size:0.5rem"></i>
                Sample ${index}
            </div>
        `;

    card.addEventListener("click", async () => {
      try {
        clearFile();
        uploadPrompt.innerHTML = `
                    <div class="ai-loader" style="transform:scale(0.6)">
                        <div class="loader-ring"></div>
                        <div class="loader-ring ring-2"></div>
                        <i class="fa-solid fa-download" style="font-size:1.2rem;color:var(--accent)"></i>
                    </div>
                    <h3 style="margin-top:0.75rem;font-size:0.9rem">Loading Sample...</h3>
                `;

        const res = await fetch(url);
        const blob = await res.blob();
        const filename = url.substring(url.lastIndexOf("/") + 1);
        const file = new File([blob], filename, { type: blob.type });

        uploadPrompt.innerHTML = `
                    <div class="upload-icon-ring">
                        <i class="fa-solid fa-microscope"></i>
                    </div>
                    <h3>Drop X-Ray Image Here</h3>
                    <p>or <span class="accent-link">browse files</span> from your device</p>
                    <div class="file-tags">
                        <span class="file-tag">PNG</span>
                        <span class="file-tag">JPG</span>
                        <span class="file-tag">JPEG</span>
                    </div>
                `;

        handleFile(file);
      } catch (err) {
        console.error("Sample error:", err);
        clearFile();
        showToast("Could not load sample image", "error");
      }
    });

    return card;
  }

  function showToast(msg, type = "info") {
    const toast = document.createElement("div");
    toast.style.cssText = `
            position: fixed; bottom: 2rem; left: 50%; transform: translateX(-50%);
            padding: 0.75rem 1.5rem; border-radius: 10px;
            background: ${type === "error" ? "rgba(248,113,113,0.15)" : "rgba(99,179,237,0.15)"};
            border: 1px solid ${type === "error" ? "rgba(248,113,113,0.3)" : "rgba(99,179,237,0.3)"};
            color: var(--text-1); font-size: 0.82rem; z-index: 9999;
            backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px);
            animation: fade-in 0.3s ease;
        `;
    toast.textContent = msg;
    document.body.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transition = "opacity 0.3s";
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }

  function initParticles() {
    const canvas = document.getElementById("particleCanvas");
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    let particles = [];
    const COUNT = 40;

    function resize() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener("resize", resize);

    for (let i = 0; i < COUNT; i++) {
      particles.push({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        vx: (Math.random() - 0.5) * 0.3,
        vy: (Math.random() - 0.5) * 0.3,
        r: Math.random() * 1.5 + 0.5,
        a: Math.random() * 0.3 + 0.1,
      });
    }

    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < 150) {
            ctx.strokeStyle = `rgba(99, 179, 237, ${0.06 * (1 - dist / 150)})`;
            ctx.lineWidth = 0.5;
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.stroke();
          }
        }
      }

      particles.forEach((p) => {
        ctx.fillStyle = `rgba(99, 179, 237, ${p.a})`;
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fill();

        p.x += p.vx;
        p.y += p.vy;

        if (p.x < 0 || p.x > canvas.width) p.vx *= -1;
        if (p.y < 0 || p.y > canvas.height) p.vy *= -1;
      });

      requestAnimationFrame(draw);
    }

    draw();
  }
});

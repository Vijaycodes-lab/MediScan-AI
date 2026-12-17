const imageInput = document.getElementById("imageInput");
const dropzone = document.getElementById("dropzone");
const dropzonePrompt = document.getElementById("dropzonePrompt");
const previewImage = document.getElementById("previewImage");
const fileMeta = document.getElementById("fileMeta");
const errorBanner = document.getElementById("errorBanner");
const analyzeBtn = document.getElementById("analyzeBtn");
const resetBtn = document.getElementById("resetBtn");
const emptyState = document.getElementById("emptyState");
const uncertainBox = document.getElementById("uncertainBox");
const resultsPanel = document.getElementById("resultsPanel");
const statusPill = document.getElementById("modelStatusPill");

let selectedFile = null;

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (data.model_available) {
      statusPill.textContent = `Model Ready (${data.architecture})`;
    } else {
      statusPill.textContent = "Model Checkpoint Missing";
    }
  } catch {
    statusPill.textContent = "Server Connected";
  }
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function handleFile(file) {
  clearError();
  if (!file) return;

  const nameLower = file.name.toLowerCase();
  if (!nameLower.endsWith(".jpg") && !nameLower.endsWith(".jpeg")) {
    showError("Invalid file type. Please select a JPG or JPEG image.");
    return;
  }
  if (file.size > 15 * 1024 * 1024) {
    showError("Image exceeds the 15 MB size limit.");
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (ev) => {
    previewImage.src = ev.target.result;
    previewImage.classList.remove("hidden");
    dropzonePrompt.classList.add("hidden");
  };
  reader.readAsDataURL(file);

  fileMeta.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  fileMeta.classList.remove("hidden");
  analyzeBtn.disabled = false;
  resetBtn.classList.remove("hidden");
}

imageInput.addEventListener("change", (e) => {
  if (e.target.files && e.target.files[0]) {
    handleFile(e.target.files[0]);
  }
});

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});

dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});

dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFile(e.dataTransfer.files[0]);
  }
});

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  imageInput.value = "";
  previewImage.src = "";
  previewImage.classList.add("hidden");
  dropzonePrompt.classList.remove("hidden");
  fileMeta.classList.add("hidden");
  resetBtn.classList.add("hidden");
  analyzeBtn.disabled = true;
  clearError();
  resultsPanel.classList.add("hidden");
  uncertainBox.classList.add("hidden");
  emptyState.classList.remove("hidden");
});

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  clearError();
  resultsPanel.classList.add("hidden");
  uncertainBox.classList.add("hidden");
  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing...";

  try {
    const formData = new FormData();
    formData.append("file", selectedFile);

    const res = await fetch("/api/analyze", {
      method: "POST",
      body: formData,
    });
    const payload = await res.json();
    if (!res.ok) {
      throw new Error(payload.detail || "Analysis failed.");
    }

    if (payload.status === "out_of_scope") {
      document.getElementById("uncertainTitle").textContent = "Not Classified by This Model";
      document.getElementById("uncertainMessage").textContent =
        payload.message || "Other skin condition – not classified by this model.";
      document.getElementById("uncertainMeta").textContent =
        `Benign/Malignant percentages are withheld because this image falls outside the supported ISIC 2016 lesion task. Image size: ${payload.image_dimensions}.`;
      document.getElementById("uncertainDisclaimer").textContent = payload.disclaimer || "";
      emptyState.classList.add("hidden");
      resultsPanel.classList.add("hidden");
      uncertainBox.classList.remove("hidden");
      return;
    }

    if (payload.status === "uncertain") {
      document.getElementById("uncertainTitle").textContent = "Uncertain Result";
      document.getElementById("uncertainMessage").textContent =
        payload.message || "Unable to classify reliably. Please upload a clearer image.";
      document.getElementById("uncertainMeta").textContent =
        `Benign/Malignant percentages are withheld because image clarity or prediction confidence is insufficient. Image size: ${payload.image_dimensions}.`;
      document.getElementById("uncertainDisclaimer").textContent = payload.disclaimer || "";
      emptyState.classList.add("hidden");
      resultsPanel.classList.add("hidden");
      uncertainBox.classList.remove("hidden");
      return;
    }

    const header = document.getElementById("predictionHeader");
    header.classList.remove("benign", "malignant");
    header.classList.add(payload.predicted_class.toLowerCase());

    document.getElementById("predictedClass").textContent = payload.predicted_class;
    document.getElementById("confidencePercent").textContent = `${payload.confidence_percent.toFixed(2)}%`;

    const benignPct = (payload.benign_probability * 100).toFixed(2);
    const malignantPct = (payload.malignant_probability * 100).toFixed(2);
    document.getElementById("benignPct").textContent = `${benignPct}%`;
    document.getElementById("malignantPct").textContent = `${malignantPct}%`;
    document.getElementById("benignBar").style.width = `${benignPct}%`;
    document.getElementById("malignantBar").style.width = `${malignantPct}%`;

    document.getElementById("riskLevel").textContent = payload.risk_level;
    document.getElementById("summaryText").textContent = payload.summary_text;
    document.getElementById("triageRecommendation").textContent = payload.triage_recommendation;
    document.getElementById("disclaimerBox").textContent = payload.disclaimer;

    const info = payload.model_info || {};
    document.getElementById("modelMeta").textContent =
      `Model: ${info.architecture || "mobilenet_v2"} | Dataset: ${info.dataset || "ISIC 2016 Task 3"} | Input: ${info.input_size || "224x224 RGB"} | Original Size: ${payload.image_dimensions}`;

    const pdfBtn = document.getElementById("downloadPdfBtn");
    pdfBtn.href = `/api/report/${payload.report_id}/pdf`;
    pdfBtn.setAttribute("download", `mediscan_report_${payload.report_id}.pdf`);

    emptyState.classList.add("hidden");
    resultsPanel.classList.remove("hidden");
  } catch (err) {
    showError(err.message || "Unable to analyze the uploaded image.");
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze Lesion";
  }
});

checkHealth();

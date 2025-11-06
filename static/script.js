const fileInput = document.getElementById("fileInput");
const clearBtn = document.getElementById("clearBtn");
const originalImg = document.getElementById("originalImg");
const processedImg = document.getElementById("processedImg");
const filterSelect = document.getElementById("filterSelect");
const dynamicControls = document.getElementById("dynamicControls");
const applyBtn = document.getElementById("applyBtn");
const downloadBtn = document.getElementById("downloadBtn");

let currentFile = null;
let currentBlob = null;

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  currentFile = file;
  originalImg.src = URL.createObjectURL(file);
  processedImg.src = "";
  clearBtn.disabled = false;
  applyBtn.disabled = false;
  if (currentBlob) {
    URL.revokeObjectURL(currentBlob);
    currentBlob = null;
  }
});

clearBtn.addEventListener("click", () => {
  fileInput.value = "";
  originalImg.src = "";
  processedImg.src = "";
  applyBtn.disabled = true;
  clearBtn.disabled = true;
  if (currentBlob) {
    URL.revokeObjectURL(currentBlob);
    currentBlob = null;
  }
});

filterSelect.addEventListener("change", () => {
  buildControls();
});

function addNumber(name, label, min, max, step, def) {
  const wrap = document.createElement("div");
  wrap.innerHTML = `
    <label>${label}<br/>
      <input type="number" id="num_${name}" min="${min}" max="${max}" step="${step}" value="${def}" />
    </label>`;
  dynamicControls.appendChild(wrap);
}

function addRange(name, label, min, max, step, def) {
  const wrap = document.createElement("div");
  wrap.innerHTML = `
    <label>${label} <small id="lab_${name}">${def}</small><br/>
      <input type="range" id="rng_${name}" min="${min}" max="${max}" step="${step}" value="${def}" />
    </label>`;
  dynamicControls.appendChild(wrap);
  const rng = wrap.querySelector(`#rng_${name}`);
  const lab = wrap.querySelector(`#lab_${name}`);
  rng.addEventListener("input", () => lab.textContent = rng.value);
}

function buildControls() {
  dynamicControls.innerHTML = "";
  switch (filterSelect.value) {
    case "blur":
      addNumber("ksize", "Kernel Size (odd)", 1, 99, 2, 5);
      break;
    case "median":
      addNumber("ksize", "Kernel Size (odd)", 1, 99, 2, 5);
      break;
    case "bilateral":
      addNumber("diameter", "Diameter", 1, 31, 1, 9);
      addNumber("sigma_color", "Sigma Color", 1, 200, 1, 75);
      addNumber("sigma_space", "Sigma Space", 1, 200, 1, 75);
      break;
    case "sharpen":
      addRange("amount", "Amount", 0, 3, 0.1, 1.0);
      break;
    case "unsharp":
      addRange("strength", "Strength", 0, 3, 0.1, 1.5);
      addRange("sigma", "Sigma", 0.1, 5, 0.1, 1.0);
      break;
    case "canny":
      addNumber("t1", "Threshold 1", 0, 500, 1, 100);
      addNumber("t2", "Threshold 2", 0, 500, 1, 200);
      break;
    case "sobel":
    case "laplacian":
      addNumber("ksize", "Kernel Size (odd)", 1, 7, 2, 3);
      break;
    case "clahe":
      addRange("clip", "Clip Limit", 1, 6, 0.1, 2.0);
      addNumber("tile", "Tile Grid", 2, 16, 1, 8);
      break;
    case "hsv":
      addRange("h_shift", "Hue Shift (°)", -30, 30, 1, 0);
      addRange("s_mult", "Saturation ×", 0.5, 2.0, 0.05, 1.0);
      addRange("v_mult", "Value ×", 0.5, 2.0, 0.05, 1.0);
      break;
    case "brightness_contrast":
      addRange("alpha", "Contrast ×", 0.5, 3.0, 0.05, 1.0);
      addNumber("beta", "Brightness (+/-)", -100, 100, 1, 0);
      break;
    case "vignette":
      addRange("strength", "Strength", 0.1, 1.0, 0.05, 0.6);
      break;
    case "cartoon":
      addNumber("passes", "Smoothing Passes", 1, 6, 1, 2);
      addNumber("levels", "Color Levels", 2, 32, 1, 8);
      break;
    case "threshold":
      addNumber("block", "Adaptive Block (odd)", 3, 99, 2, 11);
      addNumber("C", "Adaptive C", -10, 10, 1, 2);
      break;
    case "morphology":
      addNumber("ksize", "Kernel Size (odd)", 1, 31, 2, 3);
      addNumber("iters", "Iterations", 1, 10, 1, 1);
      // small selector for operation
      const w = document.createElement("div");
      w.innerHTML = `
        <label>Operation<br/>
          <select id="op">
            <option value="erode">Erode</option>
            <option value="dilate">Dilate</option>
            <option value="open">Open</option>
            <option value="close">Close</option>
          </select>
        </label>`;
      dynamicControls.appendChild(w);
      break;
    case "color_quantize":
      addNumber("k", "Palette Size (k)", 2, 32, 1, 8);
      break;
    case "sketch":
      addRange("sigma", "Blur Sigma", 3, 40, 1, 15);
      break;
    default:
      // no extra controls
      break;
  }
}
buildControls();

applyBtn.addEventListener("click", async () => {
  if (!currentFile) return;
  const fd = new FormData();
  fd.append("image", currentFile);
  const params = {};
  // collect values from controls
  dynamicControls.querySelectorAll("input, select").forEach(el => {
    const id = el.id.replace(/^rng_|^num_/, "");
    if (el.type === "number" || el.type === "range") {
      const v = parseFloat(el.value);
      if (!isNaN(v)) params[id] = v;
    } else if (el.tagName === "SELECT") {
      params["op"] = el.value;
    }
  });
  fd.append("filter", filterSelect.value);
  fd.append("params", JSON.stringify(params));

  processedImg.src = "";
  if (currentBlob) { URL.revokeObjectURL(currentBlob); currentBlob = null; }

  const res = await fetch("/process", { method: "POST", body: fd });
  if (!res.ok) {
    alert("Processing failed");
    return;
  }
  const blob = await res.blob();
  currentBlob = URL.createObjectURL(blob);
  processedImg.src = currentBlob;
  downloadBtn.href = currentBlob;
});

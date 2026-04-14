// Global utilities for DP-KYC frontend

// Auto-check if model is ready and update nav indicator
async function checkModelStatus() {
  try {
    const res = await fetch("/api/train/status");
    const d   = await res.json();
    const indicator = document.getElementById("modelIndicator");
    if (indicator) {
      indicator.textContent = d.ready ? "● Model Ready" : "● Not Trained";
      indicator.style.color = d.ready ? "var(--green)" : "var(--red)";
    }
  } catch (_) {}
}

document.addEventListener("DOMContentLoaded", () => {
  checkModelStatus();
});

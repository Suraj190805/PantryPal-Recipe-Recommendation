/* PantryPal — Frontend Application Logic */

(() => {
  "use strict";

  const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB

  const state = {
    supportedIngredients: [],
    selectedFile: null,
    predictions: [],
    basket: new Set(),
    lastMatchData: null,
  };

  // DOM References
  const statusPill = document.getElementById("model-status-pill");
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const cameraInput = document.getElementById("camera-input");
  const browseBtn = document.getElementById("browse-btn");
  const cameraBtn = document.getElementById("camera-btn");
  const uploadPlaceholder = document.getElementById("upload-placeholder");
  const previewContainer = document.getElementById("preview-container");
  const imagePreview = document.getElementById("image-preview");
  const reuploadBtn = document.getElementById("reupload-btn");
  const analyzeBtn = document.getElementById("analyze-btn");
  const predictLoader = document.getElementById("predict-loader");
  const predictionsPanel = document.getElementById("predictions-panel");
  const predictionsList = document.getElementById("predictions-list");

  const ingredientInput = document.getElementById("ingredient-input");
  const ingredientSuggestions = document.getElementById("ingredient-suggestions");
  const addIngredientBtn = document.getElementById("add-ingredient-btn");
  const quickPickChips = document.getElementById("quick-pick-chips");
  const basketCount = document.getElementById("basket-count");
  const basketTags = document.getElementById("basket-tags");
  const clearBasketBtn = document.getElementById("clear-basket-btn");
  const staplesListEl = document.getElementById("staples-list");
  const vegOnlyToggle = document.getElementById("veg-only-toggle");
  const findRecipesBtn = document.getElementById("find-recipes-btn");

  const resultsSection = document.getElementById("results-section");
  const resultsStats = document.getElementById("results-stats");
  const matchLoader = document.getElementById("match-loader");
  const exactGrid = document.getElementById("exact-recipes-grid");
  const nearGrid = document.getElementById("near-recipes-grid");

  const modal = document.getElementById("recipe-modal");
  const modalBackdrop = document.getElementById("modal-backdrop");
  const modalCloseBtn = document.getElementById("modal-close-btn");
  const modalBody = document.getElementById("modal-body");
  const toastContainer = document.getElementById("toast-container");

  function formatName(name) {
    return String(name).replace(/_/g, " ");
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const el = document.createElement("div");
    el.className = `toast ${type}`;
    el.textContent = message;
    toastContainer.appendChild(el);
    setTimeout(() => el.remove(), 4000);
  }

  async function initApp() {
    await Promise.all([loadHealth(), loadIngredients()]);
    renderBasket();
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      const modeLabels = {
        mock: "Demo Mode (Mock ML)",
        clip: "CLIP Vision (Zero-Shot)",
        onnx: "ONNX Model",
        pytorch: "PyTorch Model",
      };
      const modeLabel = modeLabels[data.model_mode] || `${String(data.model_mode).toUpperCase()} Model`;
      statusPill.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span>${escapeHtml(modeLabel)} · ${data.recipes_loaded} recipes</span>`;
    } catch {
      statusPill.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span>API Offline</span>`;
    }
  }

  async function loadIngredients() {
    try {
      const res = await fetch("/api/ingredients");
      if (!res.ok) return;
      const data = await res.json();
      state.supportedIngredients = data.ingredients || [];

      if (Array.isArray(data.staples) && data.staples.length) {
        staplesListEl.textContent = data.staples.map(formatName).join(", ");
      }

      ingredientSuggestions.innerHTML = state.supportedIngredients
        .map((ing) => `<option value="${escapeHtml(ing)}">${escapeHtml(formatName(ing))}</option>`)
        .join("");

      const quickList = [
        "onion", "tomato", "potato", "paneer", "egg", "ginger",
        "garlic", "rice", "cauliflower", "peas", "chickpeas", "lentils",
        "chicken", "pasta", "spinach", "mushroom"
      ];
      quickPickChips.innerHTML = quickList
        .map(
          (ing) =>
            `<button type="button" class="quick-chip" data-ing="${escapeHtml(ing)}">+ ${escapeHtml(formatName(ing))}</button>`
        )
        .join("");
    } catch {
      showToast("Could not load ingredient vocabulary.", "error");
    }
  }

  // File Handling & Camera Capture
  function handleFileSelected(file) {
    if (!file) return;

    if (file.size > MAX_FILE_SIZE_BYTES) {
      showToast("File exceeds the 10 MB upload limit.", "error");
      return;
    }

    state.selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      imagePreview.src = e.target.result;
      uploadPlaceholder.classList.add("hidden");
      previewContainer.classList.remove("hidden");
    };
    reader.readAsDataURL(file);

    // Automatically run prediction upon upload, keeping Step 2 confirmation explicit
    predictIngredients(file);
  }

  async function predictIngredients(file) {
    predictLoader.classList.remove("hidden");
    predictionsPanel.classList.add("hidden");
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append("image", file);

    try {
      const res = await fetch("/api/predict", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.message || "Prediction request failed");
      }

      state.predictions = data.predictions || [];

      // Add detected predictions into basket first so checkboxes render checked
      state.predictions.forEach((p) => state.basket.add(p.ingredient));
      renderPredictions();
      renderBasket();
      showToast(`Detected ${state.predictions.length} ingredient(s). Confirm below to search.`, "success");
    } catch (err) {
      showToast(err.message || "Failed to analyze photo.", "error");
    } finally {
      predictLoader.classList.add("hidden");
      analyzeBtn.disabled = false;
    }
  }

  function renderPredictions() {
    if (!state.predictions.length) {
      predictionsList.innerHTML = `<li class="helper-text">No ingredients passed the confidence threshold. Try adding items manually.</li>`;
      predictionsPanel.classList.remove("hidden");
      return;
    }

    predictionsList.innerHTML = state.predictions
      .map((pred) => {
        const pct = Math.round(pred.confidence * 100);
        const label = pred.confidence_label || "Low";
        const badgeClass = `conf-${label.toLowerCase()}`;
        const checked = state.basket.has(pred.ingredient) ? "checked" : "";
        return `
          <li class="prediction-item">
            <label class="prediction-label">
              <input type="checkbox" class="pred-toggle" data-ing="${escapeHtml(pred.ingredient)}" ${checked} />
              <span>${escapeHtml(formatName(pred.ingredient))}</span>
            </label>
            <span class="confidence-badge ${badgeClass}">${escapeHtml(label)} · ${pct}%</span>
          </li>
        `;
      })
      .join("");

    predictionsPanel.classList.remove("hidden");
  }

  function addIngredientToBasket(raw) {
    const cleaned = raw.trim().toLowerCase().replace(/\s+/g, "_");
    if (!cleaned) return;
    state.basket.add(cleaned);
    ingredientInput.value = "";
    renderBasket();
    if (state.predictions.length) renderPredictions();
  }

  function renderBasket() {
    const items = Array.from(state.basket);
    basketCount.textContent = String(items.length);
    findRecipesBtn.disabled = items.length === 0;

    if (!items.length) {
      basketTags.innerHTML = `<p class="empty-basket-msg">No ingredients selected yet. Upload a photo or add items above.</p>`;
      return;
    }

    basketTags.innerHTML = items
      .map(
        (ing) => `
          <span class="ingredient-tag">
            ${escapeHtml(formatName(ing))}
            <button type="button" class="tag-remove" data-ing="${escapeHtml(ing)}" aria-label="Remove ${escapeHtml(formatName(ing))}">✕</button>
          </span>
        `
      )
      .join("");
  }

  async function findRecipes() {
    const ingredients = Array.from(state.basket);
    if (!ingredients.length) return;

    resultsSection.classList.remove("hidden");
    matchLoader.classList.remove("hidden");
    findRecipesBtn.disabled = true;

    try {
      const res = await fetch("/api/recipes/match", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ingredients }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.message || "Matching failed");

      state.lastMatchData = data;
      renderRecipes();
      resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showToast(err.message || "Could not match recipes.", "error");
    } finally {
      matchLoader.classList.add("hidden");
      findRecipesBtn.disabled = state.basket.size === 0;
    }
  }

  function renderRecipes() {
    if (!state.lastMatchData) return;

    const vegOnly = vegOnlyToggle.checked;
    const filterFn = (m) => !vegOnly || m.recipe.vegetarian === true;

    const exact = (state.lastMatchData.exact_matches || []).filter(filterFn);
    const near = (state.lastMatchData.near_matches || []).filter(filterFn);

    resultsStats.textContent = `${exact.length} exact · ${near.length} near matches`;

    exactGrid.innerHTML = exact.length
      ? exact.map((m) => buildRecipeCard(m, true)).join("")
      : `<div class="empty-state">No exact matches yet. Try adding one more ingredient or check the near matches below!</div>`;

    nearGrid.innerHTML = near.length
      ? near.map((m) => buildRecipeCard(m, false)).join("")
      : `<div class="empty-state">No near matches found for the current filter.</div>`;
  }

  function buildRecipeCard(match, isExact) {
    const r = match.recipe;
    const pct = Math.min(Math.round(match.match_score * 100), 100);
    const diffClass = `diff-${(r.difficulty || "easy").toLowerCase()}`;
    const vegBadge = r.vegetarian ? "🌿 Veg" : "🥚 Egg";

    let missingHtml = "";
    if (!isExact && Array.isArray(match.missing_ingredients) && match.missing_ingredients.length) {
      const missingText = match.missing_ingredients.map(formatName).join(", ");
      const subs = (match.substitution_suggestions || [])
        .map((s) => `${formatName(s.missing_ingredient)} → ${s.substitutes.map(formatName).join(" / ")}`)
        .join("; ");
      missingHtml = `
        <div class="missing-box">
          <strong>Missing:</strong> ${escapeHtml(missingText)}
          ${subs ? `<div class="sub-hint">💡 Try: ${escapeHtml(subs)}</div>` : ""}
        </div>
      `;
    }

    return `
      <article class="recipe-card">
        <div>
          <div class="recipe-card-top">
            <h4 class="recipe-title">${escapeHtml(r.title)}</h4>
            <span class="score-pill ${isExact ? "exact" : ""}">${isExact ? "100% Ready" : `${pct}% Match`}</span>
          </div>
          <p class="recipe-desc">${escapeHtml(r.description || "")}</p>
        </div>

        <div class="recipe-meta">
          <span class="meta-chip ${diffClass}">${escapeHtml(r.difficulty || "easy")}</span>
          <span class="meta-chip">⏱ ${escapeHtml(r.time_minutes)} min</span>
          <span class="meta-chip">🍽 ${escapeHtml(r.servings)} servings</span>
          <span class="meta-chip">${vegBadge}</span>
        </div>

        ${missingHtml}

        <button type="button" class="btn btn-outline btn-sm view-recipe-btn" data-id="${escapeHtml(r.id)}">
          View Steps &amp; Ingredients
        </button>
      </article>
    `;
  }

  function openRecipeModal(recipeId) {
    if (!state.lastMatchData) return;
    const all = [
      ...(state.lastMatchData.exact_matches || []),
      ...(state.lastMatchData.near_matches || []),
    ];
    const match = all.find((m) => m.recipe.id === recipeId);
    if (!match) return;

    const r = match.recipe;
    modalBody.innerHTML = `
      <h2 id="modal-title">${escapeHtml(r.title)}</h2>
      <p class="recipe-desc">${escapeHtml(r.description || "")}</p>
      <div class="recipe-meta" style="margin: 12px 0;">
        <span class="meta-chip">${escapeHtml(r.difficulty)}</span>
        <span class="meta-chip">⏱ ${escapeHtml(r.time_minutes)} min</span>
        <span class="meta-chip">🍽 ${escapeHtml(r.servings)} servings</span>
        <span class="meta-chip">${r.vegetarian ? "🌿 Vegetarian" : "🥚 Non-Veg (Egg)"}</span>
      </div>
      <h3>Required Ingredients</h3>
      <p>${(r.required || []).map((i) => escapeHtml(formatName(i))).join(", ")}</p>
      ${
        r.optional && r.optional.length
          ? `<h3>Optional</h3><p>${r.optional.map((i) => escapeHtml(formatName(i))).join(", ")}</p>`
          : ""
      }
      ${
        r.staples && r.staples.length
          ? `<h3>Pantry Staples</h3><p>${r.staples.map((i) => escapeHtml(formatName(i))).join(", ")}</p>`
          : ""
      }
      <h3>Steps</h3>
      <ol class="modal-steps">
        ${(r.steps || []).map((step) => `<li>${escapeHtml(step)}</li>`).join("")}
      </ol>
    `;

    modal.classList.remove("hidden");
  }

  function closeModal() {
    modal.classList.add("hidden");
  }

  // Event Listeners
  browseBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  cameraBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    cameraInput.click();
  });

  reuploadBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    fileInput.value = "";
    fileInput.click();
  });

  analyzeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (state.selectedFile) predictIngredients(state.selectedFile);
  });

  fileInput.addEventListener("change", (e) => handleFileSelected(e.target.files[0]));
  cameraInput.addEventListener("change", (e) => handleFileSelected(e.target.files[0]));

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });

  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));

  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    handleFileSelected(e.dataTransfer.files[0]);
  });

  predictionsList.addEventListener("change", (e) => {
    if (!e.target.classList.contains("pred-toggle")) return;
    const ing = e.target.dataset.ing;
    if (e.target.checked) state.basket.add(ing);
    else state.basket.delete(ing);
    renderBasket();
  });

  addIngredientBtn.addEventListener("click", () => addIngredientToBasket(ingredientInput.value));
  ingredientInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      addIngredientToBasket(ingredientInput.value);
    }
  });

  quickPickChips.addEventListener("click", (e) => {
    const chip = e.target.closest(".quick-chip");
    if (chip) addIngredientToBasket(chip.dataset.ing);
  });

  basketTags.addEventListener("click", (e) => {
    if (!e.target.classList.contains("tag-remove")) return;
    state.basket.delete(e.target.dataset.ing);
    renderBasket();
    if (state.predictions.length) renderPredictions();
  });

  clearBasketBtn.addEventListener("click", () => {
    state.basket.clear();
    renderBasket();
    if (state.predictions.length) renderPredictions();
  });

  vegOnlyToggle.addEventListener("change", renderRecipes);
  findRecipesBtn.addEventListener("click", findRecipes);

  resultsSection.addEventListener("click", (e) => {
    const btn = e.target.closest(".view-recipe-btn");
    if (btn) openRecipeModal(btn.dataset.id);
  });

  modalCloseBtn.addEventListener("click", closeModal);
  modalBackdrop.addEventListener("click", closeModal);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !modal.classList.contains("hidden")) {
      closeModal();
    }
  });

  document.addEventListener("DOMContentLoaded", initApp);
})();

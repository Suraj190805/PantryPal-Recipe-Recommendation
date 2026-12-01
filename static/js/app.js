/* PantryPal — Frontend Application Logic */

(() => {
  "use strict";

  const MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024; // 10 MB
  const CATALOG_PAGE_SIZE = 9;

  const state = {
    supportedIngredients: [],
    selectedFile: null,
    predictions: [],
    basket: new Set(),
    lastMatchData: null,
    catalogRecipes: [],
    catalogFilter: "all",
    catalogSearch: "",
    catalogPage: 1,
    catalogTotalPages: 1,
  };

  // DOM References
  const statusPill = document.getElementById("model-status-pill");
  const heroRecipeCount = document.getElementById("hero-recipe-count");
  const navMatchesLink = document.getElementById("nav-matches-link");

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

  const catalogGrid = document.getElementById("catalog-grid");
  const catalogSearchInput = document.getElementById("catalog-search");
  const catalogFilterPills = document.querySelectorAll(".filter-pill");
  const catalogPagination = document.getElementById("catalog-pagination");
  const catalogPrevBtn = document.getElementById("catalog-prev-btn");
  const catalogNextBtn = document.getElementById("catalog-next-btn");
  const catalogPageInfo = document.getElementById("catalog-page-info");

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

  // ── Bespoke SVG Dish Artwork ──────────────────────────────────────
  function buildDishIllustration(recipe) {
    const title = (recipe.title || "").toLowerCase();
    const req = (recipe.required || []).join(" ").toLowerCase();

    if (title.includes("rice") || title.includes("pulao") || title.includes("biryani") || title.includes("khichdi") || req.includes("rice")) {
      return `
        <svg class="dish-art-svg" viewBox="0 0 160 130" fill="none" aria-hidden="true">
          <path class="card-steam" d="M62 34c-4-7 4-12 0-19M82 30c-4-8 4-13 0-20M102 35c-4-7 4-12 0-18" stroke="#C84B31" stroke-width="1.6" stroke-linecap="round"/>
          <ellipse cx="80" cy="108" rx="52" ry="8" fill="#E3D7C4"/>
          <path d="M32 68c0 24 21 38 48 38s48-14 48-38H32Z" fill="#FFFFFF" stroke="#CFC4B4" stroke-width="1.5"/>
          <path d="M40 68c6-16 20-24 40-24s34 8 40 24H40Z" fill="#F7E5B7"/>
          <circle cx="64" cy="60" r="3" fill="#C84B31"/>
          <circle cx="84" cy="54" r="3.2" fill="#3A6B4C"/>
          <circle cx="96" cy="62" r="2.8" fill="#D99B26"/>
          <path d="M74 47c4-3 9-2 11 2-4 3-9 2-11-2Z" fill="#2D5A3C"/>
        </svg>
      `;
    }

    if (title.includes("dal") || title.includes("curry") || title.includes("masala") || title.includes("paneer") || title.includes("soup") || title.includes("palak")) {
      const brothColor = title.includes("palak") || title.includes("spinach") ? "#4A7C59" : "#D97B29";
      const innerColor = title.includes("palak") || title.includes("spinach") ? "#5D946D" : "#E8983E";
      return `
        <svg class="dish-art-svg" viewBox="0 0 160 130" fill="none" aria-hidden="true">
          <path class="card-steam" d="M64 36c-4-7 4-12 0-19M84 32c-4-8 4-13 0-20M100 37c-4-7 4-12 0-18" stroke="#C84B31" stroke-width="1.6" stroke-linecap="round"/>
          <ellipse cx="80" cy="108" rx="50" ry="8" fill="#E3D7C4"/>
          <path d="M34 66c0 24 20 38 46 38s46-14 46-38H34Z" fill="#2E2B28"/>
          <ellipse cx="80" cy="66" rx="46" ry="12" fill="${brothColor}"/>
          <ellipse cx="80" cy="66" rx="40" ry="9" fill="${innerColor}"/>
          <rect x="66" y="61" width="10" height="8" rx="2" fill="#FFF7E6"/>
          <rect x="84" y="63" width="9" height="7" rx="2" fill="#FFF7E6"/>
          <path d="M76 60c3-3 8-2 10 1-3 3-8 2-10-1Z" fill="#2D5A3C"/>
        </svg>
      `;
    }

    if (title.includes("salad") || title.includes("raita") || title.includes("chaat")) {
      return `
        <svg class="dish-art-svg" viewBox="0 0 160 130" fill="none" aria-hidden="true">
          <ellipse cx="80" cy="106" rx="50" ry="8" fill="#E3D7C4"/>
          <path d="M34 68c0 22 20 35 46 35s46-13 46-35H34Z" fill="#FFFFFF" stroke="#CFC4B4" stroke-width="1.5"/>
          <circle cx="62" cy="62" r="11" fill="#4A7C59"/>
          <circle cx="94" cy="62" r="11" fill="#639A67"/>
          <circle cx="78" cy="56" r="12" fill="#3A6B4C"/>
          <circle cx="70" cy="64" r="5" fill="#D64933"/>
          <circle cx="88" cy="64" r="4.5" fill="#F2C94C"/>
        </svg>
      `;
    }

    // Default: Cast-iron skillet / stir-fry / pasta / omelette
    return `
      <svg class="dish-art-svg" viewBox="0 0 160 130" fill="none" aria-hidden="true">
        <path class="card-steam" d="M62 36c-4-7 4-12 0-19M82 32c-4-8 4-13 0-20" stroke="#C84B31" stroke-width="1.6" stroke-linecap="round"/>
        <ellipse cx="76" cy="104" rx="46" ry="8" fill="#E3D7C4"/>
        <path d="M116 74h28" stroke="#2E2B28" stroke-width="6" stroke-linecap="round"/>
        <path d="M32 68c0 18 18 30 44 30s44-12 44-30H32Z" fill="#2E2B28"/>
        <ellipse cx="76" cy="68" rx="44" ry="12" fill="#3F3B37"/>
        <ellipse cx="76" cy="68" rx="38" ry="9" fill="#E9B44C"/>
        <circle cx="64" cy="67" r="4" fill="#C84B31"/>
        <circle cx="86" cy="69" r="3.5" fill="#2D5A3C"/>
        <circle cx="76" cy="64" r="3" fill="#FFF7E6"/>
      </svg>
    `;
  }

  async function initApp() {
    await Promise.all([loadHealth(), loadIngredients(), loadCatalog()]);
    renderBasket();
  }

  async function loadHealth() {
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("Health check failed");
      const data = await res.json();
      const modeLabels = {
        mock: "Demo Vision",
        clip: "CLIP Vision",
        onnx: "ONNX Vision",
        pytorch: "PyTorch Vision",
      };
      const modeLabel = modeLabels[data.model_mode] || `${String(data.model_mode).toUpperCase()} Vision`;
      statusPill.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span>${escapeHtml(modeLabel)} · ${data.recipes_loaded} recipes</span>`;
      if (heroRecipeCount && data.recipes_loaded) {
        heroRecipeCount.textContent = String(data.recipes_loaded);
      }
    } catch {
      statusPill.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span>Offline</span>`;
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

  // ── Explore Recipe Catalog ────────────────────────────────────────
  async function loadCatalog() {
    const params = new URLSearchParams({
      page: String(state.catalogPage),
      per_page: String(CATALOG_PAGE_SIZE),
    });

    if (state.catalogFilter === "veg") params.set("vegetarian", "true");
    if (state.catalogFilter === "quick") params.set("max_time", "20");
    if (state.catalogFilter === "easy") params.set("difficulty", "easy");
    if (state.catalogFilter === "medium") params.set("difficulty", "medium");

    try {
      const res = await fetch(`/api/recipes?${params.toString()}`);
      if (!res.ok) throw new Error("Failed to load recipes");
      const data = await res.json();
      state.catalogRecipes = data.recipes || [];
      state.catalogTotalPages = data.pages || 1;
      renderCatalog();
    } catch {
      catalogGrid.innerHTML = `<div class="empty-state">Could not load the recipe archive right now.</div>`;
    }
  }

  function renderCatalog() {
    const query = state.catalogSearch.trim().toLowerCase();
    const filtered = query
      ? state.catalogRecipes.filter((r) => {
          const inTitle = (r.title || "").toLowerCase().includes(query);
          const inDesc = (r.description || "").toLowerCase().includes(query);
          const inIngs = (r.required || []).some((i) => formatName(i).toLowerCase().includes(query));
          return inTitle || inDesc || inIngs;
        })
      : state.catalogRecipes;

    if (!filtered.length) {
      catalogGrid.innerHTML = `<div class="empty-state">No dishes match "${escapeHtml(state.catalogSearch)}". Try clearing your search or switching filters.</div>`;
    } else {
      catalogGrid.innerHTML = filtered.map((r, idx) => buildCatalogCard(r, idx)).join("");
    }

    if (state.catalogTotalPages > 1 && !query) {
      catalogPagination.classList.remove("hidden");
      catalogPageInfo.textContent = `Page ${state.catalogPage} of ${state.catalogTotalPages}`;
      catalogPrevBtn.disabled = state.catalogPage <= 1;
      catalogNextBtn.disabled = state.catalogPage >= state.catalogTotalPages;
    } else {
      catalogPagination.classList.add("hidden");
    }
  }

  function buildCatalogCard(r, idx) {
    const vegLabel = r.vegetarian ? "Vegetarian" : "Egg / Non-Veg";
    const cuisineLabel = r.cuisine || "Home Kitchen";
    const reqPills = (r.required || [])
      .slice(0, 5)
      .map((ing) => {
        const inBasket = state.basket.has(ing) ? "in-basket" : "";
        return `<span class="ing-pill-mini ${inBasket}">${escapeHtml(formatName(ing))}</span>`;
      })
      .join("");
    const extraCount =
      (r.required || []).length > 5
        ? `<span class="ing-pill-mini">+${r.required.length - 5} more</span>`
        : "";

    return `
      <article class="recipe-card" style="animation-delay: ${Math.min(idx * 45, 360)}ms;">
        <div class="dish-art-frame">
          <span class="dish-badge-top">${escapeHtml(cuisineLabel)}</span>
          ${buildDishIllustration(r)}
        </div>

        <div class="recipe-card-body">
          <div>
            <h4 class="recipe-title">${escapeHtml(r.title)}</h4>
            <p class="recipe-desc">${escapeHtml(r.description || "")}</p>
          </div>

          <div class="recipe-meta-line">
            <span>${escapeHtml(r.time_minutes)} min</span>
            <span class="meta-sep">·</span>
            <span style="text-transform: capitalize;">${escapeHtml(r.difficulty || "easy")}</span>
            <span class="meta-sep">·</span>
            <span>${escapeHtml(r.servings)} servings</span>
            <span class="meta-sep">·</span>
            <span class="${r.vegetarian ? "meta-veg" : ""}">${vegLabel}</span>
          </div>

          <div class="card-ingredients-preview" aria-label="Key ingredients">
            ${reqPills}${extraCount}
          </div>
        </div>

        <div class="recipe-card-footer">
          <button type="button" class="btn btn-outline btn-sm view-recipe-btn" data-source="catalog" data-id="${escapeHtml(r.id)}">
            View Recipe
          </button>
        </div>
      </article>
    `;
  }

  // ── File Handling & Camera Capture ────────────────────────────────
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
      state.predictions.forEach((p) => state.basket.add(p.ingredient));
      renderPredictions();
      renderBasket();
      showToast(`Detected ${state.predictions.length} ingredient(s). Confirm in your basket.`, "success");
    } catch (err) {
      showToast(err.message || "Failed to analyze photo.", "error");
    } finally {
      predictLoader.classList.add("hidden");
      analyzeBtn.disabled = false;
    }
  }

  function renderPredictions() {
    if (!state.predictions.length) {
      predictionsList.innerHTML = `<li class="helper-note">No ingredients passed the confidence threshold. Try adding items manually.</li>`;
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

  // ── Basket Management ─────────────────────────────────────────────
  function addIngredientToBasket(raw) {
    const cleaned = raw.trim().toLowerCase().replace(/\s+/g, "_");
    if (!cleaned) return;
    state.basket.add(cleaned);
    ingredientInput.value = "";
    renderBasket();
    if (state.predictions.length) renderPredictions();
    if (state.catalogRecipes.length) renderCatalog();
  }

  function renderBasket() {
    const items = Array.from(state.basket);
    basketCount.textContent = String(items.length);
    findRecipesBtn.disabled = items.length === 0;

    if (!items.length) {
      basketTags.innerHTML = `<p class="empty-basket-msg">Your basket is empty. Upload a photo or pick ingredients above.</p>`;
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

  // ── Recipe Matching ───────────────────────────────────────────────
  async function findRecipes() {
    const ingredients = Array.from(state.basket);
    if (!ingredients.length) return;

    resultsSection.classList.remove("hidden");
    if (navMatchesLink) navMatchesLink.classList.remove("hidden");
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

    resultsStats.textContent = `${exact.length} ready now · ${near.length} almost there`;

    exactGrid.innerHTML = exact.length
      ? exact.map((m, idx) => buildRecipeCard(m, true, idx)).join("")
      : `<div class="empty-state">No exact matches yet. Try adding one more ingredient or check the near matches below.</div>`;

    nearGrid.innerHTML = near.length
      ? near.map((m, idx) => buildRecipeCard(m, false, idx)).join("")
      : `<div class="empty-state">No near matches found for the current filter.</div>`;
  }

  function buildRecipeCard(match, isExact, idx) {
    const r = match.recipe;
    const pct = Math.min(Math.round(match.match_score * 100), 100);
    const vegLabel = r.vegetarian ? "Vegetarian" : "Egg / Non-Veg";
    const cuisineLabel = r.cuisine || "Home Kitchen";

    let missingHtml = "";
    if (!isExact && Array.isArray(match.missing_ingredients) && match.missing_ingredients.length) {
      const missingText = match.missing_ingredients.map(formatName).join(", ");
      const subs = (match.substitution_suggestions || [])
        .map((s) => `${formatName(s.missing_ingredient)} → ${s.substitutes.map(formatName).join(" / ")}`)
        .join("; ");
      missingHtml = `
        <div class="missing-box">
          <strong>Missing:</strong> ${escapeHtml(missingText)}
          ${subs ? `<div class="sub-hint">Swap: ${escapeHtml(subs)}</div>` : ""}
        </div>
      `;
    }

    const reqPills = (r.required || [])
      .slice(0, 5)
      .map((ing) => {
        const inBasket = state.basket.has(ing) ? "in-basket" : "";
        return `<span class="ing-pill-mini ${inBasket}">${escapeHtml(formatName(ing))}</span>`;
      })
      .join("");

    return `
      <article class="recipe-card" style="animation-delay: ${Math.min(idx * 45, 360)}ms;">
        <div class="dish-art-frame">
          <span class="dish-badge-top">${escapeHtml(cuisineLabel)}</span>
          <span class="score-pill ${isExact ? "exact" : ""}">${isExact ? "100% Ready" : `${pct}% Match`}</span>
          ${buildDishIllustration(r)}
        </div>

        <div class="recipe-card-body">
          <div>
            <h4 class="recipe-title">${escapeHtml(r.title)}</h4>
            <p class="recipe-desc">${escapeHtml(r.description || "")}</p>
          </div>

          <div class="recipe-meta-line">
            <span>${escapeHtml(r.time_minutes)} min</span>
            <span class="meta-sep">·</span>
            <span style="text-transform: capitalize;">${escapeHtml(r.difficulty || "easy")}</span>
            <span class="meta-sep">·</span>
            <span>${escapeHtml(r.servings)} servings</span>
            <span class="meta-sep">·</span>
            <span class="${r.vegetarian ? "meta-veg" : ""}">${vegLabel}</span>
          </div>

          <div class="card-ingredients-preview">
            ${reqPills}
          </div>

          ${missingHtml}
        </div>

        <div class="recipe-card-footer">
          <button type="button" class="btn btn-outline btn-sm view-recipe-btn" data-source="match" data-id="${escapeHtml(r.id)}">
            View Recipe
          </button>
        </div>
      </article>
    `;
  }

  // ── Interactive Recipe Detail Modal ───────────────────────────────
  function findRecipeById(recipeId, source) {
    if (source === "catalog") {
      const cat = state.catalogRecipes.find((r) => r.id === recipeId);
      if (cat) return cat;
    }
    if (state.lastMatchData) {
      const all = [
        ...(state.lastMatchData.exact_matches || []),
        ...(state.lastMatchData.near_matches || []),
      ];
      const match = all.find((m) => m.recipe.id === recipeId);
      if (match) return match.recipe;
    }
    return state.catalogRecipes.find((r) => r.id === recipeId) || null;
  }

  function openRecipeModal(recipeId, source) {
    const r = findRecipeById(recipeId, source);
    if (!r) return;

    const hasBasket = state.basket.size > 0;
    const reqListHtml = (r.required || [])
      .map((ing) => {
        const inPantry = state.basket.has(ing);
        const statusTag = hasBasket
          ? `<span class="ing-status-tag ${inPantry ? "have" : "need"}">${inPantry ? "In Pantry" : "Need"}</span>`
          : "";
        return `
          <li class="modal-ing-item">
            <label>
              <span class="modal-ing-left">
                <input type="checkbox" ${inPantry ? "checked" : ""} />
                <span>${escapeHtml(formatName(ing))}</span>
              </span>
              ${statusTag}
            </label>
          </li>
        `;
      })
      .join("");

    modalBody.innerHTML = `
      <div class="modal-hero">
        <span class="modal-cuisine">${escapeHtml(r.cuisine || "Indian")} · ${escapeHtml(r.difficulty || "easy")}</span>
        <h2 id="modal-title">${escapeHtml(r.title)}</h2>
        <p class="recipe-desc">${escapeHtml(r.description || "")}</p>
        <div class="recipe-meta-line" style="margin-top: 12px;">
          <span>${escapeHtml(r.time_minutes)} min</span>
          <span class="meta-sep">·</span>
          <span>${escapeHtml(r.servings)} servings</span>
          <span class="meta-sep">·</span>
          <span class="${r.vegetarian ? "meta-veg" : ""}">${r.vegetarian ? "Vegetarian" : "Non-Veg (Egg)"}</span>
        </div>
      </div>

      <div class="modal-grid">
        <div>
          <h3 class="modal-section-title">Ingredients</h3>
          <ul class="modal-ing-list">${reqListHtml}</ul>
          ${
            r.optional && r.optional.length
              ? `<h3 class="modal-section-title">Optional</h3><p class="helper-note">${r.optional.map((i) => escapeHtml(formatName(i))).join(", ")}</p>`
              : ""
          }
          ${
            r.staples && r.staples.length
              ? `<h3 class="modal-section-title" style="margin-top: 16px;">Pantry Staples</h3><p class="helper-note">${r.staples.map((i) => escapeHtml(formatName(i))).join(", ")}</p>`
              : ""
          }
        </div>

        <div>
          <h3 class="modal-section-title">Preparation <span class="helper-note" style="font-family: var(--font-sans); font-weight: 400;">(tap a step to mark done)</span></h3>
          <ol class="modal-steps">
            ${(r.steps || []).map((step) => `<li><span>${escapeHtml(step)}</span></li>`).join("")}
          </ol>
        </div>
      </div>
    `;

    modal.classList.remove("hidden");
  }

  function closeModal() {
    modal.classList.add("hidden");
  }

  // ── Event Listeners ───────────────────────────────────────────────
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
    if (state.catalogRecipes.length) renderCatalog();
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
    if (state.catalogRecipes.length) renderCatalog();
  });

  clearBasketBtn.addEventListener("click", () => {
    state.basket.clear();
    renderBasket();
    if (state.predictions.length) renderPredictions();
    if (state.catalogRecipes.length) renderCatalog();
  });

  vegOnlyToggle.addEventListener("change", renderRecipes);
  findRecipesBtn.addEventListener("click", findRecipes);

  resultsSection.addEventListener("click", (e) => {
    const btn = e.target.closest(".view-recipe-btn");
    if (btn) openRecipeModal(btn.dataset.id, btn.dataset.source);
  });

  catalogGrid.addEventListener("click", (e) => {
    const btn = e.target.closest(".view-recipe-btn");
    if (btn) openRecipeModal(btn.dataset.id, btn.dataset.source);
  });

  catalogFilterPills.forEach((pill) => {
    pill.addEventListener("click", () => {
      catalogFilterPills.forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.catalogFilter = pill.dataset.filter || "all";
      state.catalogPage = 1;
      loadCatalog();
    });
  });

  catalogSearchInput.addEventListener("input", (e) => {
    state.catalogSearch = e.target.value;
    renderCatalog();
  });

  catalogPrevBtn.addEventListener("click", () => {
    if (state.catalogPage > 1) {
      state.catalogPage -= 1;
      loadCatalog();
    }
  });

  catalogNextBtn.addEventListener("click", () => {
    if (state.catalogPage < state.catalogTotalPages) {
      state.catalogPage += 1;
      loadCatalog();
    }
  });

  modalBody.addEventListener("click", (e) => {
    const stepLi = e.target.closest(".modal-steps li");
    if (stepLi) {
      stepLi.classList.toggle("step-done");
    }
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

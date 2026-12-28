"use strict";

const API = {
  session: "/api/session",
  image: (imageId) => `/api/images/${encodeURIComponent(imageId)}`,
  review: (imageId) => `/api/reviews/${encodeURIComponent(imageId)}`,
  exclusion: (imageId) => `/api/exclusions/${encodeURIComponent(imageId)}`,
  finalize: "/api/finalize",
  outOfFrameRange: "/api/out-of-frame-range",
};

const VISIBLE_STATES = new Set([
  "visible_unspecified",
  "visible_clear",
  "visible_blurred",
  "visible_partial",
  "visible_stationary",
]);

const VISIBILITY_LABELS = {
  visible_unspecified: "Visible ball",
  visible_clear: "Clearly visible",
  visible_blurred: "Motion-blurred",
  visible_partial: "Partly visible",
  visible_stationary: "Stationary",
  occluded: "Fully hidden",
  out_of_frame: "Outside picture",
};

const COLORS = {
  proposal: "#f0b34b",
  proposalFill: "rgba(240, 179, 75, 0.13)",
  selected: "#f04e98",
  selectedFill: "rgba(240, 78, 152, 0.13)",
  handle: "#f3f7f8",
};

const state = {
  session: null,
  items: [],
  index: 0,
  image: null,
  imageLoadToken: 0,
  draft: emptyDraft(),
  dirty: false,
  saving: false,
  drawMode: false,
  showSuggestions: true,
  contrastView: false,
  rejectedByImage: new Map(),
  pointerOperation: null,
  loupePoint: null,
  toastTimer: null,
};

const elements = {};

document.addEventListener("DOMContentLoaded", initialize);

function initialize() {
  collectElements();
  bindEvents();
  loadSession();
}

function collectElements() {
  const ids = [
    "batchName",
    "progressFill",
    "progressText",
    "finishButton",
    "sourceFrame",
    "timecode",
    "drawButton",
    "markSpareButton",
    "undoSpareButton",
    "spareSummary",
    "playState",
    "ballContext",
    "clearButton",
    "suggestionToggle",
    "contrastToggle",
    "canvasViewport",
    "reviewCanvas",
    "stageMessage",
    "stageMessageTitle",
    "stageMessageBody",
    "cursorReadout",
    "drawHint",
    "previousButton",
    "jumpInput",
    "nextDraftButton",
    "rangeEndInput",
    "saveRangeButton",
    "frameTotal",
    "savedIndicator",
    "saveButton",
    "saveNextButton",
    "excludeNextButton",
    "decisionGrid",
    "decisionState",
    "aiDraftCard",
    "aiDraftTitle",
    "aiDraftConfidence",
    "aiDraftDetail",
    "aiDraftAdvice",
    "validationMessage",
    "loupeCanvas",
    "loupeStatus",
    "proposalCount",
    "proposalList",
    "boxSource",
    "boxX",
    "boxY",
    "boxWidth",
    "boxHeight",
    "toast",
    "finishDialog",
    "finishTitle",
    "finishCopy",
    "finishStats",
    "finishErrors",
    "goToUnfinishedButton",
    "confirmFinishButton",
    "completionScreen",
    "returnButton",
  ];

  for (const id of ids) {
    elements[id] = document.getElementById(id);
  }

  elements.canvasContext = elements.reviewCanvas.getContext("2d");
  elements.loupeContext = elements.loupeCanvas.getContext("2d");
  elements.decisionButtons = [...document.querySelectorAll(".decision-card")];
  elements.coordinateInputs = [
    elements.boxX,
    elements.boxY,
    elements.boxWidth,
    elements.boxHeight,
  ];
}

function bindEvents() {
  elements.markSpareButton.addEventListener("click", () => {
    if (state.saving || !validBoxArray(state.draft.bbox)) return;
    state.draft.spare_balls.push([...state.draft.bbox]);
    state.draft.bbox = null;
    state.draft.source_annotation_id = null;
    // Do not infer outside-picture from identifying a spare.
    state.draft.visibility = null;
    state.dirty = true;
    renderAllControls();
    renderFrame();
  });
  elements.undoSpareButton.addEventListener("click", () => {
    if (state.saving) return;
    state.draft.spare_balls.pop();
    state.dirty = true;
    renderAllControls();
    renderFrame();
  });
  elements.playState.addEventListener("change", () => {
    state.draft.play_state = elements.playState.value;
    state.dirty = true;
    renderAllControls();
  });
  elements.ballContext.addEventListener("change", () => {
    state.draft.ball_context = elements.ballContext.value;
    state.dirty = true;
    renderAllControls();
  });
  elements.drawButton.addEventListener("click", toggleDrawMode);
  elements.clearButton.addEventListener("click", rejectOrClearBox);
  elements.suggestionToggle.addEventListener("change", (event) => {
    state.showSuggestions = event.target.checked;
    renderProposalList();
    renderFrame();
  });
  elements.contrastToggle.addEventListener("change", (event) => {
    state.contrastView = event.target.checked;
    reloadVisualOnly();
  });

  for (const button of elements.decisionButtons) {
    button.addEventListener("click", () => chooseVisibility(button.dataset.visibility));
  }

  elements.reviewCanvas.addEventListener("pointerdown", onCanvasPointerDown);
  elements.reviewCanvas.addEventListener("pointermove", onCanvasPointerMove);
  elements.reviewCanvas.addEventListener("pointerup", onCanvasPointerUp);
  elements.reviewCanvas.addEventListener("pointercancel", onCanvasPointerUp);
  elements.reviewCanvas.addEventListener("pointerleave", onCanvasPointerLeave);
  elements.reviewCanvas.addEventListener("contextmenu", (event) => event.preventDefault());

  for (const input of elements.coordinateInputs) {
    input.addEventListener("change", updateBoxFromInputs);
    input.addEventListener("input", () => {
      elements.validationMessage.textContent = "";
    });
  }

  elements.previousButton.addEventListener("click", () => navigateTo(state.index - 1));
  elements.saveButton.addEventListener("click", () => saveReview(false));
  elements.saveNextButton.addEventListener("click", () => saveReview(true));
  elements.excludeNextButton.addEventListener("click", excludeAndNext);
  elements.jumpInput.addEventListener("change", jumpFromInput);
  elements.nextDraftButton.addEventListener("click", goToNextDraft);
  elements.saveRangeButton.addEventListener("click", saveOutOfFrameRange);
  elements.jumpInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      jumpFromInput();
    }
  });

  elements.finishButton.addEventListener("click", openFinishDialog);
  elements.confirmFinishButton.addEventListener("click", finalizeBatch);
  elements.goToUnfinishedButton.addEventListener("click", goToFirstUnfinished);
  elements.returnButton.addEventListener("click", () => {
    elements.completionScreen.hidden = true;
  });

  document.addEventListener("keydown", handleKeyboardShortcut);
  window.addEventListener("beforeunload", (event) => {
    if (state.dirty) {
      event.preventDefault();
      event.returnValue = "";
    }
  });
}

async function loadSession() {
  setStageMessage("Loading review batch", "Reading the prepared match frames…");
  setControlsEnabled(false);

  try {
    const payload = await fetchJson(API.session);
    const items = normalizeItems(payload);
    if (items.length === 0) {
      throw new Error("This batch does not contain any review frames.");
    }

    state.session = payload;
    state.items = items;
    state.index = findInitialIndex(payload, items);
    elements.batchName.textContent = getBatchName(payload);
    elements.frameTotal.textContent = `of ${items.length}`;
    elements.jumpInput.max = String(items.length);
    elements.finishButton.disabled = false;
    await loadCurrentFrame();
  } catch (error) {
    setStageMessage(
      "Review batch could not be opened",
      readableError(error, "Start the local reviewer again and reload this page."),
      true,
    );
    elements.progressText.textContent = "Connection failed";
    showToast("Could not connect to the local review session.", true);
  }
}

function normalizeItems(payload) {
  const rawItems = payload.items ?? payload.current_items ?? payload.frames ?? [];
  if (!Array.isArray(rawItems)) {
    return [];
  }

  return rawItems
    .map((item) => {
      if (item && item.image) {
        return {
          image: item.image,
          proposals: Array.isArray(item.proposals) ? item.proposals : [],
          review: item.review ?? null,
          excluded: item.excluded ?? null,
          machineDraft: item.machine_draft ?? null,
        };
      }
      if (item && item.id != null) {
        return {
          image: item,
          proposals: [],
          review: item.review ?? null,
          excluded: item.excluded ?? null,
          machineDraft: item.machine_draft ?? null,
        };
      }
      return null;
    })
    .filter(Boolean);
}

function findInitialIndex(payload, items) {
  const explicitIndex = Number(payload.current_index);
  if (Number.isInteger(explicitIndex) && explicitIndex >= 0 && explicitIndex < items.length) {
    return explicitIndex;
  }

  if (payload.current_image_id != null) {
    const byId = items.findIndex((item) => String(item.image.id) === String(payload.current_image_id));
    if (byId >= 0) {
      return byId;
    }
  }

  const firstUnreviewed = items.findIndex((item) => !item.review && !item.excluded);
  return firstUnreviewed >= 0 ? firstUnreviewed : 0;
}

function getBatchName(payload) {
  const batch = payload.batch ?? payload.summary ?? {};
  if (typeof batch === "string" && batch.trim()) {
    return batch;
  }
  return (
    batch.display_name ??
    batch.name ??
    payload.batch_name ??
    payload.name ??
    "Ball annotation batch"
  );
}

async function loadCurrentFrame() {
  const item = currentItem();
  if (!item) {
    return;
  }

  state.pointerOperation = null;
  state.drawMode = false;
  state.showSuggestions = !item.review && !item.excluded;
  elements.suggestionToggle.checked = state.showSuggestions;
  state.draft = item.excluded ? emptyDraft() : draftFromReview(item.review ?? item.machineDraft);
  state.dirty = false;
  state.image = null;
  state.loupePoint = null;
  elements.validationMessage.textContent =
    !item.review && !item.excluded && item.machineDraft
      ? "AI draft ready — check the decision and box, then save to confirm it."
      : "";
  const loadToken = ++state.imageLoadToken;

  updateFrameChrome();
  renderAllControls();
  setStageMessage("Loading full-resolution frame", item.image.file_name ?? "Preparing image…");
  setControlsEnabled(false);

  const image = new Image();
  image.decoding = "async";
  image.onload = () => {
    if (loadToken !== state.imageLoadToken) {
      return;
    }
    state.image = image;
    elements.reviewCanvas.width = Number(item.image.width) || image.naturalWidth;
    elements.reviewCanvas.height = Number(item.image.height) || image.naturalHeight;
    hideStageMessage();
    setControlsEnabled(true);
    renderAllControls();
    renderFrame();
    updateLoupe(defaultLoupePoint());
    preloadNeighborImages();
  };
  image.onerror = () => {
    if (loadToken !== state.imageLoadToken) {
      return;
    }
    setStageMessage(
      "Frame image could not be loaded",
      `The local server did not return image ${item.image.id}.`,
      true,
    );
    setControlsEnabled(false);
  };
  image.src = reviewImageUrl(item);
}

function currentItem() {
  return state.items[state.index] ?? null;
}

function reloadVisualOnly() {
  const item = currentItem();
  if (!item || !state.image) {
    return;
  }
  const token = ++state.imageLoadToken;
  const replacement = new Image();
  replacement.decoding = "async";
  replacement.onload = () => {
    if (token !== state.imageLoadToken) return;
    state.image = replacement;
    renderFrame();
    updateLoupe(defaultLoupePoint());
  };
  replacement.onerror = () => {
    if (token !== state.imageLoadToken) return;
    state.contrastView = false;
    elements.contrastToggle.checked = false;
    showToast("Contrast view could not be loaded; the original frame is still available.", true);
  };
  replacement.src = reviewImageUrl(item);
}

function emptyDraft() {
  return { visibility: null, bbox: null, source_annotation_id: null, spare_balls: [], play_state: "unknown", ball_context: "unknown" };
}

function draftFromReview(review) {
  if (!review) {
    return emptyDraft();
  }
  return {
    visibility: review.visibility ?? null,
    bbox: validBoxArray(review.bbox) ? review.bbox.map(Number) : null,
    source_annotation_id: review.source_annotation_id ?? null,
    spare_balls: (review.spare_balls ?? []).map((box) => [...box]),
    play_state: review.play_state ?? "unknown",
    ball_context: review.ball_context ?? "unknown",
  };
}

function updateFrameChrome() {
  const item = currentItem();
  const frameIndex = item?.image?.source_frame_index;
  const timestamp = Number(item?.image?.source_timestamp_seconds ?? 0);
  elements.sourceFrame.textContent = frameIndex == null ? `#${item?.image?.id ?? "—"}` : `#${frameIndex}`;
  elements.timecode.textContent = formatTimecode(timestamp);
  elements.jumpInput.value = String(state.index + 1);
  elements.previousButton.disabled = state.index === 0 || state.saving;
  elements.nextDraftButton.disabled = state.saving || findNextDraftIndex() < 0;
  elements.saveRangeButton.disabled = state.saving || Boolean(item?.review || item?.excluded);
  elements.rangeEndInput.min = String(state.index + 1);
  elements.rangeEndInput.max = String(Math.min(state.items.length, state.index + 300));
  updateProgress();
}

function updateProgress() {
  const reviewed = state.items.filter((item) => Boolean(item.review)).length;
  const excluded = state.items.filter((item) => Boolean(item.excluded)).length;
  const total = state.items.length;
  const prepared = state.items.filter((item) => Boolean(item.machineDraft)).length;
  const percent = total === 0 ? 0 : ((reviewed + excluded) / total) * 100;
  elements.progressFill.style.width = `${percent}%`;
  elements.progressText.textContent = `${reviewed} reviewed · ${excluded} excluded · ${total} total · ${prepared} AI choices prepared`;
  elements.finishButton.disabled = total === 0 || state.saving;
}

function renderAllControls() {
  renderDecision();
  renderMachineDraftDetail();
  renderProposalList();
  renderCoordinateInputs();
  renderSaveState();
  renderFrame();
}

function renderMachineDraftDetail() {
  const item = currentItem();
  const draft = !item?.review && !item?.excluded ? item?.machineDraft : null;
  elements.aiDraftCard.hidden = !draft;
  if (!draft) {
    return;
  }

  const guidance = draft.guidance ?? fallbackDraftGuidance(draft);
  const needsCloserLook = guidance.severity === "warning";
  elements.aiDraftCard.classList.toggle("is-warning", needsCloserLook);
  elements.aiDraftTitle.textContent = needsCloserLook
    ? "Needs a closer look"
    : guidance.title ?? "AI choice ready";
  elements.aiDraftConfidence.textContent =
    guidance.confidence_label ?? formatDraftConfidence(draft.confidence);
  elements.aiDraftDetail.textContent =
    guidance.detail ?? "Check the AI choice before confirming this frame.";
  elements.aiDraftAdvice.textContent = needsCloserLook
    ? "Inspect this one carefully. Correct the box or choice if needed, then save."
    : "If it looks right, use Save & next. Otherwise correct it first.";
}

function fallbackDraftGuidance(draft) {
  const visibility = draft?.visibility;
  const detail =
    visibility === "occluded"
      ? "The AI thinks the ball is fully hidden in this frame."
      : visibility === "out_of_frame"
        ? "The AI thinks the ball is outside the camera view."
        : "The AI thinks the marked box contains the ball.";
  return {
    severity: Number(draft?.confidence) < 0.6 ? "warning" : "normal",
    title: "AI choice ready",
    detail,
    confidence_label: formatDraftConfidence(draft?.confidence),
  };
}

function formatDraftConfidence(confidence) {
  const value = Number(confidence);
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    return "Confidence not available";
  }
  const quality = value >= 0.8 ? "High" : value >= 0.6 ? "Medium" : "Low";
  return `${quality} confidence · ${Math.round(value * 100)}%`;
}

function renderDecision() {
  for (const button of elements.decisionButtons) {
    const selected = button.dataset.visibility === state.draft.visibility;
    button.classList.toggle("is-selected", selected);
    button.setAttribute("aria-pressed", String(selected));
  }

  const label = currentItem()?.excluded
    ? "Excluded from training"
    : VISIBILITY_LABELS[state.draft.visibility] ?? "Not decided";
  elements.decisionState.textContent = label;
  elements.decisionState.classList.toggle("is-selected", Boolean(state.draft.visibility));
}

function renderProposalList() {
  const item = currentItem();
  if (!item) {
    return;
  }
  const rejected = rejectedForCurrentImage();
  const proposals = item.proposals.filter((proposal) => !rejected.has(String(proposal.id)));
  elements.proposalCount.textContent = String(proposals.length);
  elements.proposalList.replaceChildren();

  if (!state.showSuggestions) {
    const copy = document.createElement("p");
    copy.className = "empty-copy";
    copy.textContent = "Suggestions are hidden. Turn them on above the image to compare boxes.";
    elements.proposalList.append(copy);
    return;
  }

  if (proposals.length === 0) {
    const copy = document.createElement("p");
    copy.className = "empty-copy";
    copy.textContent = "No suggestions remain. Draw the ball if you can see it.";
    elements.proposalList.append(copy);
    return;
  }

  proposals.forEach((proposal, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "proposal-button";
    button.classList.toggle(
      "is-selected",
      String(proposal.id) === String(state.draft.source_annotation_id),
    );
    button.innerHTML = `<strong>Suggestion ${index + 1}</strong><span>${formatConfidence(proposal.score)}</span>`;
    button.addEventListener("click", () => selectProposal(proposal));
    elements.proposalList.append(button);
  });
}

function renderCoordinateInputs() {
  const box = state.draft.bbox;
  const disabled = !box || !state.image || state.saving;
  const values = box ?? ["", "", "", ""];

  elements.coordinateInputs.forEach((input, index) => {
    input.disabled = disabled;
    input.value = values[index] === "" ? "" : formatCoordinate(values[index]);
  });

  elements.clearButton.disabled = disabled;
  if (!box) {
    elements.boxSource.textContent = "No box";
  } else if (state.draft.source_annotation_id != null) {
    const proposalIndex = currentItem()?.proposals.findIndex(
      (proposal) => String(proposal.id) === String(state.draft.source_annotation_id),
    );
    elements.boxSource.textContent = proposalIndex >= 0 ? `Suggestion ${proposalIndex + 1}` : "Suggested box";
  } else {
    elements.boxSource.textContent = "Manual box";
  }
}

function renderSaveState() {
  const ready = Boolean(state.image) && !state.saving;
  elements.markSpareButton.disabled = !ready || !validBoxArray(state.draft.bbox);
  elements.undoSpareButton.disabled = !ready || !state.draft.spare_balls.length;
  elements.playState.disabled = !ready;
  elements.playState.value = state.draft.play_state;
  elements.ballContext.disabled = !ready;
  elements.ballContext.value = state.draft.ball_context;
  elements.spareSummary.textContent = `${state.draft.spare_balls.length} spare ball(s) marked — ignored by active-ball tracking`;
  elements.saveButton.disabled = !ready;
  elements.saveNextButton.disabled = !ready;
  elements.excludeNextButton.disabled = !ready;
  elements.drawButton.disabled = !ready;
  elements.drawButton.setAttribute("aria-pressed", String(state.drawMode));
  elements.drawHint.classList.toggle("is-visible", state.drawMode);

  elements.savedIndicator.classList.toggle("is-dirty", state.dirty && !state.saving);
  elements.savedIndicator.classList.toggle("is-saving", state.saving);
  if (state.saving) {
    elements.savedIndicator.innerHTML = "<i></i> Saving";
  } else if (state.dirty) {
    elements.savedIndicator.innerHTML = "<i></i> Unsaved";
  } else if (currentItem()?.excluded) {
    elements.savedIndicator.innerHTML = "<i></i> Excluded";
  } else if (currentItem()?.review) {
    elements.savedIndicator.innerHTML = "<i></i> Saved";
  } else if (currentItem()?.machineDraft) {
    elements.savedIndicator.innerHTML = "<i></i> AI draft · verify";
    elements.savedIndicator.classList.add("is-dirty");
  } else {
    elements.savedIndicator.innerHTML = "<i></i> Not reviewed";
    elements.savedIndicator.classList.add("is-dirty");
  }
}

function renderFrame() {
  const context = elements.canvasContext;
  const canvas = elements.reviewCanvas;
  if (!context || !state.image) {
    return;
  }

  context.clearRect(0, 0, canvas.width, canvas.height);
  context.drawImage(state.image, 0, 0, canvas.width, canvas.height);

  const displayScale = canvas.width / Math.max(canvas.getBoundingClientRect().width, 1);
  if (state.showSuggestions) {
    const rejected = rejectedForCurrentImage();
    currentItem().proposals.forEach((proposal, index) => {
      if (rejected.has(String(proposal.id))) {
        return;
      }
      const selected = String(proposal.id) === String(state.draft.source_annotation_id);
      if (!selected) {
        drawBox(context, proposal.bbox, {
          color: COLORS.proposal,
          fill: COLORS.proposalFill,
          label: `S${index + 1}`,
          lineWidth: 2 * displayScale,
          displayScale,
        });
      }
    });
  }

  state.draft.spare_balls.forEach((box, index) => drawBox(context, box, {
    color: "#a6b2bd", fill: "rgba(166,178,189,0.15)", label: `SPARE ${index + 1}`,
    lineWidth: 2 * displayScale, displayScale,
  }));
  if (state.draft.bbox) {
    drawBox(context, state.draft.bbox, {
      color: COLORS.selected,
      fill: COLORS.selectedFill,
      label: "BALL",
      lineWidth: 2.5 * displayScale,
      displayScale,
      handles: true,
    });
  }
}

function drawBox(context, bbox, options) {
  if (!validBoxArray(bbox)) {
    return;
  }
  const [x, y, width, height] = bbox.map(Number);
  context.save();
  context.lineWidth = options.lineWidth;
  context.strokeStyle = options.color;
  context.fillStyle = options.fill;
  context.fillRect(x, y, width, height);
  context.strokeRect(x, y, width, height);

  if (options.label) {
    const fontSize = 11 * options.displayScale;
    const padding = 4 * options.displayScale;
    context.font = `650 ${fontSize}px "Cascadia Mono", Consolas, monospace`;
    const metrics = context.measureText(options.label);
    const labelHeight = fontSize + padding * 1.5;
    const labelWidth = metrics.width + padding * 2;
    const labelY = Math.max(0, y - labelHeight);
    context.fillStyle = options.color;
    context.fillRect(x, labelY, labelWidth, labelHeight);
    context.fillStyle = "#06131d";
    context.fillText(options.label, x + padding, labelY + fontSize + padding * 0.25);
  }

  if (options.handles) {
    const handleSize = 7 * options.displayScale;
    context.fillStyle = COLORS.handle;
    context.strokeStyle = options.color;
    context.lineWidth = 1.2 * options.displayScale;
    for (const [, point] of Object.entries(boxHandlePoints(bbox))) {
      context.fillRect(point.x - handleSize / 2, point.y - handleSize / 2, handleSize, handleSize);
      context.strokeRect(point.x - handleSize / 2, point.y - handleSize / 2, handleSize, handleSize);
    }
  }
  context.restore();
}

function chooseVisibility(visibility) {
  if (!(visibility in VISIBILITY_LABELS) || state.saving) {
    return;
  }

  state.draft.visibility = visibility;
  if (!VISIBLE_STATES.has(visibility)) {
    state.draft.bbox = null;
    state.draft.source_annotation_id = null;
    state.drawMode = false;
  }
  markDirty();
  elements.validationMessage.textContent = "";
  renderAllControls();
}

function selectProposal(proposal) {
  if (!state.image || !validBoxArray(proposal.bbox) || state.saving) {
    return;
  }
  rejectedForCurrentImage().delete(String(proposal.id));
  state.draft.bbox = proposal.bbox.map(Number);
  state.draft.source_annotation_id = proposal.id;
  state.drawMode = false;
  state.loupePoint = boxCenter(state.draft.bbox);
  markDirty();
  renderAllControls();
  updateLoupe(state.loupePoint);
  elements.reviewCanvas.focus({ preventScroll: true });
}

function toggleDrawMode() {
  if (!state.image || state.saving) {
    return;
  }
  state.drawMode = !state.drawMode;
  renderSaveState();
  if (state.drawMode) {
    elements.reviewCanvas.focus({ preventScroll: true });
  }
}

function rejectOrClearBox() {
  if (!state.draft.bbox || state.saving) {
    return;
  }
  if (state.draft.source_annotation_id != null) {
    rejectedForCurrentImage().add(String(state.draft.source_annotation_id));
  }
  state.draft.bbox = null;
  state.draft.source_annotation_id = null;
  markDirty();
  renderAllControls();
  updateLoupe(defaultLoupePoint());
}

function rejectedForCurrentImage() {
  const imageId = String(currentItem()?.image?.id ?? "");
  if (!state.rejectedByImage.has(imageId)) {
    state.rejectedByImage.set(imageId, new Set());
  }
  return state.rejectedByImage.get(imageId);
}

function onCanvasPointerDown(event) {
  if (!state.image || state.saving || event.button !== 0) {
    return;
  }
  const point = canvasPoint(event);
  elements.reviewCanvas.setPointerCapture(event.pointerId);
  state.loupePoint = point;

  if (state.draft.bbox) {
    const handle = hitBoxHandle(point, state.draft.bbox);
    if (handle) {
      state.pointerOperation = {
        type: "resize",
        handle,
        start: point,
        original: [...state.draft.bbox],
      };
      elements.reviewCanvas.classList.add("is-resizing");
      return;
    }
    if (pointInBox(point, state.draft.bbox) && !state.drawMode) {
      state.pointerOperation = {
        type: "move",
        start: point,
        original: [...state.draft.bbox],
      };
      elements.reviewCanvas.classList.add("is-moving");
      return;
    }
  }

  if (!state.drawMode) {
    const proposal = proposalAtPoint(point);
    if (proposal) {
      selectProposal(proposal);
      return;
    }
  }

  if (state.drawMode) {
    state.pointerOperation = { type: "draw", start: point };
    state.draft.bbox = [point.x, point.y, 0, 0];
    state.draft.source_annotation_id = null;
    markDirty();
    renderFrame();
  }
}

function onCanvasPointerMove(event) {
  if (!state.image) {
    return;
  }
  const point = canvasPoint(event);
  state.loupePoint = point;
  elements.cursorReadout.textContent = `x ${Math.round(point.x)} · y ${Math.round(point.y)}`;
  updateLoupe(point);

  const operation = state.pointerOperation;
  if (!operation) {
    return;
  }

  if (operation.type === "draw") {
    state.draft.bbox = normalizedBox(operation.start, point);
  } else if (operation.type === "move") {
    state.draft.bbox = moveBox(operation.original, operation.start, point);
  } else if (operation.type === "resize") {
    state.draft.bbox = resizeBox(operation.original, operation.handle, point);
  }

  markDirty();
  renderCoordinateInputs();
  renderFrame();
}

function onCanvasPointerUp(event) {
  if (!state.pointerOperation) {
    if (elements.reviewCanvas.hasPointerCapture(event.pointerId)) {
      elements.reviewCanvas.releasePointerCapture(event.pointerId);
    }
    return;
  }
  if (elements.reviewCanvas.hasPointerCapture(event.pointerId)) {
    elements.reviewCanvas.releasePointerCapture(event.pointerId);
  }
  const operation = state.pointerOperation;
  state.pointerOperation = null;
  elements.reviewCanvas.classList.remove("is-moving", "is-resizing");

  if (operation.type === "draw") {
    if (!state.draft.bbox || state.draft.bbox[2] < 2 || state.draft.bbox[3] < 2) {
      state.draft.bbox = null;
    } else {
      state.drawMode = false;
    }
  }

  state.draft.bbox = state.draft.bbox ? clampBox(state.draft.bbox) : null;
  markDirty();
  renderAllControls();
}

function onCanvasPointerLeave() {
  if (!state.pointerOperation) {
    elements.cursorReadout.textContent = "x — · y —";
  }
}

function canvasPoint(event) {
  const rect = elements.reviewCanvas.getBoundingClientRect();
  return {
    x: clamp((event.clientX - rect.left) * (elements.reviewCanvas.width / rect.width), 0, elements.reviewCanvas.width),
    y: clamp((event.clientY - rect.top) * (elements.reviewCanvas.height / rect.height), 0, elements.reviewCanvas.height),
  };
}

function proposalAtPoint(point) {
  if (!state.showSuggestions) {
    return null;
  }
  const rejected = rejectedForCurrentImage();
  return currentItem().proposals
    .filter((proposal) => !rejected.has(String(proposal.id)) && pointInBox(point, proposal.bbox))
    .sort((a, b) => boxArea(a.bbox) - boxArea(b.bbox))[0] ?? null;
}

function pointInBox(point, bbox) {
  if (!validBoxArray(bbox)) {
    return false;
  }
  const [x, y, width, height] = bbox.map(Number);
  return point.x >= x && point.x <= x + width && point.y >= y && point.y <= y + height;
}

function boxHandlePoints(bbox) {
  const [x, y, width, height] = bbox.map(Number);
  const centerX = x + width / 2;
  const centerY = y + height / 2;
  return {
    nw: { x, y },
    n: { x: centerX, y },
    ne: { x: x + width, y },
    e: { x: x + width, y: centerY },
    se: { x: x + width, y: y + height },
    s: { x: centerX, y: y + height },
    sw: { x, y: y + height },
    w: { x, y: centerY },
  };
}

function hitBoxHandle(point, bbox) {
  const rect = elements.reviewCanvas.getBoundingClientRect();
  const tolerance = 11 * (elements.reviewCanvas.width / Math.max(rect.width, 1));
  for (const [name, handle] of Object.entries(boxHandlePoints(bbox))) {
    if (Math.abs(point.x - handle.x) <= tolerance && Math.abs(point.y - handle.y) <= tolerance) {
      return name;
    }
  }
  return null;
}

function normalizedBox(start, end) {
  const x1 = Math.min(start.x, end.x);
  const y1 = Math.min(start.y, end.y);
  const x2 = Math.max(start.x, end.x);
  const y2 = Math.max(start.y, end.y);
  return [x1, y1, x2 - x1, y2 - y1];
}

function moveBox(original, start, point) {
  const [, , width, height] = original;
  const x = clamp(original[0] + point.x - start.x, 0, elements.reviewCanvas.width - width);
  const y = clamp(original[1] + point.y - start.y, 0, elements.reviewCanvas.height - height);
  return [x, y, width, height];
}

function resizeBox(original, handle, point) {
  let x1 = original[0];
  let y1 = original[1];
  let x2 = original[0] + original[2];
  let y2 = original[1] + original[3];

  if (handle.includes("w")) x1 = point.x;
  if (handle.includes("e")) x2 = point.x;
  if (handle.includes("n")) y1 = point.y;
  if (handle.includes("s")) y2 = point.y;

  if (x2 < x1) [x1, x2] = [x2, x1];
  if (y2 < y1) [y1, y2] = [y2, y1];
  return clampBox([x1, y1, Math.max(2, x2 - x1), Math.max(2, y2 - y1)]);
}

function clampBox(bbox) {
  const maxWidth = elements.reviewCanvas.width;
  const maxHeight = elements.reviewCanvas.height;
  let [x, y, width, height] = bbox.map(Number);
  x = clamp(x, 0, Math.max(0, maxWidth - 1));
  y = clamp(y, 0, Math.max(0, maxHeight - 1));
  width = clamp(width, 1, Math.max(1, maxWidth - x));
  height = clamp(height, 1, Math.max(1, maxHeight - y));
  return [x, y, width, height];
}

function updateBoxFromInputs() {
  if (!state.draft.bbox || !state.image) {
    return;
  }
  const values = elements.coordinateInputs.map((input) => Number(input.value));
  if (!values.every(Number.isFinite) || values[2] <= 0 || values[3] <= 0) {
    elements.validationMessage.textContent = "Box values must be positive numbers.";
    renderCoordinateInputs();
    return;
  }
  state.draft.bbox = clampBox(values);
  markDirty();
  renderAllControls();
  updateLoupe(boxCenter(state.draft.bbox));
}

function updateLoupe(point) {
  const context = elements.loupeContext;
  const canvas = elements.loupeCanvas;
  if (!context) {
    return;
  }
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = "#030b11";
  context.fillRect(0, 0, canvas.width, canvas.height);
  if (!state.image || !point) {
    elements.loupeStatus.textContent = "Move over the image";
    return;
  }

  const zoom = 6;
  const sourceWidth = canvas.width / zoom;
  const sourceHeight = canvas.height / zoom;
  const sourceX = clamp(point.x - sourceWidth / 2, 0, Math.max(0, elements.reviewCanvas.width - sourceWidth));
  const sourceY = clamp(point.y - sourceHeight / 2, 0, Math.max(0, elements.reviewCanvas.height - sourceHeight));
  context.imageSmoothingEnabled = false;
  context.drawImage(
    state.image,
    sourceX,
    sourceY,
    sourceWidth,
    sourceHeight,
    0,
    0,
    canvas.width,
    canvas.height,
  );

  if (state.draft.bbox) {
    const [x, y, width, height] = state.draft.bbox;
    context.strokeStyle = COLORS.selected;
    context.lineWidth = 2;
    context.strokeRect((x - sourceX) * zoom, (y - sourceY) * zoom, width * zoom, height * zoom);
  }
  elements.loupeStatus.textContent = `x ${Math.round(point.x)} · y ${Math.round(point.y)}`;
}

function defaultLoupePoint() {
  if (state.draft.bbox) {
    return boxCenter(state.draft.bbox);
  }
  if (state.image) {
    return { x: elements.reviewCanvas.width / 2, y: elements.reviewCanvas.height / 2 };
  }
  return null;
}

function boxCenter(bbox) {
  return { x: Number(bbox[0]) + Number(bbox[2]) / 2, y: Number(bbox[1]) + Number(bbox[3]) / 2 };
}

async function saveReview(moveNext) {
  if (state.saving || !currentItem()) {
    return;
  }
  const validationError = validateDraft();
  if (validationError) {
    elements.validationMessage.textContent = validationError;
    showToast(validationError, true);
    return;
  }

  state.saving = true;
  elements.validationMessage.textContent = "";
  renderAllControls();

  const item = currentItem();
  const payload = {
    visibility: state.draft.visibility,
    bbox: state.draft.bbox ? state.draft.bbox.map(roundCoordinate) : null,
    source_annotation_id: state.draft.source_annotation_id,
    reinclude_excluded: Boolean(item?.excluded),
    spare_balls: state.draft.spare_balls.map((box) => box.map(roundCoordinate)),
    play_state: state.draft.play_state,
    ball_context: state.draft.ball_context,
  };
  try {
    const response = await fetchJson(API.review(item.image.id), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    item.review = response.review ?? response.item?.review ?? payload;
    item.excluded = null;
    state.draft = draftFromReview(item.review);
    state.dirty = false;
    showToast(`Frame ${state.index + 1} saved.`);
    updateProgress();

    if (moveNext && state.index < state.items.length - 1) {
      state.saving = false;
      await navigateTo(state.index + 1, true);
      return;
    }
    if (moveNext && state.index === state.items.length - 1) {
      state.saving = false;
      renderAllControls();
      openFinishDialog();
      return;
    }
  } catch (error) {
    elements.validationMessage.textContent = readableError(error, "The frame was not saved.");
    showToast(readableError(error, "The frame was not saved. Check the local server."), true);
  } finally {
    state.saving = false;
    renderAllControls();
    updateFrameChrome();
  }
}

async function excludeAndNext() {
  if (state.saving || !currentItem()) return;
  const confirmed = window.confirm(
    "Exclude this frame because there is no active match ball (for example, before kickoff)? " +
    "It will not become a positive or negative training example. You can return and save a ball decision later."
  );
  if (!confirmed) return;

  const item = currentItem();
  state.saving = true;
  elements.validationMessage.textContent = "";
  renderAllControls();
  try {
    const response = await fetchJson(API.exclusion(item.image.id), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason: "no_active_match_ball" }),
    });
    item.excluded = response.excluded;
    item.review = null;
    state.dirty = false;
    state.draft = emptyDraft();
    showToast(`Frame ${state.index + 1} excluded from training.`);
    if (state.index < state.items.length - 1) {
      state.saving = false;
      await navigateTo(state.index + 1, true);
    } else {
      state.saving = false;
      renderAllControls();
      openFinishDialog();
    }
  } catch (error) {
    const message = readableError(error, "The frame could not be excluded.");
    elements.validationMessage.textContent = message;
    showToast(message, true);
  } finally {
    state.saving = false;
    renderAllControls();
    updateFrameChrome();
  }
}

function validateDraft() {
  if (!state.draft.visibility) {
    return "Choose what happened to the ball before saving.";
  }
  if (VISIBLE_STATES.has(state.draft.visibility) && !validBoxArray(state.draft.bbox)) {
    return "This decision needs a tight box around the visible ball.";
  }
  if (!VISIBLE_STATES.has(state.draft.visibility) && state.draft.bbox) {
    return "Hidden and outside-picture frames cannot contain a ball box.";
  }
  if (state.draft.bbox) {
    const [x, y, width, height] = state.draft.bbox.map(Number);
    if (width <= 0 || height <= 0) {
      return "The ball box must have a positive width and height.";
    }
    if (
      x < 0 ||
      y < 0 ||
      x + width > elements.reviewCanvas.width ||
      y + height > elements.reviewCanvas.height
    ) {
      return "The ball box must stay inside the image.";
    }
  }
  return null;
}

async function navigateTo(nextIndex, force = false) {
  if (nextIndex < 0 || nextIndex >= state.items.length || nextIndex === state.index) {
    return;
  }
  if (state.saving) {
    return;
  }
  if (state.dirty && !force) {
    elements.validationMessage.textContent = "Save this frame before moving to another one.";
    showToast("Save this frame before moving on.", true);
    return;
  }

  state.index = nextIndex;
  await loadCurrentFrame();
}

function jumpFromInput() {
  const requested = Number(elements.jumpInput.value);
  if (!Number.isInteger(requested) || requested < 1 || requested > state.items.length) {
    elements.jumpInput.value = String(state.index + 1);
    showToast(`Choose a frame between 1 and ${state.items.length}.`, true);
    return;
  }
  navigateTo(requested - 1);
}

function findNextDraftIndex() {
  for (let index = state.index + 1; index < state.items.length; index += 1) {
    const item = state.items[index];
    if (item.machineDraft && !item.review && !item.excluded) {
      return index;
    }
  }
  return -1;
}

function goToNextDraft() {
  const index = findNextDraftIndex();
  if (index >= 0) {
    navigateTo(index);
  }
}

async function saveOutOfFrameRange() {
  const start = state.index;
  const endNumber = Number(elements.rangeEndInput.value);
  const end = endNumber - 1;
  if (state.dirty || state.saving || currentItem()?.review) {
    showToast("Save or clear the current decision before marking a range.", true);
    return;
  }
  if (!Number.isInteger(endNumber) || end < start || end - start + 1 > 300 || end >= state.items.length) {
    showToast("Choose an end frame within 300 frames of this one.", true);
    return;
  }
  const count = end - start + 1;
  if (!window.confirm(`Mark frames ${start + 1}–${end + 1} as OUTSIDE PICTURE?\n\nUse this only if you checked the entire interval: the active ball must be outside the camera view, not merely outside the pitch. ${count} frames will be saved.`)) {
    return;
  }
  state.saving = true;
  renderAllControls();
  try {
    const response = await fetchJson(API.outOfFrameRange, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        start_id: state.items[start].image.id,
        end_id: state.items[end].image.id,
        confirmation: "ACTIVE_BALL_OUTSIDE_PICTURE_ENTIRE_RANGE",
      }),
    });
    for (let index = start; index <= end; index += 1) {
      state.items[index].review = {
        visibility: "out_of_frame", bbox: null, source_annotation_id: null,
        review_source: "user_confirmed_temporal_range",
      };
    }
    elements.rangeEndInput.value = "";
    showToast(`${response.range.saved} outside-picture frames saved.`);
    updateProgress();
    state.index = Math.min(end + 1, state.items.length - 1);
    await loadCurrentFrame();
  } catch (error) {
    showToast(readableError(error, "Could not save the range."), true);
  } finally {
    state.saving = false;
    renderAllControls();
  }
}

function openFinishDialog() {
  if (!state.items.length) {
    return;
  }
  const counts = countReviewStates();
  const unfinished = findUnfinishedIndices();
  const hasDirtyFrame = state.dirty;

  elements.finishTitle.textContent = unfinished.length || hasDirtyFrame ? "This batch is not finished yet" : "Finish this batch?";
  elements.finishCopy.textContent = hasDirtyFrame
    ? "Save the current frame before running the final quality check."
    : unfinished.length
      ? `${unfinished.length} frame${unfinished.length === 1 ? " still needs" : "s still need"} a saved decision.`
      : "The local server will run the final annotation checks and lock in this reviewed copy.";

  elements.finishStats.innerHTML = [
    finishStat(counts.visible, "Ball visible"),
    finishStat(counts.occluded, "Fully hidden"),
    finishStat(counts.outOfFrame, "Outside picture"),
    finishStat(counts.excluded, "Excluded"),
  ].join("");

  elements.finishErrors.hidden = true;
  elements.finishErrors.textContent = "";
  elements.goToUnfinishedButton.hidden = unfinished.length === 0 && !hasDirtyFrame;
  elements.confirmFinishButton.disabled = unfinished.length > 0 || hasDirtyFrame;
  elements.finishDialog.showModal();
}

function countReviewStates() {
  const counts = { visible: 0, occluded: 0, outOfFrame: 0, excluded: 0 };
  for (const item of state.items) {
    if (item.excluded) {
      counts.excluded += 1;
      continue;
    }
    const visibility = item.review?.visibility;
    if (VISIBLE_STATES.has(visibility)) counts.visible += 1;
    if (visibility === "occluded") counts.occluded += 1;
    if (visibility === "out_of_frame") counts.outOfFrame += 1;
  }
  return counts;
}

function findUnfinishedIndices() {
  const indices = [];
  state.items.forEach((item, index) => {
    if (!item.review?.visibility && !item.excluded) {
      indices.push(index);
    }
  });
  return indices;
}

function goToFirstUnfinished() {
  elements.finishDialog.close();
  if (state.dirty) {
    elements.validationMessage.textContent = "Save this frame before moving to an unfinished frame.";
    return;
  }
  const first = findUnfinishedIndices()[0];
  if (first != null) {
    navigateTo(first);
  }
}

async function finalizeBatch() {
  if (state.saving || findUnfinishedIndices().length || state.dirty) {
    return;
  }
  elements.confirmFinishButton.disabled = true;
  elements.confirmFinishButton.textContent = "Validating…";
  elements.finishErrors.hidden = true;

  try {
    await fetchJson(API.finalize, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    elements.finishDialog.close();
    elements.completionScreen.hidden = false;
    showToast("Batch finalized successfully.");
  } catch (error) {
    const messages = extractErrorMessages(error);
    elements.finishErrors.hidden = false;
    elements.finishErrors.innerHTML = messages.map((message) => `<div>${escapeHtml(message)}</div>`).join("");
    elements.finishCopy.textContent = "The final check found issues that must be corrected.";
  } finally {
    elements.confirmFinishButton.disabled = false;
    elements.confirmFinishButton.textContent = "Validate & finish";
  }
}

function handleKeyboardShortcut(event) {
  const target = event.target;
  const typing = target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement;

  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s") {
    event.preventDefault();
    saveReview(false);
    return;
  }
  if (typing || state.saving || elements.finishDialog.open) {
    return;
  }

  if (/^[1-7]$/.test(event.key)) {
    event.preventDefault();
    chooseVisibility(elements.decisionButtons[Number(event.key) - 1]?.dataset.visibility);
  } else if (event.key.toLowerCase() === "d") {
    event.preventDefault();
    toggleDrawMode();
  } else if (event.key === "Delete" || event.key === "Backspace") {
    event.preventDefault();
    rejectOrClearBox();
  } else if (event.key === "Enter") {
    event.preventDefault();
    saveReview(true);
  } else if (event.key === "ArrowLeft") {
    event.preventDefault();
    navigateTo(state.index - 1);
  } else if (event.key === "ArrowRight") {
    event.preventDefault();
    navigateTo(state.index + 1);
  }
}

function setControlsEnabled(enabled) {
  const disabled = !enabled;
  elements.saveButton.disabled = disabled;
  elements.saveNextButton.disabled = disabled;
  elements.excludeNextButton.disabled = disabled;
  elements.drawButton.disabled = disabled;
  elements.previousButton.disabled = disabled || state.index === 0;
  elements.nextDraftButton.disabled = disabled || findNextDraftIndex() < 0;
  elements.saveRangeButton.disabled = disabled || Boolean(currentItem()?.review || currentItem()?.excluded);
  for (const button of elements.decisionButtons) {
    button.disabled = disabled;
  }
}

function setStageMessage(title, body, isError = false) {
  elements.stageMessage.hidden = false;
  elements.stageMessage.classList.toggle("is-error", isError);
  elements.stageMessageTitle.textContent = title;
  elements.stageMessageBody.textContent = body;
}

function hideStageMessage() {
  elements.stageMessage.hidden = true;
  elements.stageMessage.classList.remove("is-error");
}

function markDirty() {
  state.dirty = true;
  renderSaveState();
}

function showToast(message, isError = false) {
  window.clearTimeout(state.toastTimer);
  elements.toast.textContent = message;
  elements.toast.classList.toggle("is-error", isError);
  elements.toast.classList.add("is-visible");
  state.toastTimer = window.setTimeout(() => {
    elements.toast.classList.remove("is-visible");
  }, 3200);
}

async function fetchJson(url, options = {}) {
  const method = String(options.method ?? "GET").toUpperCase();
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const writeHeaders =
      method === "GET" || !state.session?.review_token
        ? {}
        : { "X-Review-Token": state.session.review_token };
    const response = await fetch(url, {
      cache: "no-store",
      ...options,
      headers: {
        Accept: "application/json",
        ...writeHeaders,
        ...(options.headers ?? {}),
      },
    });
    const contentType = response.headers.get("content-type") ?? "";
    const payload = contentType.includes("application/json")
      ? await response.json()
      : await response.text();

    if (response.ok) {
      return payload;
    }
    if (method !== "GET" && attempt === 0 && response.status === 403 &&
        payload?.error === "Invalid review token") {
      const sessionResponse = await fetch(API.session, { cache: "no-store" });
      if (!sessionResponse.ok) {
        throw new Error("The local review server is unavailable. Restart it, then refresh this page.");
      }
      const freshSession = await sessionResponse.json();
      if (freshSession.batch !== state.session?.batch ||
          freshSession.source_annotations_sha256 !== state.session?.source_annotations_sha256 ||
          freshSession.machine_drafts_sha256 !== state.session?.machine_drafts_sha256) {
        throw new Error("The review batch changed. Refresh this page before saving; your unsaved selection was not submitted.");
      }
      state.session.review_token = freshSession.review_token;
      continue;
    }
    const error = new Error(
      typeof payload === "string"
        ? payload || `Request failed with status ${response.status}`
        : payload.error ?? payload.detail ?? payload.message ??
          `Request failed with status ${response.status}`,
    );
    error.payload = payload;
    error.status = response.status;
    throw error;
  }
  throw new Error("The local review server rejected the save after reconnecting.");
}

function extractErrorMessages(error) {
  const payload = error?.payload;
  if (Array.isArray(payload?.errors)) {
    return payload.errors.map((item) => (typeof item === "string" ? item : item.message ?? JSON.stringify(item)));
  }
  if (Array.isArray(payload?.detail)) {
    return payload.detail.map((item) => item.msg ?? JSON.stringify(item));
  }
  return [readableError(error, "The batch could not be finalized.")];
}

function readableError(error, fallback) {
  if (typeof error?.message === "string" && error.message.trim()) {
    return error.message;
  }
  return fallback;
}

function preloadNeighborImages() {
  for (const offset of [-1, 1]) {
    const neighbor = state.items[state.index + offset];
    if (neighbor) {
      const image = new Image();
      image.src = reviewImageUrl(neighbor);
    }
  }
}

function reviewImageUrl(item) {
  const batchVersion = state.session?.source_annotations_sha256 ?? "review-batch";
  const fileVersion = item?.image?.file_name ?? "frame";
  const contrast = state.contrastView ? "&enhanced=1" : "";
  return `${API.image(item.image.id)}?v=${encodeURIComponent(`${batchVersion}-${fileVersion}`)}${contrast}`;
}

function validBoxArray(bbox) {
  return (
    Array.isArray(bbox) &&
    bbox.length === 4 &&
    bbox.every((value) => Number.isFinite(Number(value))) &&
    Number(bbox[2]) > 0 &&
    Number(bbox[3]) > 0
  );
}

function boxArea(bbox) {
  return validBoxArray(bbox) ? Number(bbox[2]) * Number(bbox[3]) : Number.POSITIVE_INFINITY;
}

function roundCoordinate(value) {
  return Math.round(Number(value) * 10) / 10;
}

function formatCoordinate(value) {
  return String(roundCoordinate(value));
}

function formatConfidence(score) {
  const value = Number(score);
  return Number.isFinite(value) ? `${Math.round(value * 100)}% confidence` : "model suggestion";
}

function formatTimecode(seconds) {
  const safe = Number.isFinite(seconds) && seconds >= 0 ? seconds : 0;
  const minutes = Math.floor(safe / 60);
  const remainder = safe - minutes * 60;
  return `${String(minutes).padStart(2, "0")}:${remainder.toFixed(3).padStart(6, "0")}`;
}

function finishStat(value, label) {
  return `<div class="finish-stat"><strong>${value}</strong><span>${escapeHtml(label)}</span></div>`;
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function clamp(value, minimum, maximum) {
  return Math.min(Math.max(value, minimum), maximum);
}

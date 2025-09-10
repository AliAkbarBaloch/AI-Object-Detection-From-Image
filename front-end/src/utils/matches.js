// Shared utilities for normalizing match segment objects and generating captions

const API_BASE = process.env.REACT_APP_API_BASE || "http://127.0.0.1:5000";

// Normalize various backend-provided match structures into a consistent array
export function normalizeMatchesGeneric(res) {
  const items = [];
  if (Array.isArray(res?.matched_segments) && res.matched_segments.length) {
    for (const m of res.matched_segments) {
      const url =
        m.url ||
        (m.path ? `${API_BASE}/${m.path}` : m.filename ? `${API_BASE}/uploads/${m.filename}` : null);
      if (!url) continue;
      items.push({
        url,
        label: m.label?.trim() || undefined,
        predicted_class: m.predicted_class?.trim() || undefined,
        label_conf: m.label_conf,
        class_conf: m.class_conf,
        source: m.source,
      });
    }
  }
  if (!items.length && Array.isArray(res?.matched_segment_urls)) {
    for (const u of res.matched_segment_urls) items.push({ url: u });
  }
  if (!items.length && Array.isArray(res?.matched_segment_image_paths)) {
    for (const p of res.matched_segment_image_paths) items.push({ url: `${API_BASE}/${p}` });
  }
  return items;
}

// Caption logic used across pages
export function buildMatchCaption(m) {
  const rawLabel = (m.label || "").trim();
  const rawPredFull = (m.predicted_class || "").trim();
  const predTokens = rawPredFull.split(/\s*,\s*/).filter(Boolean);
  const labelLower = rawLabel.toLowerCase();
  // pick a primary predicted token not identical to label
  const primaryPred = predTokens.find(t => t.toLowerCase() !== labelLower) || predTokens[0] || "";
  let caption;
  if (rawLabel && primaryPred) {
    const primaryLower = primaryPred.toLowerCase();
    const same = primaryLower === labelLower;
    // If predicted list includes the label (generic) plus a more specific term, show label -> specific
    if (!same && predTokens.some(t => t.toLowerCase() === labelLower)) {
      caption = `${rawLabel} → ${primaryPred}`;
    } else if (!same && rawLabel && primaryPred && primaryLower.indexOf(labelLower) === -1) {
      // Different unrelated terms: predicted (primary) -> label (original inference -> final label)
      caption = `${primaryPred} → ${rawLabel}`;
    } else {
      caption = rawLabel || primaryPred;
    }
  } else if (rawLabel || primaryPred) {
    caption = rawLabel || primaryPred;
  } else {
    caption = "N/A";
  }
  const confParts = [];
  if (typeof m.class_conf === "number") confParts.push(`P ${(m.class_conf * 100).toFixed(0)}%`);
  if (typeof m.label_conf === "number") confParts.push(`L ${(m.label_conf * 100).toFixed(0)}%`);
  return confParts.length ? `${caption} (${confParts.join(" · ")})` : caption;
}

// Build collage caption (short form without confidences for canvas space constraints)
export function buildShortCaption(m) {
  const rawLabel = (m.label || "").trim();
  const rawPredFull = (m.predicted_class || "").trim();
  const predTokens = rawPredFull.split(/\s*,\s*/).filter(Boolean);
  const primaryPred = predTokens[0] || "";
  if (rawLabel && primaryPred && primaryPred.toLowerCase() !== rawLabel.toLowerCase()) return `${rawLabel}→${primaryPred}`;
  return rawLabel || primaryPred || "N/A";
}

export function enrichResultForNavigation(result) {
  // Provide fields DetectionResult expects while preserving originals
  return {
    ...result,
    // Keep matched_segments as-is if already normalized; fallback to normalization
    matched_segments: Array.isArray(result.matched_segments)
      ? result.matched_segments
      : normalizeMatchesGeneric(result),
  };
}

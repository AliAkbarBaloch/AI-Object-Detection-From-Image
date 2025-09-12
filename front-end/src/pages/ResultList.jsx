// src/pages/ResultList.jsx
import React, { useEffect, useMemo, useRef, useState } from "react";
import { getPreviousResults } from "../api/imageApi";
import { normalizeMatchesGeneric, buildMatchCaption, buildShortCaption, enrichResultForNavigation } from "../utils/matches";
import { useNavigate } from "react-router-dom";
import {
  Card,
  CardContent,
  Typography,
  Box,
  Button,
  Chip,
} from "@mui/material";

/* ---------------------------------
   CONFIG: where images live
---------------------------------- */
const API_HOST = process.env.REACT_APP_API_BASE || "http://127.0.0.1:5000";

/* ---------------------------------
   URL / path helpers
---------------------------------- */
const isAbsUrl = (s) => /^https?:\/\//i.test(String(s || ""));
const norm = (p) => String(p || "").replace(/\\/g, "/").replace(/^\/+/, "");
const asAbsUrl = ({ url, path, filename, fallbackPrefix = "uploads" }) => {
  if (url) return isAbsUrl(url) ? url : `${API_HOST}/${norm(url)}`;
  if (path) return isAbsUrl(path) ? path : `${API_HOST}/${norm(path)}`;
  if (filename) return `${API_HOST}/${norm(`${fallbackPrefix}/${filename}`)}`;
  return "";
};

function getPrimaryDisplayUrl(result) {
  if (result.segmentation_url) return asAbsUrl({ url: result.segmentation_url });
  if (result.image_url) return asAbsUrl({ url: result.image_url });
  if (result.segmentation_image_path) return asAbsUrl({ path: result.segmentation_image_path });
  if (result.image_path) return asAbsUrl({ path: result.image_path });
  if (result.segmentation_filename) return asAbsUrl({ filename: result.segmentation_filename });
  if (result.image_filename) return asAbsUrl({ filename: result.image_filename });
  return "";
}

function getMergedDisplayUrl(result) {
  if (result.matched_segments_merged_url) return asAbsUrl({ url: result.matched_segments_merged_url });
  if (result.matched_segments_merged_path) return asAbsUrl({ path: result.matched_segments_merged_path });
  if (result.matched_segments_merged_filename) return asAbsUrl({ filename: result.matched_segments_merged_filename });
  return "";
}

function normalizeMatches(result) {
  // Use generic normalization then adapt URL forms if needed
  const raw = normalizeMatchesGeneric(result);
  return raw.map((m) => ({ ...m, url: m.url }));
}

/* ---------------------------------
   Stable sampler & grid fallback
---------------------------------- */
function stableHash(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h += (h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24);
  }
  return Math.abs(h | 0);
}
function useStableSample(items, count, seedStr) {
  return useMemo(() => {
    if (!Array.isArray(items) || items.length === 0) return [];
    const seed = stableHash(seedStr || "") % 2147483647;
    const arr = [...items];
    let rngState = seed || 1;
    const rand = () => (rngState = (rngState * 48271) % 2147483647) / 2147483647;
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr.slice(0, Math.min(count, arr.length));
  }, [items, count, seedStr]);
}

function ThumbnailsWithCaptions({ items, cardKey }) {
  const maxThumbs = 6;
  const minThumbs = 3;
  const selected = useStableSample(items, Math.max(minThumbs, Math.min(maxThumbs, items.length)), cardKey);
  return (
    <Box
      sx={{
        display: "grid",
        gridTemplateColumns: { xs: "repeat(2, 1fr)", sm: "repeat(2, 1fr)", md: "repeat(3, 1fr)" },
        gap: 1,
        width: { xs: 220, sm: 260, md: 320 },
        alignContent: "start",
        overflowY: "auto",
        pr: 0.5,
      }}
    >
      {selected.map((m, i) => (
        <Box key={`${cardKey}-${i}`} sx={{ display: "flex", flexDirection: "column", gap: 0.5 }}>
          <Typography variant="caption" sx={{ color: "#000", fontWeight: 700, lineHeight: 1.2, maxWidth: '100%', overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical' }}>
            {buildMatchCaption(m)}{m.source ? ` • ${m.source}` : ""}
          </Typography>
          <Box
            sx={{
              width: "100%",
              aspectRatio: "1 / 1",
              borderRadius: 2,
              overflow: "hidden",
              background: "#f5f5f7",
              boxShadow: "0 2px 6px rgba(0,0,0,0.08)",
            }}
          >
            <img src={m.url} alt={`Match ${i + 1}`} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
          </Box>
        </Box>
      ))}
    </Box>
  );
}

/* ---------------------------------
   Client-side collage
---------------------------------- */
async function buildClientCollage(items, options = {}) {
  const {
    maxTiles = 9,
    tileSize = 140,
    captionH = 22,
    cols = 3,
    font = "12px sans-serif",
    bg = "#f5f5f7",
    textColor = "#000",
  } = options;

  const chosen = items.slice(0, Math.min(maxTiles, items.length));
  if (chosen.length === 0) return null;
  const rows = Math.ceil(chosen.length / cols);
  const cellW = tileSize;
  const cellH = captionH + tileSize;
  const W = cols * cellW;
  const H = rows * cellH;

  const imgs = await Promise.all(
    chosen.map(
      (m) =>
        new Promise((resolve) => {
          const im = new Image();
          im.crossOrigin = "anonymous";
          im.onload = () => resolve({ ok: true, img: im, meta: m });
          im.onerror = () => resolve({ ok: false, img: null, meta: m });
          im.src = m.url;
        })
    )
  );

  const canvas = document.createElement("canvas");
  canvas.width = W;
  canvas.height = H;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  ctx.font = font;
  ctx.textBaseline = "middle";
  ctx.textAlign = "center";

  try {
    imgs.forEach((entry, idx) => {
      const c = idx % cols;
      const r = Math.floor(idx / cols);
      const x0 = c * cellW;
      const y0 = r * cellH;

  const caption = buildShortCaption(entry.meta);
      ctx.fillStyle = bg;
      ctx.fillRect(x0, y0, cellW, captionH);
      ctx.fillStyle = textColor;
      ctx.fillText(caption, x0 + cellW / 2, y0 + captionH / 2);

      ctx.fillStyle = bg;
      ctx.fillRect(x0, y0 + captionH, cellW, tileSize);

      if (entry.ok && entry.img) {
        const im = entry.img;
        const scale = Math.min(tileSize / im.width, tileSize / im.height);
        const w = Math.floor(im.width * scale);
        const h = Math.floor(im.height * scale);
        const ix = x0 + Math.floor((cellW - w) / 2);
        const iy = y0 + captionH + Math.floor((tileSize - h) / 2);
        ctx.drawImage(im, ix, iy, w, h);
      }
    });

    return canvas.toDataURL("image/png");
  } catch {
    return null;
  }
}

/* ---------------------------------
   Main page
---------------------------------- */
const ResultsPage = () => {
  const [results, setResults] = useState([]);
  const [page, setPage] = useState(1);
  const perPage = 1;
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [collageCache, setCollageCache] = useState({});
  const buildingRef = useRef({});
  const navigate = useNavigate();

  useEffect(() => {
    const fetchResults = async () => {
      setLoading(true);
      setError(null);
      try {
        const data = await getPreviousResults();
        const arr = Array.isArray(data) ? data : (data && Array.isArray(data.results) ? data.results : []);
        setResults(arr);
      } catch {
        setError("Failed to fetch results");
        setResults([]);
      } finally {
        setLoading(false);
      }
    };
    fetchResults();
  }, []);

  useEffect(() => {
    (async () => {
      for (const r of results) {
        const id = r._id || r.result_id || String(Math.random());
        const mergedUrl = getMergedDisplayUrl(r);
        if (mergedUrl) {
          if (!collageCache[id]) setCollageCache((prev) => ({ ...prev, [id]: mergedUrl }));
          continue;
        }
        if (collageCache[id] !== undefined || buildingRef.current[id]) continue;

        const items = normalizeMatches(r);
        if (items.length === 0) {
          setCollageCache((prev) => ({ ...prev, [id]: null }));
          continue;
        }
        buildingRef.current[id] = true;
        const dataUrl = await buildClientCollage(items, {
          maxTiles: 9,
          tileSize: 140,
          captionH: 22,
          cols: 3,
        });
        setCollageCache((prev) => ({ ...prev, [id]: dataUrl }));
        buildingRef.current[id] = false;
      }
    })();
  }, [results, collageCache]);

  const pageCount = Math.ceil(results.length / perPage);
  const paginatedResults = results.slice((page - 1) * perPage, page * perPage);

  return (
    <Box
      sx={{
        position: "fixed",
        inset: 0,
        display: "flex",
        flexDirection: "column",
        bgcolor: "#fafafa",
      }}
    >
      {/* Sticky Header */}
      <Box
        sx={{
          position: "sticky",
          top: 0,
          zIndex: 2,
          width: "100%",
          borderBottom: "1px solid rgba(0,0,0,0.06)",
          bgcolor: "#fafafa",
        }}
      >
        <Box
          sx={{
            width: "100%",
            maxWidth: { xs: 360, sm: 720, md: 1000 },
            mx: "auto",
            py: 1.25,
            px: 2,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
          }}
        >
          <Typography
            variant="h5"
            sx={{ fontWeight: 800, color: "#1976d2", letterSpacing: 0.5 }}
          >
            Previous Results
          </Typography>
          <Button
            variant="contained"
            onClick={() => navigate("/home")}
            sx={{
              ml: 2,
              background: "linear-gradient(135deg,#1976d2,#0d47a1)",
              fontWeight: 700,
              px: 2.5,
              py: 1,
              borderRadius: 2,
            }}
          >
            Home
          </Button>
        </Box>
      </Box>

      {/* Scrollable content area */}
      <Box
        sx={{
          flex: 1,
          overflowY: "auto",
        }}
      >
        <Box
          sx={{
            width: "100%",
            maxWidth: { xs: 360, sm: 720, md: 1000 },
            mx: "auto",
            px: 2,
            py: 2,
          }}
        >
          {loading ? (
            <Typography align="center" sx={{ mt: 8, color: "#888" }}>
              Loading...
            </Typography>
          ) : error ? (
            <Typography align="center" sx={{ mt: 8, color: "red" }}>
              {error}
            </Typography>
          ) : (
            <>
              <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
                {paginatedResults.map((result) => {
                  const id = result._id || result.result_id || "row";
                  const segDisplayUrl = getPrimaryDisplayUrl(result);
                  const serverMergedUrl = getMergedDisplayUrl(result);
                  const normalized = normalizeMatches(result);
                  const collageUrl =
                    collageCache[id] !== undefined ? collageCache[id] : serverMergedUrl || null;

                  return (
                    <Card
                      key={id}
                      sx={{
                        width: "100%",
                        background: "#fff",
                        color: "#111",
                        borderRadius: 3,
                        p: { xs: 1.25, sm: 1.75 },
                        boxShadow: "0 8px 30px rgba(0,0,0,0.08)",
                      }}
                    >
                      <CardContent sx={{ p: 0, display: "flex", flexDirection: "column", alignItems: "center" }}>
                        {(segDisplayUrl || collageUrl || normalized.length > 0) && (
                          <Box
                            sx={{
                              display: "flex",
                              gap: 1.25,
                              alignItems: "stretch",
                              width: "100%",
                              justifyContent: "center",
                              mb: { xs: 1.5, sm: 2 },
                            }}
                          >
                            {/* Left: segmentation/original */}
                            {segDisplayUrl && (
                              <Box
                                sx={{
                                  flex: 1,
                                  maxWidth: { xs: 260, sm: 360, md: 420 },
                                  maxHeight: { xs: "36vh", sm: "40vh" }, // cap so footer stays visible
                                  borderRadius: 2,
                                  overflow: "hidden",
                                  boxShadow: "0 3px 8px rgba(0,0,0,0.08)",
                                  background: "#f5f5f7",
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "center",
                                }}
                              >
                                <img
                                  src={segDisplayUrl}
                                  alt="Segmentation / Original"
                                  style={{ width: "100%", height: "100%", objectFit: "contain" }}
                                />
                              </Box>
                            )}

                            {/* Right: collage or grid */}
                            {collageUrl ? (
                              <Box
                                sx={{
                                  flex: 1,
                                  maxWidth: { xs: 260, sm: 360, md: 420 },
                                  maxHeight: { xs: "36vh", sm: "40vh" },
                                  borderRadius: 2,
                                  overflow: "hidden",
                                  boxShadow: "0 3px 8px rgba(0,0,0,0.08)",
                                  background: "#f5f5f7",
                                  display: "flex",
                                  alignItems: "center",
                                  justifyContent: "center",
                                }}
                              >
                                <img
                                  src={collageUrl}
                                  alt="Matched Collage"
                                  style={{ width: "100%", height: "100%", objectFit: "contain" }}
                                />
                              </Box>
                            ) : normalized.length > 0 ? (
                              <Box sx={{ flex: 1, maxWidth: { xs: 260, sm: 360, md: 420 }, display: "flex" }}>
                                <ThumbnailsWithCaptions items={normalized} cardKey={id} />
                              </Box>
                            ) : (
                              <Box sx={{ flex: 1, maxWidth: { xs: 260, sm: 360, md: 420 }, display: "flex", alignItems: "center", justifyContent: "center", p: 1 }}>
                                {String(result.inference_mode || result.model_name).startsWith("zero-shot") && (result.count ?? result.model_count ?? 0) > 0 ? (
                                  <Typography variant="caption" sx={{ color: "#666", textAlign: "center" }}>
                                    Counted {result.count ?? result.model_count} item(s), but no segment tiles are available for this zero-shot run.
                                  </Typography>
                                ) : null}
                              </Box>
                            )}
                          </Box>
                        )}

                        {/* Meta */}
                        <Box sx={{ display: "flex", gap: 1, mb: 1, flexWrap: "wrap", justifyContent: "center" }}>
                          {result.model_name && <Chip size="small" label={result.model_name} />}
                          {result.few_shot_profile && <Chip size="small" label={`profile: ${result.few_shot_profile}`} />}
                        </Box>

                        <Box
                          sx={{
                            display: "flex",
                            flexWrap: "wrap",
                            gap: { xs: 1.25, sm: 2.25 },
                            alignItems: "center",
                            justifyContent: "center",
                            mb: 1.5,
                            fontSize: { xs: "0.95rem", sm: "1.05rem" },
                            textAlign: "center",
                          }}
                        >
                          <Typography sx={{ fontSize: "inherit" }}>
                            <strong>Item Type:</strong> {result.item_type}
                          </Typography>
                          <Typography sx={{ fontSize: "inherit" }}>
                            <strong>Model Count:</strong> {result.count ?? result.model_count ?? "—"}
                          </Typography>
                          <Typography sx={{ fontSize: "inherit" }}>
                            <strong>User Correction:</strong> {result.user_correction ?? "None"}
                          </Typography>
                        </Box>

                        {typeof result.count_confidence === "number" && (
                          <Typography sx={{ fontSize: { xs: "0.9rem", sm: "1rem" }, color: "#333", textAlign: "center", mb: 1 }}>
                            <strong>Count Confidence:</strong> {(result.count_confidence * 100).toFixed(1)}%
                          </Typography>
                        )}

                        <Button
                          variant="contained"
                          onClick={() => {
                            const segUrl = getPrimaryDisplayUrl(result);
                            const mergedUrl = getMergedDisplayUrl(result);
                            const normalized = normalizeMatches(result);

                            // IMPORTANT: pass only the server-provided merged image (if any).
                            // Do NOT fall back to the client collage here, so DetectionResult can show ALL tiles.
                            const enriched = {
                              ...result,
                              segmentation_url: segUrl,
                              matched_segments: normalized,
                              matched_segments_merged_url: mergedUrl || null,
                              count: result.count ?? result.model_count,
                            };

                            navigate("/detection-result", { state: { result: enriched } });

                          }}
                          sx={{
                            alignSelf: "stretch",
                            fontWeight: 700,
                            background: "linear-gradient(135deg,#2e7d32,#1b5e20)",
                            px: 2.5,
                            py: 1.1,
                            fontSize: "1rem",
                            borderRadius: 2,
                            boxShadow: "0 3px 10px rgba(46,125,50,0.2)",
                          }}
                        >
                          Submit Correction
                        </Button>
                      </CardContent>
                    </Card>
                  );
                })}
              </Box>

              {/* Sticky pagination (inside scroll area) */}
              {pageCount > 1 && (
                <Box
                  sx={{
                    position: "sticky",
                    bottom: 0,
                    zIndex: 1,
                    mt: 2,
                    pb: 1,
                    display: "flex",
                    justifyContent: "center",
                    alignItems: "center",
                    gap: 1,
                    background: "rgba(245,245,247,0.95)",
                    borderRadius: 3,
                    boxShadow: "0 4px 15px rgba(0,0,0,0.08)",
                    px: { xs: 0.75, sm: 1.25 },
                    py: 0.75,
                    backdropFilter: "blur(2px)",
                  }}
                >
                  <Button
                    variant="text"
                    onClick={() => setPage((p) => Math.max(1, p - 1))}
                    disabled={page === 1}
                    sx={{ fontWeight: 700, minWidth: { xs: 64, sm: 80 }, px: 1.5, py: 0.6 }}
                  >
                    Previous
                  </Button>
                  <Typography sx={{ fontWeight: 700, mx: 1, color: "#1976d2", fontSize: { xs: "0.95rem", sm: "1rem" } }}>
                    Page {page} of {pageCount}
                  </Typography>
                  <Button
                    variant="text"
                    onClick={() => setPage((p) => Math.min(pageCount, p + 1))}
                    disabled={page === pageCount}
                    sx={{ fontWeight: 700, minWidth: { xs: 64, sm: 80 }, px: 1.5, py: 0.6 }}
                  >
                    Next
                  </Button>
                </Box>
              )}
            </>
          )}
        </Box>
      </Box>
    </Box>
  );
};

export default ResultsPage;

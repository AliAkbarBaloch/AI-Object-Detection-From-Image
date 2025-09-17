// src/components/DetectionResult.jsx
import { useEffect, useState } from "react";
import { correctResult } from "../api/imageApi";
import { Card, Typography, TextField, Button, Box, Chip, IconButton } from "@mui/material";
import { ArrowBackIosNew, ArrowForwardIos } from "@mui/icons-material";
import { normalizeMatchesGeneric, buildMatchCaption } from "../utils/matches";
import { useSnackbar } from "notistack";
import { useLocation, useNavigate } from "react-router-dom";

/* ---------------------------------
   Config
---------------------------------- */
const API_BASE = process.env.REACT_APP_API_BASE || "http://127.0.0.1:5000";

/* ---------------------------------
   Helpers (no hooks)
---------------------------------- */
// Backward compatibility wrapper
function normalizeMatches(res) {
  return normalizeMatchesGeneric(res);
}

// compact thumbnail with overlay caption
function Thumb({ data }) {
  const caption = buildMatchCaption(data);
  return (
    <Box sx={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 0.5 }}>
      <Typography
        variant="caption"
  sx={{ fontWeight: 700, color: "#333", textAlign: "center", mb: 0.25, px: 0.5, maxWidth: '100%', overflow: 'hidden', display: '-webkit-box', WebkitLineClamp: 2, WebkitBoxOrient: 'vertical', lineHeight: 1.1 }}
      >
        {caption}
      </Typography>
      <Box
        sx={{
          width: "100%",
          aspectRatio: "1 / 1",
          borderRadius: 1.5,
          overflow: "hidden",
          background: "#f5f5f7",
          boxShadow: "0 2px 8px rgba(0,0,0,0.08)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          p: 0.5,
        }}
      >
        <img
          src={data.url}
          alt={data.label || "match"}
          style={{ maxWidth: "92%", maxHeight: "92%", objectFit: "contain", display: "block" }}
        />
      </Box>
    </Box>
  );
}
function BlockedBanner({ res }) {
  const reason = res.block_reason || "unknown";
  const msg = res.message || "Request blocked by safety policy.";
  const pipeline = res.pipeline_version || "safety-feature";
  const img = res.image_url; // batch returns this; single may not
  const details = res.details || {};

  const quickScore = typeof details.quick_score === "number" ? details.quick_score : null;
  const milProb = typeof details.military_prob === "number" ? details.military_prob : null;


  return (
    <Card
      sx={{
        width: "100%",
        height: "100%",
        display: "grid",
        gridTemplateRows: "auto 1fr auto",
        gap: 1,
        p: { xs: 1.25, sm: 2 },
        borderRadius: 2,
        background: "#fff",
        boxShadow: "0 8px 40px rgba(0,0,0,0.10)",
        border: "2px solid #ef9a9a",
      }}
    >
      <Box
        sx={{
          display: "flex",
          alignItems: "center",
          gap: 1,
          bgcolor: "#ffebee",
          color: "#b71c1c",
          borderRadius: 2,
          px: 1.25,
          py: 1,
          fontWeight: 800,
        }}
      >
        <Typography variant="h6" sx={{ fontWeight: 900 }}>
          Request Blocked
        </Typography>
      </Box>

      <Box sx={{ display: "flex", gap: 1.25, minHeight: 0 }}>
        <Box
          sx={{
            flex: 1.25,
            minWidth: 300,
            minHeight: 180,
            borderRadius: 2.5,
            background: "#fbe9e7",
            overflow: "hidden",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            p: 1,
          }}
        >
          {img ? (
            <img
              src={img}
              alt="Uploaded"
              style={{ width: "100%", height: "100%", objectFit: "contain", display: "block" }}
            />
          ) : (
            <Typography variant="body2" sx={{ color: "#b71c1c" }}>
              (No preview available)
            </Typography>
          )}
        </Box>

        <Box
          sx={{
            flex: 1,
            borderRadius: 2,
            background: "#fff",
            border: "1px dashed #ef9a9a",
            p: 1,
            display: "flex",
            flexDirection: "column",
            gap: 1,
          }}
        >
          <Typography variant="subtitle1" sx={{ fontWeight: 800, color: "#b71c1c" }}>
            {msg}
          </Typography>
          {/* <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
            <Chip size="small" color="error" label={`reason: ${reason}`} />
            <Chip size="small" variant="outlined" label={`pipeline: ${pipeline}`} />
            {res.item_type && <Chip size="small" variant="outlined" label={`item: ${res.item_type}`} />}
            {res.user_prompt && <Chip size="small" variant="outlined" label={`prompt: ${res.user_prompt}`} />}
          </Box> */}
          <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>
            <Chip size="small" color="error" label={`reason: ${reason}`} />
            <Chip size="small" variant="outlined" label={`pipeline: ${pipeline}`} />
            {res.item_type && <Chip size="small" variant="outlined" label={`item: ${res.item_type}`} />}
            {res.user_prompt && <Chip size="small" variant="outlined" label={`prompt: ${res.user_prompt}`} />}
            {quickScore !== null && <Chip size="small" variant="outlined" label={`quick_score: ${quickScore.toFixed(3)}`} />}
            {milProb !== null && <Chip size="small" variant="outlined" label={`military_prob: ${milProb.toFixed(3)}`} />}
          </Box>
          <Typography variant="caption" sx={{ color: "#7f0000" }}>
            Please try a different, clearly civilian image and benign prompt.
          </Typography>
        </Box>
      </Box>

      <Box sx={{ mt: 1 }}>
        <Typography variant="caption" sx={{ color: "#444" }}>
          If you think this was a mistake, contact support with the time and pipeline version shown above.
        </Typography>
        <Typography variant="caption" sx={{ mt: 0.5, display: "block" }}>
          Learn more about block reasons in{" "}
          <a href={`${API_BASE}/Safety/reasons`} target="_blank" rel="noreferrer">
            Safety → reasons
          </a>.
        </Typography>
      </Box>
    </Card>
  );
}


/* ---------------------------------
   Few-shot exemplars fetch + strip
---------------------------------- */
async function fetchExemplars(profile) {
  const res = await fetch(`${API_BASE}/FewShot/exemplars?profile=${encodeURIComponent(profile)}`);
  if (!res.ok) throw new Error(`failed to load exemplars (${res.status})`);
  const json = await res.json();
  return Array.isArray(json.exemplars) ? json.exemplars : [];
}

// Carousel wrapper for training exemplars: shows a fixed window, navigable via arrow buttons.
function TrainingStrip({ exemplars, visible = 7 }) {
  const [start, setStart] = useState(0);
  const total = exemplars?.length || 0;
  useEffect(() => {
    // reset when exemplar list changes
    setStart(0);
  }, [total]);
  if (!total) return null;
  const end = Math.min(start + visible, total);
  const windowItems = exemplars.slice(start, end);
  const canPrev = start > 0;
  const canNext = end < total;
  const step = visible; // scroll by page

  return (
   <Box
  sx={{
    position: "relative",
    mt: 0.5,
    p: 0.75,
    borderRadius: 1.5,
    background: "#fafafa",
    boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.06)",
  }}
>
  <Typography
    variant="subtitle2"
    sx={{ fontWeight: 700, mb: -2, color: "#444", fontSize: 12 }}
  >
    Training exemplars
  </Typography>

  <Box sx={{ position: "relative", display: "flex", alignItems: "center" }}>
    {/* Left button (no negative offset) */}
    <IconButton
      size="small"
      onClick={() => canPrev && setStart(Math.max(0, start - step))}
      disabled={!canPrev}
      sx={{
        position: "absolute",
        left: 4,
        top: "50%",
        transform: "translateY(-50%)",
        zIndex: 2,
        background: "#fff",
        boxShadow: "0 1px 4px rgba(0,0,0,0.15)",
        "&:hover": { background: "#f0f0f0" },
      }}
      aria-label="previous exemplars"
    >
      <ArrowBackIosNew fontSize="inherit" />
    </IconButton>

    {/* Visible window */}
    <Box
      sx={{
        flex: 1,
        px: 5.5,               // space for arrows on both sides
        overflow: "hidden",
        display: "flex",
        justifyContent: "center", // <-- center the track
      }}
    >
      {/* Track */}
      <Box
        sx={{
          display: "flex",
          gap: 0.75,
          transition: "transform .35s",
          mx: "auto",             // <-- keep it centered if narrower than window
        }}
      >
        {windowItems.map((ex, i) => (
          <Box
            key={start + i}
            sx={{
              width: 100,
              flex: "0 0 100px",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
            }}
          >
            <Box
              sx={{
                width: "100%",
                aspectRatio: "1 / 1",
                borderRadius: 1,
                overflow: "hidden",
                background: "#fff",
                boxShadow: "0 1px 4px rgba(0,0,0,0.12)",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
              }}
            >
              <img
                src={ex.url}
                alt={ex.label || "exemplar"}
                style={{
                  maxWidth: "100%",
                  maxHeight: "100%",
                  objectFit: "contain",
                  display: "block",
                  margin: "0 auto",
                }}
              />
            </Box>
            <Typography
              variant="caption"
              sx={{ mt: 0.25, color: "#333", fontWeight: 600, fontSize: 11 }}
            >
              {ex.label || "—"}
            </Typography>
          </Box>
        ))}
      </Box>
    </Box>

    {/* Right button */}
    <IconButton
      size="small"
      onClick={() => canNext && setStart(Math.min(total - visible, start + step))}
      disabled={!canNext}
      sx={{
        position: "absolute",
        right: 4,
        top: "50%",
        transform: "translateY(-50%)",
        zIndex: 2,
        background: "#fff",
        boxShadow: "0 1px 4px rgba(0,0,0,0.15)",
        "&:hover": { background: "#f0f0f0" },
      }}
      aria-label="next exemplars"
    >
      <ArrowForwardIos fontSize="inherit" />
    </IconButton>
  </Box>

  {/* Footer status */}
  {total > visible && (
    <Typography
      variant="caption"
      sx={{ display: "block", mt: 0.5, textAlign: "center", color: "#555", fontSize: 11 }}
    >
      Showing {start + 1}-{end} of {total}
    </Typography>
  )}
</Box>


  );
}

/* ---------------------------------
   Component
---------------------------------- */
const DetectionResult = ({ result }) => {
  const [correctCounts, setCorrectCounts] = useState({});
  const [userCorrections, setUserCorrections] = useState({});
  const [exemplars, setExemplars] = useState([]);
  const [exemplarState, setExemplarState] = useState({ profile: "", loading: false, error: null });
  const { enqueueSnackbar } = useSnackbar();
  const navigate = useNavigate();
  const location = useLocation();
  const dat = location.state?.result || result;

  // pagination
  const resultsArray = dat?.results || [dat];
  const [page, setPage] = useState(1);
  const perPage = 1;
  const pageCount = Math.ceil(resultsArray.length / perPage);
  const paginatedResults = resultsArray.slice((page - 1) * perPage, page * perPage);
  // load exemplars for current few-shot profile (if any)
  useEffect(() => {
    const profile =
      (dat?.few_shot_profile ||
        (Array.isArray(dat?.results) && dat.results[0]?.few_shot_profile)) ?? "";
    if (!profile) {
      setExemplars([]);
      setExemplarState({ profile: "", loading: false, error: null });
      return;
    }
    setExemplarState({ profile, loading: true, error: null });
    fetchExemplars(profile)
      .then(setExemplars)
      .then(() => setExemplarState((s) => ({ ...s, loading: false })))
      .catch((e) => {
        console.warn("Failed to load exemplars", e);
        setExemplars([]);
        setExemplarState({ profile, loading: false, error: e.message || "Failed" });
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dat?.few_shot_profile, dat?.results]);

  // early return AFTER hooks so hooks are not conditional
  if (!dat) return null;

  const handleCorrection = async (result_id,segments) => {
    if (!result_id) return enqueueSnackbar("Invalid result id", { variant: "warning" });
    const correctCount = correctCounts[result_id];
    if (correctCount === undefined || correctCount === "")
      return enqueueSnackbar("Please enter a correct count", { variant: "warning" });
    try {
      await correctResult({ result_id, correct_count: Number(correctCount), segments });
      console.log(segments);
      
      setUserCorrections((prev) => ({ ...prev, [result_id]: Number(correctCount) }));
      enqueueSnackbar("Correction saved", { variant: "success" });
    } catch (err) {
      enqueueSnackbar(err?.response?.data?.error || "Correction failed", { variant: "error" });
    }
  };

  return (
    <Box
      sx={{
        position: "fixed",
        inset: 0,
        width: "100%",
        height: "100vh",
        overflow: "hidden",
        bgcolor: "#fafafa",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        px: { xs: 1, sm: 2 },
        py: { xs: 1, sm: 2 },
      }}
    >
      <Box sx={{ width: "100%", maxWidth: { xs: 400, sm: 880, md: 1200 }, height: "100%", display: "flex", flexDirection: "column" }}>
        <Box sx={{ width: "100%", flex: 1, display: "flex", flexDirection: "column", gap: 1, minHeight: 0 }}>
          {paginatedResults.map((res, idx) => {
            const globalIdx = (page - 1) * perPage + idx;
            // NEW: blocked card (single or batch)
          if (res?.safety_blocked) {
            return <BlockedBanner key={`blocked-${globalIdx}`} res={res} />;
          }


            const image_src = res.image_url
              ? res.image_url
              : res.image_path
              ? `${API_BASE}/${res.image_path}`
              : null;
            const segments = res.segments || localStorage.getItem("segments") || 0;
            const segmentation_src = res.segmentation_url
              ? res.segmentation_url
              : res.segmentation_image_path
              ? `${API_BASE}/${res.segmentation_image_path}`
              : null;

            const merged_matches_src = res.matched_segments_merged_url
              ? res.matched_segments_merged_url
              : res.matched_segments_merged_path
              ? `${API_BASE}/${res.matched_segments_merged_path}`
              : null;
            

            const matches = normalizeMatches(res);
            const counter = res.count !== undefined ? res.count : res.model_count;
            const userCorrection =
              userCorrections[res.result_id] !== undefined
                ? userCorrections[res.result_id]
                : res.user_correction !== undefined
                ? res.user_correction
                : 0;
            const rid = res.result_id || res._id || "";

            const n = matches.length;
            // Enlarged thumbnail sizes for detected matches
            const minThumb = n <= 3 ? 200 : n <= 6 ? 170 : n <= 12 ? 140 : 120;

            return (
              <Card
                key={rid || globalIdx}
                sx={{
                  width: "100%",
                  height: "100%",
                  display: "grid",
                  gridTemplateRows: "auto 1fr auto auto auto",
                  gap: 1,
                  p: { xs: 1.25, sm: 2, md: 2.5 },
                  borderRadius: 2,
                  background: "#fff",
                  boxShadow: "0 8px 40px rgba(0,0,0,0.10)",
                  minHeight: 0,
                }}
              >
                {/* Title */}
                <Typography
                  variant="h5"
                  sx={{ fontWeight: 900, color: "#1976d2", letterSpacing: 1, fontSize: { xs: "1.05rem", sm: "1.35rem" } }}
                >
                  Detection Result {resultsArray.length > 1 ? `#${globalIdx + 1}` : ""}
                </Typography>

                {/* Media row */}
                <Box sx={{ display: "flex", gap: 1.25, alignItems: "stretch", minHeight: 0 }}>
                  {/* Left: original / segmentation */}
                  <Box
                    sx={{
                      flex: 1.25,
                      minWidth: 300,
                      minHeight:180,
                      borderRadius: 2.5,
                      background: "#f5f5f7",
                      boxShadow: "0 6px 24px rgba(25,118,210,0.12)",
                      overflow: "hidden",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      p: { xs: 2.75, sm: 1 },
                    }}
                  >
                    {(segmentation_src || image_src) ? (
                      <img
                        src={segmentation_src || image_src}
                        alt={segmentation_src ? "Segmentation" : "Original"}
                        style={{ width: "100%", height: "100%", objectFit: "contain", display: "block" }}
                      />
                    ) : null}
                  </Box>

                  {/* Right: matches / collage */}
                  <Box
                    sx={{
                      flex: 1,
                      minWidth: 300,
                      minHeight: 150,
                      borderRadius: 2,
                      background: "#fff",
                      boxShadow: "inset 0 0 0 1px rgba(0,0,0,0.06)",
                      overflow: "hidden",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                    }}
                  >
                    {merged_matches_src ? (
                      <img
                        src={merged_matches_src}
                        alt="Matched Segments"
                        style={{
                          width: "100%",
                          height: "100%",
                          objectFit: "contain",
                          display: "block",
                        }}
                      />
                    ) : matches.length > 0 ? (
                      <Box
                        sx={{
                          flex: 1,
                          width: "100%",
                          height: "100%",
                          overflow: "auto",
                          p: { xs: 0.75, sm: 0 },
                        }}
                      >
                        <Box
                          sx={{
                            display: "grid",
                            gridTemplateColumns: `repeat(auto-fill, minmax(${minThumb}px, 1fr))`,
                            gap: 1.25,
                          }}
                        >
                          {matches.map((m, i) => (
                            <Thumb key={i} data={m} />
                          ))}
                        </Box>
                      </Box>
                    ) : (
                      <Box sx={{ px: 2, textAlign: "center", color: "#555" }}>
                        {String(res.inference_mode || res.model_name).startsWith("zero-shot") && (counter ?? 0) > 0 ? (
                          <>
                            <Typography variant="body2" sx={{ fontWeight: 600, color: "#333" }}>
                              Matched segments not available for this zero-shot result.
                            </Typography>
                            <Typography variant="caption" sx={{ color: "#777" }}>
                              The model counted {counter} item(s), but per-segment crops weren’t saved.
                            </Typography>
                          </>
                        ) : (
                          <Typography variant="body2" sx={{ color: "#777" }}>
                            No matched segments
                          </Typography>
                        )}
                      </Box>
                    )}
                  </Box>

                </Box>

                {/* Training exemplars (few-shot reference images) */}
                {exemplarState.loading && (
                  <Box sx={{ mt: 1, p: 1, borderRadius: 2, background: "#fafafa", fontSize: 12, color: "#555" }}>
                    Loading training exemplars…
                  </Box>
                )}
                {!exemplarState.loading && exemplarState.error && (
                  <Box sx={{ mt: 1, p: 1, borderRadius: 2, background: "#ffe5e5", fontSize: 12, color: "#a30000" }}>
                    Failed to load exemplars: {exemplarState.error}
                  </Box>
                )}
                {!exemplarState.loading && !exemplarState.error && exemplars.length === 0 && exemplarState.profile && (
                  <Box sx={{ mt: 1, p: 1, borderRadius: 2, background: "#fafafa", fontSize: 12, color: "#666" }}>
                    No training exemplars returned for profile "{exemplarState.profile}".
                  </Box>
                )}
                <TrainingStrip exemplars={exemplars} />

                {/* Badges / Stats */}
                <Box sx={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 1.25, width: "100%" }}>
                  {/* mode chips */}
                  <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", justifyContent: "center" }}>
                    {(() => {
                      const mode = res.inference_mode || res.model_name;
                      if (!mode) return null;
                      const color = mode === 'few-shot-resnet' ? 'success' : (mode === 'few-shot-proto' ? 'info' : 'default');
                      return <Chip size="small" color={color} label={mode} />;
                    })()}
                    {!!res.few_shot_profile && <Chip size="small" color="primary" label={`profile: ${res.few_shot_profile}`} />}
                  </Box>

                  {/* class distribution (target-only via matched segments) */}
                  {(() => {
                    const ms = Array.isArray(res.matched_segments) ? res.matched_segments : [];
                    let counts = ms.reduce((acc, m) => {
                      const key = m?.label || m?.predicted_class;
                      if (key) acc[key] = (acc[key] || 0) + 1;
                      return acc;
                    }, {});
                    // Fallback: if API didn't provide matched_segments, derive from normalized matches shown
                    if (!counts || Object.keys(counts).length === 0) {
                      counts = (Array.isArray(matches) ? matches : []).reduce((acc, m) => {
                        const key = m?.label;
                        if (key) acc[key] = (acc[key] || 0) + 1;
                        return acc;
                      }, {});
                    }
                    const entries = Object.entries(counts || {});
                    if (entries.length === 0) return null;
                    return (
                      <Box sx={{ mt: 0.5, display: "flex", flexWrap: "wrap", gap: 0.75, justifyContent: "center" }}>
                        {entries.map(([k, v]) => (
                          <Chip key={k} size="small" label={`${k}: ${v}`} variant="outlined" />
                        ))}
                      </Box>
                    );
                  })()}

                  {/* base stats */}
                  <Box
                    sx={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: { xs: 1, sm: 2.5 },
                      alignItems: "center",
                      justifyContent: "center",
                      textAlign: "center",
                    }}
                  >
                    <Typography sx={{ fontSize: { xs: ".95rem", sm: "1rem" } }}>
                      <strong>Model Count:</strong> {counter}
                    </Typography>
                    {typeof res.count_confidence === "number" && (
                      <Typography sx={{ fontSize: { xs: ".95rem", sm: "1rem" } }}>
                        <strong>Count Confidence:</strong> {(res.count_confidence * 100).toFixed(1)}%
                      </Typography>
                    )}
                    <Typography sx={{ fontSize: { xs: ".95rem", sm: "1rem" } }}>
                      <strong>User Correction:</strong> {userCorrection}
                    </Typography>
                  </Box>
                </Box>


                {/* Form */}
                <Box sx={{ display: "flex", flexDirection: "column", gap: 1.25 }}>
                  <TextField
                    label="Correct Count"
                    type="number"
                    value={rid ? correctCounts[rid] || "" : ""}
                    onChange={(e) => rid && setCorrectCounts({ ...correctCounts, [rid]: e.target.value })}
                    fullWidth
                  />
                  <Button
                    variant="contained"
                    onClick={() => handleCorrection(rid,segments)}
                    fullWidth
                    sx={{
                      py: { xs: 0.9, sm: 1.1 },
                      fontWeight: 800,
                      fontSize: { xs: "1rem", sm: "1.05rem" },
                      background: "linear-gradient(135deg,#2e7d32,#1b5e20)",
                      color: "#fff",
                      borderRadius: 3,
                      boxShadow: "0 3px 10px rgba(46,125,50,0.15)",
                      "&:hover": {
                        boxShadow: "0 6px 15px rgba(46,125,50,0.25)",
                        transform: "translateY(-1px)",
                      },
                    }}
                  >
                    Submit Correction
                  </Button>
                </Box>

                {/* Footer */}
                <Box sx={{ display: "flex", flexDirection: "column", gap: 1 }}>
                  <Button
                    variant="outlined"
                    color="primary"
                    onClick={() => navigate("/results")}
                    fullWidth
                    sx={{
                      fontWeight: 800,
                      py: { xs: 0.9, sm: 1.1 },
                      minWidth: 120,
                      borderRadius: 3,
                      borderColor: "#1976d2",
                      color: "#1976d2",
                      fontSize: { xs: "1rem", sm: "1.05rem" },
                    }}
                  >
                    Previous Results
                  </Button>

                  {pageCount > 1 && (
                    <Box
                      sx={{
                        display: "flex",
                        justifyContent: "center",
                        alignItems: "center",
                        gap: 1,
                        background: "#f5f5f7",
                        borderRadius: 3,
                        boxShadow: "0 4px 15px rgba(0,0,0,0.10)",
                        px: { xs: 0.75, sm: 1 },
                        pt: "4px",
                        pb: { xs: 0.5, sm: 0.75 },
                        color: "#111",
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
                </Box>
              </Card>
            );
          })}
        </Box>
      </Box>
    </Box>
  );
};

export default DetectionResult;

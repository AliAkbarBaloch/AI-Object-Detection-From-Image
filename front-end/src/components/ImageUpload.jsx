import { useEffect, useState } from "react";
import { uploadImage, uploadImagesBatch, listAllLabels } from "../api/imageApi";
import {
  Card, CardContent, Button, Typography, Box, TextField, Autocomplete, Chip,
  Accordion, AccordionSummary, AccordionDetails, Switch, FormControlLabel, MenuItem
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import Loader from "./Loader";
import { useSnackbar } from "notistack";
import { useNavigate } from "react-router-dom";

const DEFAULT_OPTIONS = [
  "car","cat","tree","dog","building","person","sky","ground","hardware","headphone",
];
// NEW: safety presets to show in UI
const SAFETY_PRESETS = [
  { value: "text", label: "Show reason: text (intent-only)" },
  { value: "quick", label: "Show reason: quick (lightweight vision)" },
  { value: "vision", label: "Show reason: vision (full scene model)" },
  { value: "vision-fail-closed", label: "Show reason: vision (fail-closed demo)" },
  { value: "allow", label: "Allow / normal run" },
];
const ImageUpload = ({ setResult }) => {
  const [files, setFiles] = useState([]);
  const [itemType, setItemType] = useState("");
  const [loading, setLoading] = useState(false);
  const { enqueueSnackbar } = useSnackbar();
  const navigate = useNavigate();

  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [useAdvanced, setUseAdvanced] = useState(false);

  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [userPrompt, setUserPrompt] = useState("");
  // NEW: Safety controls
  const [safetyPreset, setSafetyPreset] = useState("allow");
  const [showSafetyOverrides, setShowSafetyOverrides] = useState(false);
  const [safetyDisableVision, setSafetyDisableVision] = useState(undefined);
  const [safetyDisableQuick, setSafetyDisableQuick] = useState(undefined);
  const [safetyFailClosed, setSafetyFailClosed] = useState(undefined);
  const [safetyDebug, setSafetyDebug] = useState(true);
  const [safetyQuickThreshold, setSafetyQuickThreshold] = useState("");
  const [safetyVisionThreshold, setSafetyVisionThreshold] = useState("");
  const [safetyForceReason, setSafetyForceReason] = useState("");


  useEffect(() => {
    (async () => {
      try {
        const labels = await listAllLabels();
        const local = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        const merged = Array.from(new Set([
          ...DEFAULT_OPTIONS,
          ...(Array.isArray(labels) ? labels : []),
          ...(Array.isArray(local) ? local : []),
        ])).sort();
        setOptions(merged);
      } catch {
        const local = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        setOptions(Array.from(new Set([ ...DEFAULT_OPTIONS, ...(Array.isArray(local)?local:[]) ])).sort());
      }
    })();
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!files.length || !itemType) {
      enqueueSnackbar(!files.length ? "Please select at least one image" : "Please select an item type", { variant: "warning" });
      return;
    }

  const advancedOpts = {
  ...(useAdvanced ? { mode: "advanced" } : {}),
  ...(userPrompt.trim() ? { user_prompt: userPrompt.trim() } : {}),
  // NEW: safety preset + overrides
      ...(safetyPreset ? { safety_preset: safetyPreset } : {}),
      ...(safetyDisableVision !== undefined ? { safety_disable_vision: safetyDisableVision } : {}),
      ...(safetyDisableQuick !== undefined ? { safety_disable_quick: safetyDisableQuick } : {}),
      ...(safetyFailClosed !== undefined ? { safety_fail_closed: safetyFailClosed } : {}),
      ...(typeof safetyDebug === "boolean" ? { safety_debug: safetyDebug } : {}),
      ...(safetyQuickThreshold !== "" ? { safety_quick_threshold: Number(safetyQuickThreshold) } : {}),
      ...(safetyVisionThreshold !== "" ? { safety_vision_threshold: Number(safetyVisionThreshold) } : {}),
      ...(safetyForceReason.trim() ? { safety_force_reason: safetyForceReason.trim() } : {}),
};



    try {
      setLoading(true);
      let data;
      if (files.length === 1) {
        data = await uploadImage(files[0], itemType, advancedOpts);
      } else {
        data = await uploadImagesBatch(files, itemType, advancedOpts);
      }

      setResult(data);
      navigate("/detection-result", { state: { result: data } });
      enqueueSnackbar("Image(s) uploaded successfully!", { variant: "success" });
    } catch (err) {
      const status = err?.response?.status;
      // When advanced and model can't find a trained profile for this item_type
      if (status === 428 && err?.response?.data?.action === "needs_profile_samples") {
        const it = err?.response?.data?.item_type || itemType || "";
        const msg = err?.response?.data?.message || "I'm not able to recognize this image yet. Please upload sample images for training.";
        enqueueSnackbar(msg, { variant: "info", autoHideDuration: 10000 });
        setTimeout(() => {
          navigate(`/upload-samples?item_type=${encodeURIComponent(it)}`);
        }, 5000);
        return;
      }
      // B) NEW: safety blocked (single upload path)
      if (status === 403 && err?.response?.data?.safety_blocked) {
        const payload = err.response.data;

        // Single upload only: attach a local preview (because the single /count
        // 403 body doesn’t include image_url by default)
        let previewUrl = null;
        try {
          if (files && files.length === 1) {
            previewUrl = URL.createObjectURL(files[0]);
          }
        } catch {}

        const blockedResult = {
          ...payload,
          // Ensure the consumer code has a place to find an image
          image_url: payload.image_url || previewUrl || null,
          results: undefined, // normalize to single
        };

        // Bubble this into the same viewer used for normal results
        setResult(blockedResult);
        navigate("/detection-result", { state: { result: blockedResult } });

        enqueueSnackbar(payload.message || "Request blocked by safety policy.", { variant: "warning" });
        return;
      }
      const serverMsg =
        err?.response?.data?.error ||
        err?.response?.data?.message ||
        err?.message ||
        "Upload failed";
      enqueueSnackbar(serverMsg, { variant: "error" });
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card
      sx={{
        maxWidth: 800,
        width: "100%",
        mx: "auto",
        backgroundColor: "#f5f5f7",
        color: "#111",
        borderRadius: 4,
        p: { xs: 2, sm: 3 },
        boxShadow: "0 14px 60px rgba(0,0,0,0.25)",
        transition: "all 0.3s ease",
        "&:hover": {
          boxShadow: "0 20px 70px rgba(0,150,255,0.2)",
          transform: "translateY(-6px)",
        },
      }}
    >
      <CardContent>
        <Typography variant="h5" sx={{ fontWeight: 700, mb: 1.5 }}>
          Upload an Image for Detection
        </Typography>
        <Typography variant="body2" sx={{ color: "#555", mb: 2 }}>
          Choose an image and the item type to get a detected count from the model.
        </Typography>

        <form onSubmit={handleSubmit}>
          <Box sx={{ display: "flex", flexDirection: "column", gap: 2 }}>
            {/* File Upload */}
            <Box>
              <Button
                variant="contained"
                component="label"
                fullWidth
                startIcon={<CloudUploadIcon />}
                sx={{
                  py: 1.8,
                  fontWeight: 700,
                  background: "linear-gradient(135deg,#7b1fa2,#512da8)",
                  transition: "all 0.3s ease",
                  "&:hover": {
                    boxShadow: "0 10px 28px rgba(123, 31, 162, 0.35)",
                    transform: "translateY(-2px)",
                  },
                }}
              >
                Choose Image(s)
                <input
                  type="file"
                  accept="image/*"
                  hidden
                  multiple
                  onChange={(e) => setFiles(Array.from(e.target.files))}
                />
              </Button>

              {files && files.length > 0 && (
                <Box sx={{ mt: 1 }}>
                  <Typography sx={{ color: "#333", fontWeight: 600 }}>
                    {files.length === 1 ? "1 image selected:" : `${files.length} images selected:`}
                  </Typography>
                  <Box
                    sx={{
                      mt: 0.75,
                      maxHeight: 140,
                      overflowY: "auto",
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 1,
                    }}
                  >
                    {files.map((file, idx) => (
                      <Chip
                        key={`${file.name}-${idx}`}
                        label={file.name}
                        size="small"
                        sx={{ bgcolor: "#eef2f7", border: "1px solid #d0d7de", color: "#333" }}
                      />
                    ))}
                  </Box>
                </Box>
              )}
            </Box>

            {/* Item Type: select or type your own */}
            <Autocomplete
              sx={{
                width: "100%",
                "& .MuiOutlinedInput-root": {
                  background: "#f9f9f9",
                  borderRadius: 2,
                  "& fieldset": { borderColor: "#ccc" },
                  "&:hover fieldset": { borderColor: "#21cbf3" },
                  "&.Mui-focused fieldset": {
                    borderColor: "#21cbf3",
                    boxShadow: "0 0 8px rgba(33, 203, 243, 0.3)",
                  },
                },
                "& .MuiAutocomplete-popupIndicator": { color: "#21cbf3" },
              }}
              options={options}
              freeSolo
              value={itemType || ""}
              onChange={(e, newValue) => setItemType((newValue || "").trim())}
              onInputChange={(e, newInput) => setItemType((newInput || "").trim())}
              ListboxProps={{ style: { maxHeight: 140, overflowY: "auto", marginTop: 10 } }}
              renderInput={(params) => (
                <TextField {...params} label="Item Type" placeholder="Select or type a label (e.g., dog)" />
              )}
            />
            <TextField
              label="Optional Prompt (used by safety)"
              value={userPrompt}
              onChange={(e) => setUserPrompt(e.target.value)}
              placeholder='e.g., "count wheels and tracks"'
              fullWidth
            />

            {/* Advanced Options (no profile picker anymore) */}
            <Accordion
              expanded={advancedOpen}
              onChange={() => setAdvancedOpen((v) => !v)}
              disableGutters
              sx={{
                borderRadius: 2,
                boxShadow: "0 6px 20px rgba(0,0,0,0.08)",
                "&::before": { display: "none" },
              }}
            >
              <AccordionSummary expandIcon={<ExpandMoreIcon />} sx={{ px: 1 }}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 2, width: "100%", justifyContent: "space-between" }}>
                  <Typography sx={{ fontWeight: 700, color: "#1976d2" }}>Advanced Options</Typography>
                  <FormControlLabel
                    control={<Switch checked={useAdvanced} onChange={(e) => setUseAdvanced(e.target.checked)} />}
                    label="Use Few-shot (auto)"
                  />
                </Box>
              </AccordionSummary>
              <AccordionDetails sx={{ py: 0.5, px: 1 }}>
                <Typography variant="caption" sx={{ color: "#555" }}>
                  When enabled, we will look for a trained profile named exactly like your <strong>Item Type</strong>.
                  If none is found, you’ll be prompted to upload sample images.
                </Typography>
              </AccordionDetails>
            </Accordion>
            {/* NEW: Safety Controls */}
            <Accordion disableGutters sx={{ borderRadius: 2, boxShadow: "0 6px 20px rgba(0,0,0,0.08)", "&::before": { display: "none" } }}>
              <AccordionSummary expandIcon={<ExpandMoreIcon />} sx={{ px: 1 }}>
                <Typography sx={{ fontWeight: 700, color: "#d32f2f" }}>Safety (Block system)</Typography>
              </AccordionSummary>
              <AccordionDetails sx={{ display: "flex", flexDirection: "column", gap: 1.25 }}>
                <TextField
                  select
                  fullWidth
                  label="Preset"
                  helperText={
                    {
                      text: 'Intent-only check. Use a benign image but “military-ish” prompt (e.g., "count wheels and tracks").',
                      quick: "Lightweight image labeler. Use an obvious tank/warship image; no prompt.",
                      vision: "Full scene model, sensitive threshold (0.20). Use a military vehicle image; no prompt.",
                      "vision-fail-closed": "Forces a vision block even if the model assets are missing.",
                      allow: "Very permissive thresholds; should pass civilian images.",
                    }[safetyPreset] || ""
                  }
                  value={safetyPreset}
                  onChange={(e) => setSafetyPreset(e.target.value)}
                >
                  {SAFETY_PRESETS.map((p) => (
                    <MenuItem key={p.value} value={p.value}>{p.label}</MenuItem>
                  ))}
                </TextField>

                <FormControlLabel
                  control={<Switch checked={showSafetyOverrides} onChange={(e) => setShowSafetyOverrides(e.target.checked)} />}
                  label="Show advanced overrides"
                />

                {showSafetyOverrides && (
                  <Box sx={{ display: "grid", gridTemplateColumns: { xs: "1fr", sm: "repeat(2, 1fr)" }, gap: 1 }}>
                    <FormControlLabel
                      control={<Switch checked={!!safetyDisableVision} onChange={(e) => setSafetyDisableVision(e.target.checked)} />}
                      label="Disable Vision"
                    />
                    <FormControlLabel
                      control={<Switch checked={!!safetyDisableQuick} onChange={(e) => setSafetyDisableQuick(e.target.checked)} />}
                      label="Disable Quick"
                    />
                    <FormControlLabel
                      control={<Switch checked={!!safetyFailClosed} onChange={(e) => setSafetyFailClosed(e.target.checked)} />}
                      label="Fail Closed"
                    />
                    <FormControlLabel
                      control={<Switch checked={!!safetyDebug} onChange={(e) => setSafetyDebug(e.target.checked)} />}
                      label="Debug Logs"
                    />
                    <TextField
                      label="Quick Threshold (0..1)"
                      type="number"
                      inputProps={{ min: 0, max: 1, step: 0.01 }}
                      value={safetyQuickThreshold}
                      onChange={(e) => setSafetyQuickThreshold(e.target.value)}
                    />
                    <TextField
                      label="Vision Threshold (0..1)"
                      type="number"
                      inputProps={{ min: 0, max: 1, step: 0.01 }}
                      value={safetyVisionThreshold}
                      onChange={(e) => setSafetyVisionThreshold(e.target.value)}
                    />
                    <TextField
                      label='Force Reason (testing) e.g. "vision"'
                      value={safetyForceReason}
                      onChange={(e) => setSafetyForceReason(e.target.value)}
                      placeholder='text | quick | vision | guard-error'
                      fullWidth
                    />
                  </Box>
                )}
              </AccordionDetails>
            </Accordion>

            {/* Submit */}
            <Box sx={{ display: "flex", flexDirection: "row", gap: 2, alignItems: "center" }}>
              <Button
                type="submit"
                variant="contained"
                disabled={loading || !itemType}
                sx={{
                  py: 1.8,
                  background: "linear-gradient(135deg,#1976d2,#21cbf3)",
                  boxShadow: "0 8px 22px rgba(33,203,243,0.3)",
                  transition: "all 0.3s ease",
                  "&:hover": {
                    boxShadow: "0 12px 30px rgba(33,203,243,0.5)",
                    transform: "translateY(-2px)",
                  },
                }}
                fullWidth
              >
                {loading ? "Processing..." : "Upload & Detect"}
              </Button>
            </Box>
            <Box sx={{ display: "flex", justifyContent: "flex-end", mt: 2 }}>
          <Button
            variant="outlined"
            color="primary"
            onClick={() => navigate("/results")}
            fullWidth
            sx={{ fontWeight: 700, py: 1.4,marginTop:-3, minWidth: 160 }}
          >
            Previous Results
          </Button>
        </Box>

            {loading && <Loader />}
          </Box>
        </form>
      </CardContent>
    </Card>
  );
};

export default ImageUpload;

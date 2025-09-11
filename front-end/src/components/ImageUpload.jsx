import { useEffect, useState } from "react";
import { uploadImage, uploadImagesBatch, listFewShotProfiles, createFewShotProfile, listAllLabels } from "../api/imageApi";
import {
  Card, CardContent, Button, Typography, Box, TextField, Autocomplete, Chip,
  Accordion, AccordionSummary, AccordionDetails, Switch, FormControlLabel, Grid
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import Loader from "./Loader";
import { useSnackbar } from "notistack";
import { useNavigate } from "react-router-dom";

const DEFAULT_OPTIONS = [
  "car","cat","tree","dog","building","person","sky","ground","hardware","headphone",
];

const ImageUpload = ({ setResult }) => {
  const [files, setFiles] = useState([]);
  const [itemType, setItemType] = useState("");
  const [loading, setLoading] = useState(false);
  const { enqueueSnackbar } = useSnackbar();
  const navigate = useNavigate();

  // Advanced options
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [useAdvanced, setUseAdvanced] = useState(false);

  // Few-shot profiles are normalized to STRING NAMES
  const [fewShotProfiles, setFewShotProfiles] = useState([]);
  const [selectedProfile, setSelectedProfile] = useState(null); // string | null
  const [options, setOptions] = useState(DEFAULT_OPTIONS);

  // Few-shot quick create
  const [newProfileName, setNewProfileName] = useState("");

  useEffect(() => {
    (async () => {
      try {
        const profiles = await listFewShotProfiles();
        const names =
          profiles?.map?.((p) => (typeof p === "string" ? p : p?.name)).filter(Boolean) || [];
        setFewShotProfiles(names);
      } catch {
        // ignore
      }
      try {
        const labels = await listAllLabels();
        const local = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        const merged = Array.from(new Set([...
          DEFAULT_OPTIONS,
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
    // Require profile when advanced is enabled
    if (useAdvanced) {
      const prof = typeof selectedProfile === "string" ? selectedProfile.trim() : "";
      if (!prof) {
        enqueueSnackbar("Please select a Few-shot profile", { variant: "warning" });
        return;
      }
    }
    // Always require an item type (backend requires it)
    const runningFewShot = useAdvanced && typeof selectedProfile === "string" && selectedProfile.trim();
    if (!files.length || !itemType) {
      enqueueSnackbar(!files.length ? "Please select at least one image" : "Please select an item type", { variant: "warning" });
      return;
    }


    const advancedOpts = useAdvanced
      ? {
          mode: "advanced",
          ...(typeof selectedProfile === "string" && selectedProfile.trim()
            ? { few_shot_profile: selectedProfile.trim() }
            : {}),
        }
      : {};

    try {
      setLoading(true);
      let data;
      if (files.length === 1) {
        data = await uploadImage(files[0], itemType, advancedOpts);
      } else {
        data = await uploadImagesBatch(files, itemType, advancedOpts);
      }

      // If backend auto-switched the profile, inform the user for at least 5 seconds
      if (useAdvanced && data) {
        const switched = data.profile_auto_switched || data?.results?.profile_auto_switched;
        const msg = data.profile_switch_message;
        const switchedTo = data.profile_switched_to;
        if (switched && msg) {
          enqueueSnackbar(msg, { variant: "info", autoHideDuration: 5000 });
        }
        if (switched && typeof switchedTo === "string") {
          setSelectedProfile(switchedTo);
        }
      }
      setResult(data);
  navigate("/detection-result", { state: { result: data } });
      enqueueSnackbar("Image(s) uploaded successfully!", { variant: "success" });
    } catch (err) {
      const status = err?.response?.status;
      // Handle backend directive for missing profile samples
      if (status === 428 && err?.response?.data?.action === "needs_profile_samples") {
        const p = err?.response?.data?.profile || selectedProfile || "";
        const it = err?.response?.data?.item_type || itemType || "";
        enqueueSnackbar("Oh I am not able to predict this image. Please upload sample images.", { variant: "info" });
        navigate(`/upload-samples?profile=${encodeURIComponent(p)}&item_type=${encodeURIComponent(it)}`);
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

  const handleCreateProfile = async () => {
    const name = (newProfileName || "").trim();
    if (!name) {
      enqueueSnackbar("Enter a profile name", { variant: "warning" });
      return;
    }
    try {
      await createFewShotProfile({ name });
      const profiles = await listFewShotProfiles();
      const names =
        profiles?.map?.((p) => (typeof p === "string" ? p : p?.name)).filter(Boolean) || [];
      setFewShotProfiles(names);
      setSelectedProfile(name);
      setNewProfileName("");
      enqueueSnackbar("Profile created", { variant: "success" });
    } catch (e) {
      enqueueSnackbar("Failed to create profile", { variant: "error" });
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
              value={itemType || null}
              onChange={(e, newValue) => setItemType((newValue || "").trim())}
              onInputChange={(e, newInput) => setItemType((newInput || "").trim())}
              ListboxProps={{ style: { maxHeight: 140, overflowY: "auto", marginTop: 10 } }}
              renderInput={(params) => (
                <TextField {...params} label="Item Type" placeholder="Select or type a label (e.g., dog)" />
              )}
            />

            {/* Advanced Options */}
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
                    label="Enable"
                  />
                </Box>
              </AccordionSummary>
              <AccordionDetails sx={{ py: 0.5, px: 1 }}>
                {/* Few-shot profile selector */}
                <Box sx={{ width: '100%' }}>
                  <Autocomplete
                    options={fewShotProfiles}
                    value={selectedProfile || null}
                    onChange={(e, v) => setSelectedProfile(v || null)}
                    sx={{ width: '100%' }}
                    renderInput={(params) => (
                      <TextField
                        {...params}
                        label="Few-shot Profile (optional)"
                        fullWidth
                        sx={{
                          '& .MuiOutlinedInput-root': {
                            height: 64,
                            fontSize: 16,
                            '& .MuiOutlinedInput-input': { py: 1.5 },
                          },
                          '& .MuiInputLabel-root': { fontSize: 14 },
                        }}
                      />
                    )}
                  />
                </Box>

        {useAdvanced && selectedProfile && (
                  <Box
                    sx={{
          mt: 1,
          p: 0.75,
                      borderRadius: 1.5,
                      bgcolor: "#e3f2fd",
                      color: "#0d47a1",
          fontSize: 12,
                      fontWeight: 700,
                    }}
                  >
          Few-shot enabled — select a profile to classify segments using profile "{selectedProfile}".
                  </Box>
                )}
              </AccordionDetails>
            </Accordion>

            {/* Submit + Prev results */}
            <Box sx={{ display: "flex", flexDirection: "row", gap: 2, alignItems: "center" }}>
              <Button
                type="submit"
                variant="contained"
                disabled={
                  loading || !itemType || (useAdvanced && !(typeof selectedProfile === "string" && selectedProfile.trim()))
                }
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
                sx={{ fontWeight: 700, py: 1.4, minWidth: 160 }}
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

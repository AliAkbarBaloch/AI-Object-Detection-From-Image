import { useEffect, useState } from "react";
import {
  uploadImage,
  uploadImagesBatch,
  listFewShotProfiles,
  createFewShotProfile,
  addFewShotExemplars,
} from "../api/imageApi";
import {
  Card, CardContent, Button, Typography, Box, TextField, Autocomplete, Chip,
  Accordion, AccordionSummary, AccordionDetails, Switch, FormControlLabel, Grid
} from "@mui/material";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import Loader from "./Loader";
import { useSnackbar } from "notistack";
import { useNavigate } from "react-router-dom";

const options = [
  "car","cat","tree","dog","building","person","sky","ground","hardware",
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

  // SAM params (strings to preserve empty vs 0)
  const [pointsPerSide, setPointsPerSide] = useState("");
  const [predIou, setPredIou] = useState("");
  const [stability, setStability] = useState("");
  const [minRegion, setMinRegion] = useState("");
  const [maxMasks, setMaxMasks] = useState("");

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
    })();
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    // allow itemType to be empty if advanced few-shot is enabled
    const runningFewShot = useAdvanced && typeof selectedProfile === "string" && selectedProfile.trim();
    if (!files.length || (!runningFewShot && !itemType)) {
      enqueueSnackbar(runningFewShot ? "Please select at least one image" : "Please select an item type or enable Few-shot", { variant: "warning" });
      return;
    }


    const advancedOpts = useAdvanced
      ? {
          mode: "advanced",
          ...(typeof selectedProfile === "string" && selectedProfile.trim()
            ? { few_shot_profile: selectedProfile.trim() }
            : {}),
          ...(pointsPerSide !== "" ? { points_per_side: Number(pointsPerSide) } : {}),
          ...(predIou !== "" ? { pred_iou_thresh: Number(predIou) } : {}),
          ...(stability !== "" ? { stability_score_thresh: Number(stability) } : {}),
          ...(minRegion !== "" ? { min_mask_region_area: Number(minRegion) } : {}),
          ...(maxMasks !== "" ? { max_masks: Number(maxMasks) } : {}),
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
      setResult(data);
      navigate("/detection-result", { state: { result: data } });
      enqueueSnackbar("Image(s) uploaded successfully!", { variant: "success" });
    } catch (err) {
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

            {/* Item Type */}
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
              value={itemType || null}
              onChange={(e, newValue) => setItemType(newValue || "")}
              ListboxProps={{ style: { maxHeight: 140, overflowY: "auto", marginTop: 10 } }}
              renderInput={(params) => (
                <TextField {...params} label="Select Item Type" placeholder="Choose one..."  />
              )}
            />

            {/* Advanced Options */}
            <Accordion
              expanded={advancedOpen}
              onChange={() => setAdvancedOpen((v) => !v)}
              sx={{
                borderRadius: 2,
                boxShadow: "0 6px 20px rgba(0,0,0,0.08)",
                "&::before": { display: "none" },
              }}
            >
              <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                <Box sx={{ display: "flex", alignItems: "center", gap: 2, width: "100%", justifyContent: "space-between" }}>
                  <Typography sx={{ fontWeight: 700, color: "#1976d2" }}>Advanced Options</Typography>
                  <FormControlLabel
                    control={<Switch checked={useAdvanced} onChange={(e) => setUseAdvanced(e.target.checked)} />}
                    label="Enable"
                  />
                </Box>
              </AccordionSummary>
              <AccordionDetails>
                <Grid container spacing={2}>
                  {/* Few-shot profile selector + quick create */}
                  <Grid item xs={12} md={6}>
                    <Autocomplete
                      options={fewShotProfiles} // strings
                      value={selectedProfile || null}
                      onChange={(e, v) => setSelectedProfile(v || null)}
                      renderInput={(params) => <TextField {...params} label="Few-shot Profile (optional)" />}
                    />
                    <Box sx={{ mt: 1, display: "flex", gap: 1 }}>
                      <TextField
                        label="New Profile Name"
                        value={newProfileName}
                        onChange={(e) => setNewProfileName(e.target.value)}
                        size="small"
                        fullWidth
                      />
                      <Button variant="outlined" onClick={handleCreateProfile}>
                        Create
                      </Button>
                    </Box>
                  </Grid>

                  {/* SAM knobs */}
                  <Grid item xs={12} md={6}>
                    <Grid container spacing={1.5}>
                      <Grid item xs={6}>
                        <TextField
                          label="points_per_side"
                          type="number"
                          value={pointsPerSide}
                          onChange={(e) => setPointsPerSide(e.target.value)}
                          fullWidth
                          size="small"
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          label="pred_iou_thresh"
                          type="number"
                          inputProps={{ step: "0.01", min: "0", max: "1" }}
                          value={predIou}
                          onChange={(e) => setPredIou(e.target.value)}
                          fullWidth
                          size="small"
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          label="stability_score_thresh"
                          type="number"
                          inputProps={{ step: "0.01", min: "0", max: "1" }}
                          value={stability}
                          onChange={(e) => setStability(e.target.value)}
                          fullWidth
                          size="small"
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          label="min_mask_region_area"
                          type="number"
                          value={minRegion}
                          onChange={(e) => setMinRegion(e.target.value)}
                          fullWidth
                          size="small"
                        />
                      </Grid>
                      <Grid item xs={6}>
                        <TextField
                          label="max_masks"
                          type="number"
                          value={maxMasks}
                          onChange={(e) => setMaxMasks(e.target.value)}
                          fullWidth
                          size="small"
                        />
                      </Grid>
                    </Grid>
                  </Grid>
                </Grid>

                {useAdvanced && selectedProfile && (
                  <Box
                    sx={{
                      mt: 1.5,
                      p: 1,
                      borderRadius: 1.5,
                      bgcolor: "#e3f2fd",
                      color: "#0d47a1",
                      fontSize: 13,
                      fontWeight: 700,
                    }}
                  >
                    Few-shot enabled — you can leave "Item Type" empty. The model will classify segments using profile "{selectedProfile}".
                  </Box>
                )}
              </AccordionDetails>
            </Accordion>

            {/* Submit + Prev results */}
            <Box sx={{ display: "flex", flexDirection: "row", gap: 2, alignItems: "center" }}>
              <Button
                type="submit"
                variant="contained"
                disabled={loading}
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

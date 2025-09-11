import { useEffect, useMemo, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import {
  Box,
  Button,
  Card,
  CardContent,
  Grid,
  TextField,
  Typography,
  Chip,
  Divider,
  Autocomplete
} from "@mui/material";
import CloudUploadIcon from "@mui/icons-material/CloudUpload";
import { useSnackbar } from "notistack";
import {
  addFewShotExemplars,
  createFewShotProfile,
  trainFewShotProfile,
  listAllLabels
} from "../api/imageApi";

const useQuery = () => new URLSearchParams(useLocation().search);

const DEFAULT_LABELS = [
  "car","cat","tree","dog","building","person","sky","ground","hardware","headphone",
];

const UploadSamples = () => {
  const query = useQuery();
  const navigate = useNavigate();
  const { enqueueSnackbar } = useSnackbar();

  const initialProfile = (query.get("profile") || "").trim();
  const initialItemType = (query.get("item_type") || "").trim();

  const [profile, setProfile] = useState(initialProfile);
  const [label, setLabel] = useState(initialItemType);
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(false);

  // label suggestions (merge server + local + defaults)
  const [labelOptions, setLabelOptions] = useState(DEFAULT_LABELS);

  useEffect(() => {
    (async () => {
      try {
        const fromServer = await listAllLabels();
        const fromLocal = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        const merged = Array.from(
          new Set([ ...DEFAULT_LABELS,
            ...(Array.isArray(fromServer) ? fromServer : []),
            ...(Array.isArray(fromLocal) ? fromLocal : []),
          ])
        ).sort();
        setLabelOptions(merged);
      } catch {
        const fromLocal = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        setLabelOptions(Array.from(new Set([ ...DEFAULT_LABELS, ...(Array.isArray(fromLocal)?fromLocal:[]) ])).sort());
      }
    })();
  }, []);

  const canProceed = useMemo(() => !!(profile && label && files.length > 0), [profile, label, files]);

  const handleCreateUploadTrain = async () => {
    const name = (profile || "").trim();
    const lab = (label || "").trim();
    if (!name || !lab || files.length === 0) {
      enqueueSnackbar("Provide profile, label, and at least one image", { variant: "warning" });
      return;
    }
    try {
      setLoading(true);
      // 1) Create the profile folder and mandatory files
      await createFewShotProfile({ name });

      // 2) Upload exemplars for this label
      await addFewShotExemplars({ name, label: lab, files });

      // cache label locally so item-type options include it immediately
      try {
        const arr = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        if (!arr.includes(lab)) {
          localStorage.setItem("custom_labels", JSON.stringify([ ...arr, lab ]));
        }
      } catch {}

      enqueueSnackbar(`Profile created and added ${files.length} image${files.length>1?'s':''} to "${lab}"`, { variant: "success" });

      // 3) Train now
      const train = await trainFewShotProfile({ name });
      if (train?.ok === false) {
        throw new Error(train?.error || "Training failed");
      }
      enqueueSnackbar("Training complete. Redirecting to Home…", { variant: "success" });
      setTimeout(() => navigate("/home"), 900);
    } catch (e) {
      const msg =
        e?.response?.data?.errors?.images ||
        e?.response?.data?.errors?.fields ||
        e?.response?.data?.error ||
        e?.message ||
        "Operation failed";
      enqueueSnackbar(String(msg), { variant: "error" });
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box sx={{ width: "100%", display: "flex", justifyContent: "center", py: 2 }}>
      <Card
        sx={{
          width: "100%",
          maxWidth: 800,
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
          <Typography variant="h5" sx={{ fontWeight: 700, mb: 1 }}>
            Upload Sample Images
          </Typography>
          <Typography variant="body2" sx={{ color: "#555", mb: 2 }}>
            Add labeled examples to your few-shot profile to improve recognition.
          </Typography>

          <Grid container spacing={2}>
            {/* Profile name */}
            <Grid item xs={12}>
              <TextField
                label="Profile name"
                value={profile}
                onChange={(e) => setProfile(e.target.value)}
                helperText="A new profile will be created if it doesn't exist"
                fullWidth
                sx={{
                  "& .MuiOutlinedInput-root": {
                    background: "#f9f9f9",
                    borderRadius: 2,
                    "& fieldset": { borderColor: "#ccc" },
                    "&:hover fieldset": { borderColor: "#21cbf3" },
                    "&.Mui-focused fieldset": {
                      borderColor: "#21cbf3",
                      boxShadow: "0 0 8px rgba(33,203,243,0.3)",
                    },
                  },
                }}
              />
            </Grid>

            {/* Label (Autocomplete) */}
            <Grid item xs={12}>
              <Autocomplete
                // 1) Force the component itself to stretch
                sx={{
                  display: "block",
                  width: 160, // == 100%
                  // last-resort if your theme locks width: 300px
                  // width: "100% !important",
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
                options={labelOptions}
                freeSolo
                value={label || null}
                onChange={(_, newValue) => setLabel((newValue || "").trim())}
                onInputChange={(_, newInput) => setLabel((newInput || "").trim())}
                ListboxProps={{ style: { maxHeight: 140, overflowY: "auto", marginTop: 10 } }}
                renderInput={(params) => (
                  <TextField
                    {...params}
                    // 2) Also make the input full width
                    fullWidth
                    label="Label"
                    placeholder="Select or type a label (e.g., dog)"
                  />
                )}
              />
            </Grid>
            {/* File Upload */}
            <Grid item xs={12}>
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
                    boxShadow: "0 10px 28px rgba(123,31,162,0.35)",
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
                    {files.map((f, i) => (
                      <Chip
                        key={`${f.name}-${i}`}
                        label={f.name}
                        size="small"
                        sx={{ bgcolor: "#eef2f7", border: "1px solid #d0d7de", color: "#333" }}
                      />
                    ))}
                  </Box>
                </Box>
              )}
            </Grid>

            {/* Actions */}
            <Grid item xs={12} sx={{ display: "flex", flexDirection: "column", gap: 1.25 }}>
              <Button
                variant="contained"
                onClick={handleCreateUploadTrain}
                disabled={!canProceed || loading}
                fullWidth
                sx={{
                  py: 1.8,
                  fontWeight: 800,
                  background: "linear-gradient(135deg,#1976d2,#21cbf3)",
                  boxShadow: "0 8px 22px rgba(33,203,243,0.3)",
                  transition: "all 0.3s ease",
                  "&:hover": {
                    boxShadow: "0 12px 30px rgba(33,203,243,0.5)",
                    transform: "translateY(-2px)",
                  },
                }}
              >
                {loading ? "Processing..." : "Create profile, Upload & Train"}
              </Button>

              <Button variant="outlined" onClick={() => navigate("/home")} fullWidth sx={{ fontWeight: 700, py: 1.4 }}>
                Back to Home
              </Button>
            </Grid>
          </Grid>

          <Divider sx={{ my: 2 }} />

          <Typography variant="caption" sx={{ color: "#64748b" }}>
            Tip: You can start training with a single label. Adding more labels later can improve accuracy.
          </Typography>
        </CardContent>
      </Card>
    </Box>
  );
};

export default UploadSamples;

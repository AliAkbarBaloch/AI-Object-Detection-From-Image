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
  listAllLabels,
  autoGenerateAndTrain,
} from "../api/imageApi";

const useQuery = () => new URLSearchParams(useLocation().search);

const DEFAULT_LABELS = [
  "car","cat","tree","dog","building","person","sky","ground","hardware","headphone",
];

const UploadSamples = () => {
  const query = useQuery();
  const navigate = useNavigate();
  const { enqueueSnackbar } = useSnackbar();

  // we now use only label; profile name = label
  const initialItemType = (query.get("item_type") || "").trim();

  const [label, setLabel] = useState(initialItemType);
  const [files, setFiles] = useState([]);
  const [loading, setLoading] = useState(false);

  // Auto-generate params
  const [genCount, setGenCount] = useState(4);
  const [instancesPerImage, setInstancesPerImage] = useState(1);
  const [background, setBackground] = useState("a neutral studio background");
  const [width, setWidth] = useState(512);
  const [height, setHeight] = useState(512);

  // label suggestions
  const [labelOptions, setLabelOptions] = useState(DEFAULT_LABELS);

  useEffect(() => {
    (async () => {
      try {
        const fromServer = await listAllLabels();
        const fromLocal = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        const merged = Array.from(
          new Set([
            ...DEFAULT_LABELS,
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

  const canProceed = useMemo(() => !!(label && files.length > 0), [label, files]);
  const canGenerate = useMemo(() => !!(label && genCount > 0 && width > 0 && height > 0 && instancesPerImage > 0), [label, genCount, width, height, instancesPerImage]);

  const handleCreateUploadTrain = async () => {
    const lab = (label || "").trim();
    if (!lab || files.length === 0) {
      enqueueSnackbar("Provide label and at least one image", { variant: "warning" });
      return;
    }
    try {
      setLoading(true);

      // Profile name = label
      await createFewShotProfile({ name: lab });

      // Upload exemplars for this label (profile = label)
      await addFewShotExemplars({ name: lab, label: lab, files });

      // cache label locally so item-type options include it immediately
      try {
        const arr = JSON.parse(localStorage.getItem("custom_labels") || "[]");
        if (!arr.includes(lab)) {
          localStorage.setItem("custom_labels", JSON.stringify([ ...arr, lab ]));
        }
      } catch {}

      enqueueSnackbar(`Profile "${lab}" created & added ${files.length} image${files.length>1?'s':''}`, { variant: "success" });

      // Train now
      const train = await trainFewShotProfile({ name: lab });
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
  maxWidth: 1280,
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
            Add labeled examples to create a few-shot profile. The profile name will match the label.
          </Typography>

          <Grid container spacing={2}>
            {/* Label (Autocomplete) */}
            <Grid item xs={12}>
              <Autocomplete
                fullWidth
                sx={{
                  display: "block",
                  width: "100%",
                  minWidth: { xs: "100%", sm: 600, md: 900 },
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
                ListboxProps={{ style: { maxHeight: 240, overflowY: "auto", marginTop: 10 } }}
                renderInput={(params) => (
                  <TextField
                    {...params}
                    fullWidth
                    label="Label / Profile Name"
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
                  fontWeight: 800,
                  fontSize: '1rem',
                  minHeight: 56,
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
                {loading ? "Processing..." : "Create (by label), Upload & Train"}
              </Button>
            </Grid>

            {/* Separator title for auto-generate section */}
            <Grid item xs={12}>
              <Typography align="center" sx={{ fontWeight: 800, py: 1.4 }}>
                Or: Auto Generate & Train
              </Typography>
            </Grid>

            <Grid item xs={12}><Divider /></Grid>

            {/* Auto-Generate Controls */}
            {/* <Grid item xs={12}>
              <Typography variant="h6" sx={{ fontWeight: 700, mb: 1 }}>Or: Auto Generate & Train</Typography>
            </Grid> */}
            <Grid item xs={12} sm={6}>
              <TextField label="How many images" type="number" value={genCount} onChange={(e)=>setGenCount(parseInt(e.target.value||"0",10))} fullWidth />
            </Grid>
            <Grid item xs={12} sm={6}>
              <TextField label="Instances per image" type="number" value={instancesPerImage} onChange={(e)=>setInstancesPerImage(parseInt(e.target.value||"0",10))} fullWidth />
            </Grid>
            <Grid item xs={12}>
              <TextField label="Background / Scene" value={background} onChange={(e)=>setBackground(e.target.value)} fullWidth />
            </Grid>
            <Grid item xs={6}>
              <TextField label="Width" type="number" value={width} onChange={(e)=>setWidth(parseInt(e.target.value||"0",10))} fullWidth />
            </Grid>
            <Grid item xs={6}>
              <TextField label="Height" type="number" value={height} onChange={(e)=>setHeight(parseInt(e.target.value||"0",10))} fullWidth />
            </Grid>

            <Grid item xs={12}>
              <Box sx={{ display: 'flex', gap: 1 }}>
                <Button
                  variant="contained"
                  disabled={!canGenerate || loading}
                  onClick={async ()=>{
                  const lab = (label||"").trim();
                  if (!lab) {
                    enqueueSnackbar("Provide label", { variant: "warning" }); return;
                  }
                  try {
                    setLoading(true);
                    const resp = await autoGenerateAndTrain({
                      name: lab,        // profile name = label
                      label: lab,
                      count: Number(genCount),
                      instances_per_image: Number(instancesPerImage),
                      background,
                      width: Number(width),
                      height: Number(height),
                      quality: "ultra",
                      trainNow: true,
                    });
                    if (resp?.ok === false) throw new Error(resp?.error || "Failed to generate");
                    enqueueSnackbar(`Generated ${Number(genCount)} image(s) and trained "${lab}"`, { variant: "success" });
                    setTimeout(()=>navigate("/home"), 900);
                  } catch (e) {
                    const msg = e?.response?.data?.error || e?.message || "Auto-generate failed";
                    enqueueSnackbar(String(msg), { variant: "error" });
                  } finally {
                    setLoading(false);
                  }
                  }}
                  sx={{
                    flex: 1.5,
                    py: 1.6,
                    fontWeight: 800,
                    background: "linear-gradient(135deg,#0d9488,#14b8a6)",
                    boxShadow: "0 8px 22px rgba(13,148,136,0.3)",
                  }}
                >
                  {loading ? "Processing..." : "Generate Images & Train"}
                </Button>
                <Button
                  variant="outlined"
                  onClick={() => navigate('/home')}
                  sx={{ flexBasis: 180, fontWeight: 700, py: 1.6 }}
                >
                  Back to Home
                </Button>
              </Box>
            </Grid>
          </Grid>

          <Divider sx={{ my: 2 }} />

          <Typography variant="caption" sx={{ color: "#64748b" }}>
            Tip: The profile is created using the label text you enter above.
          </Typography>
        </CardContent>
      </Card>
    </Box>
  );
};

export default UploadSamples;

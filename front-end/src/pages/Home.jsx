import { useEffect, useState } from "react";
import ImageUpload from "../components/ImageUpload";
import DetectionResult from "../components/DetectionResult";
import {
  Box,
  Card,
  CardContent,
  Typography,
  FormControlLabel,
  Switch,
  Autocomplete,
  TextField,
} from "@mui/material";
import { listFewShotProfiles } from "../api/imageApi";

const Home = () => {
  const [result, setResult] = useState(null);

  // few-shot controls (exposed on Home)
  const [useAdvanced, setUseAdvanced] = useState(false);
  const [selectedProfile, setSelectedProfile] = useState(""); // string
  const [profiles, setProfiles] = useState([]);

  useEffect(() => {
    (async () => {
      try {
        const names =
          (await listFewShotProfiles())?.map?.((p) =>
            typeof p === "string" ? p : p?.name
          ) || [];
        setProfiles(names.filter(Boolean));
      } catch {
        setProfiles([]);
      }
    })();
  }, []);

  return (
    <Box
      sx={{
        width: "100%",
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        py: { xs: 0.5, sm: 1 },
      }}
    >
      <Box
        sx={{
          width: "100%",
          maxWidth: { xs: 360, sm: 700, md: 900 },
          mx: "auto",
          background: "#fff",
          borderRadius: 5,
          boxShadow: "0 8px 40px rgba(0,0,0,0.10)",
          p: { xs: 1.5, sm: 3 },
          mb: 2,
          display: "flex",
          flexDirection: "column",
          gap: 2,
        }}
      >
        <Typography
          variant="h3"
          align="center"
          sx={{
            fontWeight: 800,
            letterSpacing: "0.5px",
            color: "#1976d2",
            textShadow: "0 2px 8px rgba(25,118,210,0.08)",
          }}
        >
          AI Image Detection Dashboard
        </Typography>


        {/* Uploader (synchronized with the Home-level controls) */}
        <ImageUpload
          setResult={setResult}
          externalUseAdvanced={useAdvanced}
          onUseAdvancedChange={setUseAdvanced}
          externalProfile={selectedProfile}
          onProfileChange={setSelectedProfile}
        />
      </Box>

      {/* Detection Result Section */}
      {result && (
        <Box
          sx={{
            width: "100%",
            maxWidth: { xs: 360, sm: 700, md: 900 },
            mx: "auto",
            mb: 2,
          }}
        >
          <DetectionResult result={result} />
        </Box>
      )}
    </Box>
  );
};

export default Home;

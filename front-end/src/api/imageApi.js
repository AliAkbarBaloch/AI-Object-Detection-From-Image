import api from "./axiosConfig";

// ---------- Few-shot profile APIs ----------
export const createFewShotProfile = async ({ name }) => {
  const form = new FormData();
  form.append("name", name);
  const { data } = await api.post("/FewShot/create", form);
  return data;
};

export const listFewShotProfiles = async () => {
  const { data } = await api.get("/FewShot/list");
  return data?.profiles || [];
};

export const listAllLabels = async () => {
  const { data } = await api.get("/FewShot/labels");
  return data?.labels || [];
};

export const deleteFewShotProfile = async (name) => {
  const form = new FormData();
  form.append("name", name);
  const { data } = await api.post("/FewShot/delete", form);
  return data;
};

export const addFewShotExemplars = async ({ name, label, files }) => {
  const form = new FormData();
  form.append("name", name);
  form.append("label", label);
  (files || []).forEach((f) => form.append("images", f));
  const { data } = await api.post("/FewShot/add_exemplars", form, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
};

export const trainFewShotProfile = async ({ name, epochs, lr, batch_size, weight_decay, unfreeze_last_block }) => {
  const form = new FormData();
  form.append("name", name);
  if (epochs !== undefined) form.append("epochs", String(epochs));
  if (lr !== undefined) form.append("lr", String(lr));
  if (batch_size !== undefined) form.append("batch_size", String(batch_size));
  if (weight_decay !== undefined) form.append("weight_decay", String(weight_decay));
  if (unfreeze_last_block !== undefined) form.append("unfreeze_last_block", String(unfreeze_last_block));
  const { data } = await api.post("/FewShot/train_resnet", form);
  return data;
};

// ---------- Counting APIs ----------
const appendAdvancedParams = (formData, opts = {}) => {
  const {
    mode, // "basic" | "advanced"
    // NOTE: few_shot_profile intentionally not used anymore — backend derives from item_type
    user_prompt,
    points_per_side,
    pred_iou_thresh,
    stability_score_thresh,
    min_mask_region_area,
    max_masks,

    // NEW: safety preset + overrides
    safety_preset,
    safety_disable_vision,
    safety_disable_quick,
    safety_fail_closed,
    safety_debug,
    safety_quick_threshold,
    safety_vision_threshold,
    safety_force_reason,
  } = opts || {};

  if (mode) formData.append("mode", mode);
  if (typeof user_prompt === "string" && user_prompt.trim().length > 0) {
    formData.append("user_prompt", user_prompt.trim());
  }
  if (points_per_side !== undefined && points_per_side !== null) formData.append("points_per_side", String(points_per_side));
  if (pred_iou_thresh !== undefined && pred_iou_thresh !== null) formData.append("pred_iou_thresh", String(pred_iou_thresh));
  if (stability_score_thresh !== undefined && stability_score_thresh !== null) formData.append("stability_score_thresh", String(stability_score_thresh));
  if (min_mask_region_area !== undefined && min_mask_region_area !== null) formData.append("min_mask_region_area", String(min_mask_region_area));
  if (max_masks !== undefined && max_masks !== null) formData.append("max_masks", String(max_masks));
  // --- NEW: safety knobs ---
  if (safety_preset) formData.append("safety_preset", safety_preset);
  if (safety_disable_vision !== undefined && safety_disable_vision !== null) {
    formData.append("safety_disable_vision", String(Boolean(safety_disable_vision)));
  }
  if (safety_disable_quick !== undefined && safety_disable_quick !== null) {
    formData.append("safety_disable_quick", String(Boolean(safety_disable_quick)));
  }
  if (safety_fail_closed !== undefined && safety_fail_closed !== null) {
    formData.append("safety_fail_closed", String(Boolean(safety_fail_closed)));
  }
  if (safety_debug !== undefined && safety_debug !== null) {
    formData.append("safety_debug", String(Boolean(safety_debug)));
  }
  if (typeof safety_quick_threshold === "number") {
    formData.append("safety_quick_threshold", String(safety_quick_threshold));
  }
  if (typeof safety_vision_threshold === "number") {
    formData.append("safety_vision_threshold", String(safety_vision_threshold));
  }
  if (safety_force_reason) {
    formData.append("safety_force_reason", String(safety_force_reason));
  }
};

export const uploadImagesBatch = async (files, itemType, advancedOpts = {}) => {
  const user_id = localStorage.getItem("user_id");
  if (!user_id) {
    throw new Error("User is not logged in");
  }
  const formData = new FormData();
  for (let file of files) formData.append("images", file);
  formData.append("item_type", itemType);
  formData.append("user_id", user_id);
  appendAdvancedParams(formData, advancedOpts);

  const { data } = await api.post("Counting/batch_count", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });
  return data;
};

export const uploadImage = async (file, itemType, advancedOpts = {}) => {
  const user_id = localStorage.getItem("user_id");
  if (!user_id) {
    throw new Error("User is not logged in");
  }
  const formData = new FormData();
  formData.append("image", file);
  formData.append("item_type", itemType);
  formData.append("user_id", user_id);
  appendAdvancedParams(formData, advancedOpts);

  const { data } = await api.post("Counting/count", formData, {
    headers: { "Content-Type": "multipart/form-data" },
  });

  return data;
};

export const correctResult = async ({ result_id, correct_count ,segments}) => {
  const { data } = await api.post("/Correction/correct", { result_id, correct_count,segments });
  return data;
};

export const loginUser = async (email, password) => {
  const { data } = await api.post(
    "/Auth/login",
    { email, password },
    { headers: { "Content-Type": "application/json" } }
  );
  if (data?.user_id) {
    localStorage.setItem("user_id", data.user_id);
    localStorage.setItem("segments", data.segments);
  }
  return data;
};

export const registerUser = async (name, email, password) => {
  const { data } = await api.post("/Auth/register", { name, email, password });
  return data;
};

export const getPreviousResults = async () => {
  const user_id = localStorage.getItem("user_id");
  if (!user_id) {
    throw new Error("User is not logged in");
  }
  const { data } = await api.get(`/Auth/previous-results?user_id=${user_id}`, {
    headers: { "Content-Type": "application/json" },
  });
  return data;
};

// ---------- Auto-generate exemplars API ----------
export const autoGenerateAndTrain = async (payload) => {
  const { data } = await api.post("/FewShot/auto_generate_exemplars", payload, {
    headers: { "Content-Type": "application/json" },
  });
  return data;
};

// Pinned model files and scoring constants. Every download is checked against
// these hashes before use, so a changed file upstream fails loudly.
const REPO = "https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/4649052661e53c7000355844105f8a1792088239/";

export const MODEL_FILES = {
  vision: { path: "onnx/vision_model_quantized.onnx", bytes: 99499129, sha256: "ef14a954f3d57e1806666432bd9785004c1dc27100aa260eee0cb0f10a5de058" },
  text: { path: "onnx/text_model_quantized.onnx", bytes: 111475220, sha256: "ad0329b1f35acc66d8953ff2559ce358da8eb0a7011794cf951523d63a4dbce2" },
  tokenizer: { path: "tokenizer.json", bytes: 2398744, sha256: "4a17c975210be5ab4c36b47d8dae4eefb866dbfb1e676e394aad85dc30a3ae08" },
  tokenizerConfig: { path: "tokenizer_config.json", bytes: 739, sha256: "9a38d3c6b5e26fe5dcc607eda95e38d78d30d9291835bb9e8116e8174c1d4ba2" },
};

// Tests serve the same files from this machine; the hashes still apply.
export const modelBase = (loc) =>
  loc && ["localhost", "127.0.0.1"].includes(loc.hostname) && new URLSearchParams(loc.search).get("models") === "local"
    ? "/__models/" : REPO;

export const DIM = 768;
export const IMAGE_SIZE = 224;
export const TEXT_LEN = 64;
export const PAD_ID = 1;

// Averaged per label. Chosen on 536 MIT training images, not on the field photos (D15).
export const TEMPLATES = [
  "a photo of a {}",
  "a photo of the inside of a {}",
  "an interior photo of a {}",
  "a bright photo of a {}",
  "this is a {}",
];
// Two of the templates above talk about interiors, which only makes sense for rooms.
export const GENERAL_TEMPLATES = ["a photo of a {}", "a bright photo of a {}", "this is a {}"];

export const LIMITS = { fileBytes: 60e6, pixels: 80e6, labels: 100, labelChars: 60 };

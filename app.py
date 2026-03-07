import os
import numpy as np
import rasterio
import torch
import segmentation_models_pytorch as smp
from flask import Flask, render_template, request
from PIL import Image

app = Flask(__name__)

# ===== Paths =====
UPLOAD_FOLDER = "static/uploads"
PRED_FOLDER = "static/preds"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PRED_FOLDER, exist_ok=True)

# ===== Load Model =====
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=12,
    classes=1
)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.to(device)
model.eval()


# ===== Normalization Functions =====
def normalize_image_with_dataset_percentiles(image, p_low, p_high):
    for i in range(image.shape[0]):
        band = image[i]
        band = np.clip(band, p_low[i], p_high[i])
        band = (band - p_low[i]) / (p_high[i] - p_low[i] + 1e-6)
        image[i] = band
    return image


# ===== Load percentiles =====
percentiles = np.load("percentiles.npz")  
p_low = percentiles["p_low"]
p_high = percentiles["p_high"]


# ===== Prediction Function =====
def predict_image(image_path):
    with rasterio.open(image_path) as src:
        image = src.read().astype(np.float32)

    # ---- normalization ----
    image = normalize_image_with_dataset_percentiles(image, p_low, p_high)

    # ---- to tensor ----
    img_tensor = torch.tensor(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        pred = torch.sigmoid(output)
        pred = (pred > 0.5).float()

    mask = pred[0, 0].cpu().numpy()

    # ---- mask PNG 0-255 ----
    mask_img = (mask * 255).astype(np.uint8)

    # ---- RGB false color image ----
    rgb_img = np.stack([image[3], image[4], image[2]], axis=-1)
    rgb_img = (rgb_img - rgb_img.min()) / (rgb_img.max() - rgb_img.min() + 1e-6)
    rgb_img_uint8 = (rgb_img*255).astype(np.uint8)

    # ---- overlay PNG ----
    overlay = rgb_img_uint8.copy()
    overlay_mask = np.zeros_like(overlay)
    overlay_mask[:, :, 0] = mask * 255   # Red channel
    overlay_mask[:, :, 2] = mask * 255   # Blue channel
    overlay = (overlay * 0.7 + overlay_mask * 0.3).astype(np.uint8)

    return mask_img, overlay


# ===== Flask Routes =====
@app.route("/", methods=["GET","POST"])
def index():
    input_path = None
    mask_path = None
    overlay_path = None
    gt_mask_path = None

    if request.method == "POST":
        file = request.files["image"]
        input_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(input_path)

        # ---- predicted mask + overlay ----
        mask_img, overlay_img = predict_image(input_path)

        # save predicted mask
        mask_path = os.path.join(PRED_FOLDER, "mask.png")
        Image.fromarray(mask_img).save(mask_path)

        # save overlay
        overlay_path = os.path.join(PRED_FOLDER, "overlay.png")
        Image.fromarray(overlay_img).save(overlay_path)

        # ---- ground truth mask ----
        original_mask_path = os.path.join("data/labels", os.path.basename(file.filename).replace(".tif", ".png"))
        gt_mask_path = os.path.join(PRED_FOLDER, "gt_mask.png")
        if os.path.exists(original_mask_path):
            gt_mask = np.array(Image.open(original_mask_path))
            if gt_mask.max() <= 1:
                gt_mask = (gt_mask * 255).astype(np.uint8)
            Image.fromarray(gt_mask).save(gt_mask_path)
        else:
            gt_mask_path = None

    return render_template(
        "index.html",
        input_image=input_path,
        mask_image=mask_path,
        overlay_image=overlay_path,
        gt_mask_image=gt_mask_path
    )


if __name__ == "__main__":
    app.run(debug=True)
import pathlib
if pathlib.os.name != "nt":
    pathlib.WindowsPath = pathlib.PosixPath

import io
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import gradio as gr
from PIL import Image, ImageOps, UnidentifiedImageError
from fastai.vision.all import PILImage, load_learner
import torch

_learner = None

try:
    import pillow_heif
except ImportError:
    pillow_heif = None

try:
    import plum
    for _name in (
        "alias",
        "autoreload",
        "bear",
        "dispatcher",
        "function",
        "method",
        "overload",
        "parametric",
        "promotion",
        "resolver",
        "signature",
        "type",
        "util",
        "version",
        "repr",
    ):
        try:
            _module = __import__(f"plum._{_name}", fromlist=["*"])
        except ImportError:
            continue
        sys.modules.setdefault(f"plum.{_name}", _module)
except ImportError:
    pass


def load_model():
    global _learner
    if _learner is None:
        _learner = load_learner("vehicle_model.pkl")
    return _learner


def _ensure_heif():
    if pillow_heif is None:
        raise gr.Error(
            "HEIC/HEIF support is disabled. Install pillow-heif to enable it."
        )
    pillow_heif.register_heif_opener()


def _describe_image(img: Image.Image) -> Dict[str, Any]:
    return {
        "width": img.width,
        "height": img.height,
        "mode": img.mode,
    }


def _metadata_markdown(before: Image.Image, after: Image.Image) -> str:
    return "\n".join(
        [
            f"- Original: {before.width}x{before.height} ({before.mode})",
            f"- Processed: {after.width}x{after.height} ({after.mode})",
        ]
    )


def _load_pil_image(
    file: Union[str, Image.Image, Any], enable_heif: bool = False
) -> Image.Image:
    if isinstance(file, Image.Image):
        return ImageOps.exif_transpose(file).convert("RGB")
    file_path = file if isinstance(file, str) else getattr(file, "name", None)
    if not file_path:
        raise gr.Error("Could not read the uploaded image.")
    if enable_heif:
        _ensure_heif()
    with open(file_path, "rb") as f:
        raw = f.read()
    print("Uploaded file:", file_path)
    print("File size:", len(raw))
    print("First bytes:", raw[:16])
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return img
    except UnidentifiedImageError:
        raise gr.Error(
            "Unsupported image format. Try a standard JPG or PNG or enable HEIC support."
        )


def _preprocess_image(
    img: Image.Image,
    resize_longest: Optional[int] = None,
    auto_contrast: bool = False,
) -> Image.Image:
    work = img.copy()
    if resize_longest:
        work = ImageOps.contain(work, (resize_longest, resize_longest))
    if auto_contrast:
        work = ImageOps.autocontrast(work)
    return work


def _predict(
    file: Union[str, Image.Image, Any],
    resize_longest: Optional[int] = None,
    enable_heif: bool = False,
    auto_contrast: bool = False,
):
    learner = load_model()
    pil_img = _load_pil_image(file, enable_heif=enable_heif)
    before_meta = _describe_image(pil_img)
    processed = _preprocess_image(
        pil_img,
        resize_longest=resize_longest,
        auto_contrast=auto_contrast,
    )
    after_meta = _describe_image(processed)
    fa_img = PILImage.create(processed)
    _, _, probs = learner.predict(fa_img)
    vocab = list(learner.dls.vocab) if hasattr(learner, "dls") else None
    top_probs, top_idxs = probs.topk(5)
    top_probs = top_probs.tolist()
    top_idxs = top_idxs.tolist()
    if vocab:
        mapping = {vocab[int(i)]: float(p) for p, i in zip(top_probs, top_idxs)}
    else:
        mapping = {f"class_{int(i)}": float(p) for p, i in zip(top_probs, top_idxs)}
    top_label = max(mapping.items(), key=lambda kv: kv[1])[0]
    meta_md = "\n".join(
        [
            f"- Original: {before_meta['width']}x{before_meta['height']} ({before_meta['mode']})",
            f"- Processed: {after_meta['width']}x{after_meta['height']} ({after_meta['mode']})",
        ]
    )
    return top_label, mapping, processed, meta_md


# ====================== API FOR CUSTOM HTML ======================
def predict_api(file):
    """Dedicated API endpoint for your custom HTML frontend"""
    if file is None:
        raise gr.Error("No file uploaded")
    return _predict(file, enable_heif=False)


# ====================== GRADIO INTERFACE ======================
with gr.Blocks(title="🚗 Vehicle Classification") as demo:
    gr.Markdown("# Vehicle Classification\nUpload a vehicle image.")
    
    with gr.Row():
        with gr.Column():
            image_file = gr.File(
                label="Upload image",
                file_types=["image"],
                file_count="single",
            )
            webcam_input = gr.Image(
                label="Capture from camera",
                sources=["webcam"],
                type="pil",
            )
        with gr.Column():
            top_label = gr.Textbox(label="Top prediction", interactive=False)
            top_probs = gr.Label(num_top_classes=5, label="Top 5 probabilities")
            preview = gr.Image(label="What it saw", type="pil")
            meta = gr.Markdown(label="Image details")

    image_file.change(
        _predict,
        inputs=[image_file],
        outputs=[top_label, top_probs, preview, meta],
    )
    webcam_input.change(
        _predict,
        inputs=[webcam_input],
        outputs=[top_label, top_probs, preview, meta],
    )

    # ✅ This is the API endpoint your HTML will call
    gr.Interface(
        fn=predict_api,
        inputs=gr.File(label="Image", file_types=["image"]),
        outputs=[
            gr.Textbox(label="Top prediction"),
            gr.Label(num_top_classes=5, label="Top 5 probabilities"),
            gr.Image(label="What it saw", type="pil"),
            gr.Markdown(label="Status")
        ],
        api_name="predict",
    ).render()   # ✅ .render() mounts it inside the Blocks context

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
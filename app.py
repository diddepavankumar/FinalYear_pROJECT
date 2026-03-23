import io
import hashlib
import os
import re
import tempfile
import uuid
from typing import Dict, List

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from gtts import gTTS
from sklearn.cluster import KMeans
from transformers import BlipForConditionalGeneration, BlipProcessor
import webcolors
from webcolors import hex_to_rgb
from webcolors._definitions import _CSS3_HEX_TO_NAMES
from deep_translator import GoogleTranslator


@st.cache_resource(show_spinner=False)
def load_blip():
    """Load BLIP model once per Streamlit server."""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model


def pil_from_upload(uploaded_file) -> Image.Image:
    data = uploaded_file.getvalue()
    return Image.open(io.BytesIO(data)).convert("RGB")


def pil_from_bytes(image_bytes: bytes) -> Image.Image:
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def simplify_color_name(css3_name: str) -> str:
    """Map CSS3 color names to a small consistent palette for captions/UI."""
    name = (css3_name or "").lower()
    if not name:
        return "Gray"
    if "black" in name:
        return "Black"
    if "brown" in name or "sienna" in name or "chocolate" in name or "peru" in name:
        return "Brown"
    if "red" in name or "crimson" in name or "tomato" in name or "salmon" in name:
        return "Red"
    if "blue" in name or "navy" in name or "azure" in name or "skyblue" in name:
        return "Blue"
    if "green" in name or "emerald" in name or "seagreen" in name:
        return "Green"
    if "white" in name or "snow" in name or "whitesmoke" in name:
        return "White"
    if "yellow" in name or "gold" in name or "khaki" in name:
        return "Yellow"
    if "orange" in name or "darkorange" in name or "orangered" in name:
        return "Orange"
    if "gray" in name or "grey" in name or "silver" in name:
        return "Gray"
    if "purple" in name or "magenta" in name:
        return "Purple"
    if "pink" in name:
        return "Pink"
    return css3_name.title()


def closest_color(rgb_tuple: tuple) -> str:
    """
    Convert RGB values to the closest readable color name.

    Uses Euclidean distance to the CSS3 palette (nearest hex color), then
    simplifies the CSS3 name to a small consistent set.
    """
    r, g, b = [int(x) for x in rgb_tuple]
    min_distance = float("inf")
    closest_css3_name = "gray"

    for hex_value, name in _CSS3_HEX_TO_NAMES.items():
        rc, gc, bc = hex_to_rgb(hex_value)
        distance = (rc - r) ** 2 + (gc - g) ** 2 + (bc - b) ** 2
        if distance < min_distance:
            min_distance = distance
            closest_css3_name = name

    return simplify_color_name(closest_css3_name)


def extract_dominant_colors(image: Image.Image) -> List[Dict[str, float]]:
    """
    Returns a list like:
    [{"color": "Red", "percentage": 45}, ...]
    """
    # 1) Resize for performance
    img = image.convert("RGB").resize((150, 150))
    img_np = np.array(img)  # RGB
    pixels = img_np.reshape(-1, 3)

    # 2) Dynamic cluster count based on color diversity
    #    (count of unique RGB triplets in the downsampled image)
    unique_count = int(np.unique(pixels, axis=0).shape[0])
    if unique_count < 3:
        k = 2
    elif unique_count < 100:
        k = 4
    else:
        k = 6
    k = min(max(k, 2), 8)

    # 3) KMeans clustering
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_

    # 4) Percent dominance
    counts = np.bincount(labels, minlength=k).astype(np.float64)
    percentages = counts / max(counts.sum(), 1.0) * 100.0

    colors: List[Dict[str, float]] = []
    for i in range(k):
        if percentages[i] < 5:
            continue
        rgb = tuple(map(int, centers[i]))
        colors.append({"color": closest_color(rgb), "percentage": round(float(percentages[i]), 2)})

    # 5) Sort and enforce min/max colors
    colors.sort(key=lambda x: x["percentage"], reverse=True)
    colors = colors[:8]

    if len(colors) < 2:
        # If everything got filtered out by the 5% rule, take top-2 clusters.
        top2 = np.argsort(percentages)[::-1][:2]
        colors = [{"color": closest_color(tuple(map(int, centers[i]))), "percentage": round(float(percentages[i]), 2)} for i in top2]

    return colors


def generate_color_caption(base_caption: str, colors: List[Dict[str, float]]) -> str:
    """
    Insert top 3 detected colors naturally into the caption.
    """
    base_caption = (base_caption or "").strip()
    if not base_caption or not colors:
        return base_caption

    top_colors = []
    for item in colors[:3]:
        c = item.get("color")
        if not c:
            continue
        # Avoid duplicates within the list
        if c not in top_colors:
            top_colors.append(c)

    if not top_colors:
        return base_caption

    # Avoid duplicating colors if BLIP already mentioned them.
    lowered = base_caption.lower()
    filtered = [c for c in top_colors if c and c.lower() not in lowered]
    filtered = filtered[:3] if filtered else top_colors[:3]

    if len(filtered) == 1:
        colors_phrase = filtered[0]
    elif len(filtered) == 2:
        colors_phrase = f"{filtered[0]} and {filtered[1]}"
    else:
        # Use 3 colors with natural grammar: "Red, Blue and White"
        colors_phrase = f"{filtered[0]}, {filtered[1]} and {filtered[2]}"

    # Try to inject colors right after an initial article: "a <noun>..." / "an <noun>..."
    # Example: "a car parked..." -> "a red and blue car parked..."
    m = re.match(r"^(a|an|the)\s+(.*)$", base_caption, flags=re.IGNORECASE)
    if m:
        article = m.group(1).lower()
        rest = m.group(2)
        # "the" is also common; inject similarly even though it's not perfect grammar.
        return f"{article} {colors_phrase} {rest}"

    # Fallback: prepend in a natural way.
    return f"A {colors_phrase} scene: {base_caption}"


@st.cache_data(show_spinner=False)
def translate_caption(caption: str) -> Dict[str, str]:
    """
    Translate caption into English, Hindi, and Telugu.
    Returns {"English": ..., "Hindi": ..., "Telugu": ...}
    """
    caption = (caption or "").strip()
    if not caption:
        return {"English": "", "Hindi": "", "Telugu": ""}

    out = {"English": caption, "Hindi": caption, "Telugu": caption}

    # deep-translator is synchronous and avoids googletrans async/httpx issues.
    try:
        out["Hindi"] = GoogleTranslator(source="auto", target="hi").translate(caption)
    except Exception:
        out["Hindi"] = caption
    try:
        # Telugu target code
        out["Telugu"] = GoogleTranslator(source="auto", target="te").translate(caption)
    except Exception:
        out["Telugu"] = caption

    return out


def speak_caption(text: str, language_code: str, output_dir: str) -> str:
    """
    Convert text to speech using gTTS, save temporarily as MP3, return file path.
    """
    text = (text or "").strip()
    if not text:
        return ""

    tts = gTTS(text=text, lang=language_code)
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.join(output_dir, "caption_audio.mp3")
    if os.path.exists(filename):
        try:
            os.remove(filename)
        except Exception:
            # If removal fails, gTTS will overwrite or raise; we'll surface that later.
            pass
    tts.save(filename)
    return filename


@st.cache_data(show_spinner=False)
def extract_dominant_colors_cached(image_bytes: bytes) -> List[Dict[str, float]]:
    image = pil_from_bytes(image_bytes)
    return extract_dominant_colors(image)


@st.cache_data(show_spinner=False)
def generate_blip_caption_cached(image_bytes: bytes) -> str:
    image = pil_from_bytes(image_bytes)
    processor, model = load_blip()
    inputs = processor(images=image, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=60, num_beams=4, early_stopping=True)
    return processor.decode(out[0], skip_special_tokens=True).strip()


def enhance_caption_pipeline_from_bytes(image_bytes: bytes) -> Dict[str, object]:
    colors = extract_dominant_colors_cached(image_bytes)
    base_caption = generate_blip_caption_cached(image_bytes)
    enhanced_caption = generate_color_caption(base_caption, colors)
    return {"colors": colors, "base_caption": base_caption, "enhanced_caption": enhanced_caption}


st.title("Image Captioning- Moha")
st.write("Upload an image to get a caption.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image_bytes = uploaded_file.getvalue()
    image = pil_from_bytes(image_bytes)
    st.image(image, caption="Uploaded Image.", use_container_width=True)

    st.write("")
    st.write("Generating caption...")

    try:
        with st.spinner("Analyzing colors and generating caption..."):
            result = enhance_caption_pipeline_from_bytes(image_bytes)
    except Exception as e:
        st.error(f"Failed to generate caption: {e}")
        st.stop()

    colors = result["colors"]
    base_caption = result["base_caption"]
    enhanced_caption = result["enhanced_caption"]

    st.subheader("Detected Colors")
    if colors:
        for item in colors:
            st.write(f'{item["color"]} ({item["percentage"]}%)')
    else:
        st.write("No colors detected.")

    st.subheader("Generated Caption")
    st.write(f"Caption: {enhanced_caption}")

    st.subheader("Translations")
    language = st.selectbox("Select Language", ["English", "Hindi", "Telugu"])

    try:
        translations = translate_caption(enhanced_caption)
    except Exception:
        translations = {"English": enhanced_caption, "Hindi": enhanced_caption, "Telugu": enhanced_caption}

    st.write(f"Hindi: {translations.get('Hindi', '')}")
    st.write(f"Telugu: {translations.get('Telugu', '')}")

    language_to_tts = {"English": "en", "Hindi": "hi", "Telugu": "te"}
    tts_lang = language_to_tts.get(language, "en")
    text_to_speak = translations.get(language, enhanced_caption)

    st.subheader("Audio Playback")
    if "audio_dir" not in st.session_state:
        st.session_state["audio_dir"] = os.path.join(tempfile.gettempdir(), f"caption_audio_{uuid.uuid4().hex}")

    # Auto-read once per (caption, language) combo.
    auto_key = hashlib.sha256((text_to_speak + "|" + tts_lang).encode("utf-8")).hexdigest()
    if st.session_state.get("last_auto_audio_key") != auto_key:
        try:
            with st.spinner("Reading caption aloud..."):
                auto_audio_path = speak_caption(text_to_speak, tts_lang, st.session_state["audio_dir"])
            if auto_audio_path:
                st.audio(auto_audio_path, format="audio/mp3")
            st.session_state["last_auto_audio_key"] = auto_key
        except Exception:
            # If TTS fails (e.g., no internet), allow manual playback via the button below.
            pass

    if st.button("🔊 Read Caption Aloud"):
        try:
            with st.spinner("Generating voice..."):
                audio_path = speak_caption(text_to_speak, tts_lang, st.session_state["audio_dir"])
            if audio_path:
                st.audio(audio_path, format="audio/mp3")
            else:
                st.warning("No audio generated.")
        except Exception as e:
            st.error(f"Failed to generate voice: {e}")

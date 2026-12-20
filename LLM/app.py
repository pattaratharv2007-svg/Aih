import os
import streamlit as st
from PIL import Image
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load local environment variables if present
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Multimodal Inspector",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- SIDEBAR CONFIGURATION -----------------
with st.sidebar:
    st.header("⚙️ Model Settings")

    # Allow manual API key entry with environment variable fallback
    env_api_key = os.getenv("GEMINI_API_KEY", "")
    api_key_input = st.text_input(
        "Gemini API Key",
        value=env_api_key,
        type="password",
        help="Paste your Google AI Studio API key here if not set in environment.",
    )

    model_choice = st.selectbox(
        "Vision Model Engine",
        options=["gemini-3.6-flash", "gemini-3.5-flash"],
        index=0,
        help="Flash is optimized for low latency; Pro provides deeper structural reasoning.",
    )

    temperature = st.slider(
        "Temperature (Randomness)",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05,
        help="Keep ≤ 0.2 for deterministic technical analysis; higher for creative captioning.",
    )

    st.markdown("---")
    st.markdown("**Session Info**")
    st.caption("Day 3 Milestone Lab — Multimodal AI & App Development")

# ----------------- CLIENT INITIALIZATION -----------------
active_api_key = api_key_input.strip() if api_key_input else None

client = None
if active_api_key:
    client = genai.Client(api_key=active_api_key)
elif os.environ.get("GEMINI_API_KEY"):
    client = genai.Client()

# ----------------- MAIN UI WORKSPACE -----------------
st.title("👁️ Multimodal Vision & Document Inspector")
st.markdown(
    "Upload visual assets (flowcharts, schematics, UI wireframes, receipts) "
    "to perform deep visual extraction, inspection, and reasoning in real time."
)

if not client:
    st.warning(
        "⚠️ API Key not detected. Please add your key in the sidebar or set `GEMINI_API_KEY` in your terminal."
    )

col_left, col_right = st.columns([1, 1], gap="large")

# --- Column 1: Image Upload & Preview ---
with col_left:
    st.subheader("1. Target Asset")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["png", "jpg", "jpeg", "webp"],
        help="Supported formats: PNG, JPG, JPEG, WEBP",
    )

    pil_image = None
    if uploaded_file is not None:
        try:
            pil_image = Image.open(uploaded_file)

            # Optional: normalize RGBA/CMYK images to RGB
            if pil_image.mode not in ("RGB", "L"):
                pil_image = pil_image.convert("RGB")

            st.image(
                pil_image,
                caption=f"Uploaded: {uploaded_file.name} ({pil_image.size[0]}x{pil_image.size[1]} px)",
                use_container_width=True,
            )
        except Exception as img_err:
            st.error(f"Failed to process image: {img_err}")

# --- Column 2: Prompt Engineering & Response ---
with col_right:
    st.subheader("2. Operational Directive")

    # Preset task templates to accelerate live testing
    preset_choice = st.selectbox(
        "Quick Presets",
        [
            "Custom Query",
            "Technical Schematic / Circuit Audit",
            "Document & Receipt OCR / Data Extraction",
            "UI / UX Wireframe Code Generation",
            "Defect & Safety Hazard Inspection",
        ],
    )

    default_prompts = {
        "Custom Query": "Examine this image thoroughly and describe all key components and their functions.",
        "Technical Schematic / Circuit Audit": (
            "Analyze this schematic diagram:\n"
            "1. List all identified discrete components and ICs.\n"
            "2. Trace signal and power routing paths.\n"
            "3. Identify design flaws, missing pull-ups, or ground loop risks."
        ),
        "Document & Receipt OCR / Data Extraction": (
            "Extract all text and tabular information from this document:\n"
            "1. Output clean key-value pairs.\n"
            "2. Format tabular numbers into a Markdown table.\n"
            "3. Flag missing signatures or ambiguous line items."
        ),
        "UI / UX Wireframe Code Generation": (
            "Review this UI layout/wireframe:\n"
            "1. Identify all interactive widgets, forms, and navigation anchors.\n"
            "2. Provide standard Tailwind CSS or HTML structure representing this screen."
        ),
        "Defect & Safety Hazard Inspection": (
            "Inspect this visual scene for mechanical defects, wear-and-tear, or safety violations.\n"
            "Rank severity as Low, Medium, or Critical."
        ),
    }

    prompt_text = st.text_area(
        "Prompt", value=default_prompts[preset_choice], height=140
    )

    execute_button = st.button(
        "🚀 Run Multimodal Analysis", type="primary", use_container_width=True
    )

    if execute_button:
        if not client:
            st.error("Cannot proceed: Missing Gemini API Client.")
        elif pil_image is None:
            st.error("Cannot proceed: Please upload an image first.")
        elif not prompt_text.strip():
            st.error("Cannot proceed: Prompt cannot be empty.")
        else:
            st.markdown("### 📋 Analysis Output")
            output_container = st.empty()

            with st.spinner("Processing visual tokens and reasoning..."):
                try:
                    # Stream tokens directly from Gemini 3.6
                    stream_response = client.models.generate_content_stream(
                        model=model_choice,
                        contents=[pil_image, prompt_text],
                        config=types.GenerateContentConfig(temperature=temperature),
                    )

                    def token_generator():
                        for chunk in stream_response:
                            if chunk.text:
                                yield chunk.text

                    # Write stream progressively to the Streamlit UI
                    st.write_stream(token_generator)

                except Exception as e:
                    st.error(f"API Execution Error: {str(e)}")

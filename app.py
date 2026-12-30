from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Any

import joblib
import langcodes
import streamlit as st


MODEL_PATH = Path(__file__).resolve().with_name("language_detector.pkl")
SAMPLE_TEXT = "The quick brown fox jumps over the lazy dog."


def clean_text(text: str) -> str:
    """Apply the same text cleanup used when training the bundled model."""
    text = re.sub(r"http\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text.lower()).strip()


@st.cache_resource(show_spinner="Loading the language detector…")
def load_detector() -> dict[str, Any]:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. Place language_detector.pkl "
            "in the same folder as app.py."
        )

    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or not {
        "model",
        "label_encoder",
    }.issubset(bundle):
        raise ValueError("The model file does not contain the expected detector bundle.")
    return bundle


def language_name(language_code: str) -> str:
    """Return an English display name for a model's ISO language code."""
    try:
        name = langcodes.Language.get(language_code).display_name("en")
    except (ValueError, LookupError):
        return language_code
    return name if name.casefold() != language_code.casefold() else language_code


def predict_language(text: str) -> tuple[str, str]:
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("This text has no content left to analyze.")

    bundle = load_detector()
    prediction = bundle["model"].predict([cleaned])
    language_code = str(bundle["label_encoder"].inverse_transform(prediction)[0])
    return language_code, language_name(language_code)


def use_sample() -> None:
    st.session_state["text_input"] = SAMPLE_TEXT
    st.session_state["last_detection"] = None


def clear_text() -> None:
    st.session_state["text_input"] = ""
    st.session_state["last_detection"] = None


st.set_page_config(
    page_title="Lingua - Language detector",
    page_icon=":material/language:",
    layout="centered",
)

st.html("""
<div class="language-background" aria-hidden="true">
  <span class="language-word word-1">Hello</span>
  <span class="language-word word-2">Bonjour</span>
  <span class="language-word word-3">Hola</span>
  <span class="language-word word-4">Ciao</span>
  <span class="language-word word-5">नमस्ते</span>
  <span class="language-word word-6">こんにちは</span>
  <span class="language-word word-7">مرحبا</span>
  <span class="language-word word-8">Olá</span>
  <span class="language-word word-9">Привет</span>
</div>
<style>
  .language-background {
    position: fixed;
    inset: 0;
    z-index: 0;
    overflow: hidden;
    pointer-events: none;
  }

  .language-word {
    position: absolute;
    color: rgba(131, 91, 54, 0.10);
    font-family: Georgia, "Times New Roman", serif;
    font-size: clamp(1.6rem, 3vw, 3.2rem);
    font-weight: 700;
    white-space: nowrap;
    animation: language-drift 18s ease-in-out infinite alternate;
  }

  .word-1 { left: 4%; top: 18%; animation-delay: -2s; }
  .word-2 { right: 8%; top: 12%; animation-delay: -7s; }
  .word-3 { left: 12%; top: 72%; animation-delay: -10s; }
  .word-4 { right: 15%; top: 67%; animation-delay: -4s; }
  .word-5 { left: 24%; top: 43%; animation-delay: -12s; }
  .word-6 { right: 5%; top: 42%; animation-delay: -8s; }
  .word-7 { left: 3%; top: 48%; animation-delay: -14s; }
  .word-8 { right: 28%; top: 84%; animation-delay: -6s; }
  .word-9 { left: 38%; top: 8%; animation-delay: -16s; }

  @keyframes language-drift {
    0% { transform: translate3d(-8px, 8px, 0) rotate(-2deg); }
    100% { transform: translate3d(14px, -16px, 0) rotate(2deg); }
  }

  @media (prefers-reduced-motion: reduce) {
    .language-word { animation: none; }
  }
</style>
""")

st.html("""
<style>
  .st-key-hero,
  .st-key-detector_card,
  .st-key-result_card {
    position: relative;
    z-index: 1;
  }

  .st-key-detector_card,
  .st-key-result_card {
    border: 1px solid rgba(156, 121, 87, 0.22);
    background: rgba(255, 252, 246, 0.94);
    box-shadow: 0 18px 50px rgba(112, 82, 55, 0.10);
  }

  .st-key-detector_card [data-testid="stForm"] {
    border: 0;
  }
</style>
""")

with st.container(key="hero", horizontal_alignment="center"):
    st.badge("Automatic language detection", icon=":material/auto_awesome:", color="orange")
    st.title("What language is this?", icon=":material/translate:", text_alignment="center")
    st.write(
        "Paste a sentence and Lingua will identify the language."
    )

with st.container(key="detector_card", border=True, gap="medium"):
    st.subheader("Text to analyze", icon=":material/edit_note:")
    with st.container(horizontal=True, horizontal_alignment="distribute"):
        st.button(
            "Try a sample sentence",
            key="use_sample",
            icon=":material/auto_awesome:",
            on_click=use_sample,
            type="secondary",
            width="stretch",
        )
        st.button(
            "Clear",
            key="clear_text",
            icon=":material/delete:",
            on_click=clear_text,
            type="tertiary",
            width="stretch",
        )

    with st.form("language_detection_form", border=False):
        text_input = st.text_area(
            "Text to analyze",
            key="text_input",
            placeholder="Paste or type a sentence here",
            height=180,
            help="The language is detected automatically when you submit.",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button(
            "Detect language",
            type="primary",
            icon=":material/search:",
            width="stretch",
            size="large",
        )

if submitted:
    if not text_input.strip():
        st.warning("Enter some text before running the detector.")
    elif not clean_text(text_input):
        st.warning(
            "Enter text with language characters. Punctuation-only and "
            "number-only input cannot be analyzed."
        )
    else:
        try:
            code, display_name = predict_language(text_input)
        except FileNotFoundError as exc:
            st.error(str(exc), title="Model file is missing")
        except (OSError, EOFError, ImportError, AttributeError, KeyError, ValueError) as exc:
            st.error(f"The detector could not process this request: {exc}")
        else:
            st.session_state["last_detection"] = {
                "text": text_input,
                "code": code,
                "name": display_name,
            }

result = st.session_state.get("last_detection")
if result and result["text"] == text_input:
    with st.container(key="result_card", border=True, gap="small"):
        st.header("Detection result", icon=":material/check_circle:")
        st.badge("Detection complete", icon=":material/check_circle:", color="green")
        language_col, details_col = st.columns(2, border=True)
        language_col.metric(
            "Detected language",
            result["name"],
            height="stretch",
        )
        details_col.metric(
            "Words analyzed",
            len(text_input.split()),
            height="stretch",
        )
        st.caption(f"Model language code: `{result['code']}`")
        with st.expander("View analyzed text", icon=":material/article:"):
            st.text(result["text"])
"""Streamlit interface for recording and exploring audio."""

import logging
from hashlib import sha256
from pathlib import Path

import librosa.display
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import soundfile as sf
import streamlit as st

from audio_analysis import AudioAnalysis, HOP_LENGTH, analyze_audio
from midi_transcription import transcribe_to_midi


st.set_page_config(page_title="AudioViz | Explore your sound", page_icon="🎧", layout="wide")
LOGGER = logging.getLogger(__name__)


@st.cache_data(show_spinner=False, max_entries=3)
def cached_analysis(data: bytes) -> AudioAnalysis:
    return analyze_audio(data)


def show_midi_download(analysis: AudioAnalysis, data: bytes, filename: str) -> None:
    st.subheader("Audio to MIDI")
    st.caption(
        "Transcribe one melody at a time with librosa: sing, hum, or play a solo "
        "instrument. Chords and backing tracks are not supported. MIDI contains "
        "estimated notes, not the original voice or instrument sound."
    )
    source_id = f"melody:{sha256(data).hexdigest()}"
    if st.session_state.get("midi_source") != source_id:
        st.session_state["midi_source"] = source_id
        st.session_state.pop("midi_bytes", None)

    generate_column, download_column, _ = st.columns([1, 1, 4])
    if generate_column.button("Generate MIDI", type="primary"):
        st.session_state.pop("midi_bytes", None)
        try:
            with st.spinner("Transcribing notes locally... this may take a moment."):
                st.session_state["midi_bytes"] = transcribe_to_midi(
                    analysis.waveform, analysis.sample_rate
                )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            LOGGER.warning("MIDI transcription failed: %s", error, exc_info=True)
            st.error(
                "MIDI transcription failed. Try singing, humming, or playing "
                "a clearer single melody, and ensure the dependencies are installed."
            )
            st.caption(f"Details: {error}")

    if "midi_bytes" in st.session_state:
        download_column.download_button(
            "Download MIDI",
            data=st.session_state["midi_bytes"],
            file_name=f"{Path(filename).stem}.mid",
            mime="audio/midi",
        )


def show_plot(analysis: AudioAnalysis, kind: str) -> None:
    with plt.style.context("dark_background"):
        figure, axis = plt.subplots(figsize=(9, 3.5))
        figure.patch.set_facecolor("#111827")
        axis.set_facecolor("#111827")
        if kind == "waveform":
            librosa.display.waveshow(
                analysis.waveform, sr=analysis.sample_rate,
                ax=axis, color="#5eead4",
            )
            axis.set_ylabel("Amplitude")
            axis.set_xlabel("Time (s)")
        else:
            values, y_axis, cmap, label = {
                "spectrogram": (
                    analysis.spectrogram_db, "log", "magma", "dB"
                ),
                "mfcc": (analysis.mfccs, None, "coolwarm", "Coefficient value"),
                "chroma": (analysis.chromagram, "chroma", "viridis", "Intensity"),
            }[kind]
            image = librosa.display.specshow(
                values, sr=analysis.sample_rate, hop_length=HOP_LENGTH,
                x_axis="time", y_axis=y_axis, cmap=cmap, ax=axis,
            )
            figure.colorbar(image, ax=axis, label=label)
            if kind == "mfcc":
                axis.set_ylabel("MFCC index")
        axis.set_xlim(0, analysis.duration)
        figure.tight_layout()
        try:
            st.pyplot(figure, width="stretch")
        finally:
            plt.close(figure)


def main() -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #0b1020; color: #e5e7eb; }
        .block-container { max-width: 1400px; padding-top: 3rem; }
        h1, h2, h3 { letter-spacing: -0.035em; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.caption("AUDIOVIZ / THE SOUND EXPLORER")
    st.title("See what you hear.")
    st.write(
        "Record a moment or upload a track. Explore its waveform, "
        "frequency spectrum, timbre, and pitch."
    )

    source = st.radio(
        "Choose your audio source", ["Upload a file", "Record audio"],
        horizontal=True,
    )
    if source == "Upload a file":
        audio = st.file_uploader(
            "Drop an MP3 or browse your files",
            type=["mp3", "wav", "flac", "ogg"],
            help="MP3, WAV, FLAC, and OGG are supported.",
        )
    else:
        audio = st.audio_input("Record with your microphone")
        st.caption("Allow microphone access when your browser asks.")

    if audio is None:
        st.session_state.pop("midi_source", None)
        st.session_state.pop("midi_bytes", None)
        st.info("Upload a file or record audio to reveal the four visualizations.")
        return

    data = audio.getvalue()
    if st.session_state.get("midi_source") != f"melody:{sha256(data).hexdigest()}":
        st.session_state.pop("midi_bytes", None)
    try:
        with st.spinner("Listening closely... analyzing your audio."):
            analysis = cached_analysis(data)
    except (sf.LibsndfileError, ValueError, EOFError) as error:
        LOGGER.warning("Audio analysis failed: %s", error, exc_info=True)
        st.error(
            "We couldn't analyze this audio. Try a valid MP3, WAV, FLAC, "
            "or OGG file, or make a new recording."
        )
        st.caption(f"Details: {error}")
        return

    panels = [
        ("Waveform", "Amplitude over time: spot beats, pauses, and dynamics.", "waveform"),
        ("Spectrogram", "STFT magnitude in dB relative to the peak, on a log-frequency axis.", "spectrogram"),
        ("MFCCs", "20 mel-frequency cepstral coefficients describing timbre and texture.", "mfcc"),
        ("Chromagram", "Energy across the 12 pitch classes, independent of octave.", "chroma"),
    ]
    for title, description, kind in panels:
        st.subheader(title)
        st.caption(description)
        show_plot(analysis, kind)

    show_midi_download(analysis, data, audio.name)

    st.caption(
        "Powered by librosa. Audio is processed on the Streamlit server, "
        "not sent to an external analysis service. A small in-memory cache "
        "avoids reprocessing. MIDI transcription also runs in memory, "
        "without saving your recording to disk."
    )


if __name__ == "__main__":
    main()

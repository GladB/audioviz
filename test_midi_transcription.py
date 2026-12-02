from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pretty_midi
from streamlit.testing.v1 import AppTest

from audio_analysis import SAMPLE_RATE
from midi_transcription import transcribe_to_midi
from test_audio_analysis import encode


class MidiTranscriptionTests(unittest.TestCase):
    def test_melody_preserves_pitches_rests_and_nonoverlapping_timing(self) -> None:
        time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        pieces = [np.zeros(SAMPLE_RATE // 4)]
        for pitch in (60, 64, 64, 67):
            envelope = np.minimum(time / 0.02, 1) * np.minimum((1 - time) / 0.02, 1)
            pieces.append(
                0.4 * np.sin(2 * np.pi * pretty_midi.note_number_to_hz(pitch) * time)
                * envelope
            )
            pieces.append(np.zeros(SAMPLE_RATE // 4))
        waveform = np.concatenate(pieces).astype(np.float32)
        result = transcribe_to_midi(waveform, SAMPLE_RATE)
        midi = pretty_midi.PrettyMIDI(BytesIO(result))
        notes = [note for instrument in midi.instruments for note in instrument.notes]
        self.assertEqual([note.pitch for note in notes], [60, 64, 64, 67])
        for index, note in enumerate(notes):
            expected_start = 0.25 + 1.25 * index
            self.assertAlmostEqual(note.start, expected_start, delta=0.1)
            self.assertAlmostEqual(note.end, expected_start + 1, delta=0.1)
        self.assertTrue(
            all(left.end < right.start for left, right in zip(notes, notes[1:]))
        )
        self.assertLessEqual(notes[-1].end, len(waveform) / SAMPLE_RATE + 0.003)
        self.assertTrue(all(0 < note.velocity <= 127 for note in notes))

    def test_voice_like_harmonics_and_vibrato_produce_one_note(self) -> None:
        time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        frequencies = 440 * 2 ** (0.2 * np.sin(2 * np.pi * 5 * time) / 12)
        phase = 2 * np.pi * np.cumsum(frequencies) / SAMPLE_RATE
        waveform = sum(np.sin(harmonic * phase) / harmonic for harmonic in (1, 2, 3))
        waveform *= 0.3 * np.minimum(time / 0.02, 1)
        midi = pretty_midi.PrettyMIDI(
            BytesIO(transcribe_to_midi(waveform.astype(np.float32), SAMPLE_RATE))
        )
        notes = midi.instruments[0].notes
        self.assertEqual([note.pitch for note in notes], [69])
        self.assertGreater(notes[0].end - notes[0].start, 0.8)

    def test_silence_does_not_offer_empty_midi(self) -> None:
        with self.assertRaisesRegex(ValueError, "No musical notes"):
            transcribe_to_midi(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE)

    def test_short_pitched_clip_does_not_create_padded_notes(self) -> None:
        time = np.arange(100) / SAMPLE_RATE
        waveform = (0.4 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "No musical notes"):
            transcribe_to_midi(waveform, SAMPLE_RATE)

    def test_invalid_audio_is_rejected(self) -> None:
        for waveform in (
            np.array([], dtype=np.float32),
            np.array([np.nan], dtype=np.float32),
            np.zeros((2, 100), dtype=np.float32),
        ):
            with self.subTest(shape=waveform.shape):
                with self.assertRaisesRegex(ValueError, "finite, nonempty mono audio"):
                    transcribe_to_midi(waveform, SAMPLE_RATE)


MIDI_PANEL = """
import streamlit as st
from app import show_midi_download
from audio_analysis import analyze_audio
data = st.session_state["test_audio"]
show_midi_download(analyze_audio(data), data, "my-recording.wav")
"""


class MidiPanelTests(unittest.TestCase):
    def test_uploaded_audio_shows_plots_without_playback_or_metrics(self) -> None:
        audio = Mock()
        audio.name = "recording.wav"
        audio.getvalue.return_value = encode(np.zeros(SAMPLE_RATE), SAMPLE_RATE)
        with patch("streamlit.file_uploader", return_value=audio):
            app = AppTest.from_file("app.py", default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertEqual(
            [header.value for header in app.subheader],
            ["Waveform", "Spectrogram", "MFCCs", "Chromagram", "Audio to MIDI"],
        )
        self.assertEqual(len(app.get("audio")), 0)
        self.assertEqual(len(app.metric), 0)
        self.assertEqual(len(app.get("image")), 4)
        for column in app.get("column"):
            self.assertEqual(len(column.get("image")), 0)

    def test_generation_is_on_demand_and_new_audio_clears_download(self) -> None:
        app = AppTest.from_string(MIDI_PANEL, default_timeout=60)
        app.session_state["test_audio"] = encode(np.zeros(2205), SAMPLE_RATE)
        with patch("app.transcribe_to_midi", return_value=b"test-midi") as transcribe:
            app.run()
            transcribe.assert_not_called()
            app.button[0].click().run()
            transcribe.assert_called_once()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["midi_bytes"], b"test-midi")
            self.assertEqual(len(app.get("download_button")), 1)
            columns = app.get("column")
            self.assertEqual(columns[0].button[0].label, "Generate MIDI")
            self.assertEqual(
                columns[1].get("download_button")[0].label, "Download MIDI"
            )
            app.session_state["test_audio"] = encode(np.zeros(4410), SAMPLE_RATE)
            app.run()
            self.assertFalse(app.exception)
            self.assertNotIn("midi_bytes", app.session_state)
            self.assertEqual(len(app.get("download_button")), 0)
            transcribe.assert_called_once()

    def test_failure_is_visible_without_download(self) -> None:
        app = AppTest.from_string(MIDI_PANEL, default_timeout=60)
        app.session_state["test_audio"] = encode(np.zeros(2205), SAMPLE_RATE)
        with patch("app.transcribe_to_midi", side_effect=ValueError("No musical notes")):
            app.run()
            with self.assertLogs("app", level="WARNING"):
                app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertIn("MIDI transcription failed", app.error[0].value)
        self.assertNotIn("midi_bytes", app.session_state)
        self.assertEqual(len(app.get("download_button")), 0)


if __name__ == "__main__":
    unittest.main()

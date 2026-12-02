from io import BytesIO
import unittest

import numpy as np
import soundfile as sf

from audio_analysis import SAMPLE_RATE, analyze_audio


def encode(samples: np.ndarray, sample_rate: int, format: str = "WAV") -> bytes:
    buffer = BytesIO()
    sf.write(buffer, samples, sample_rate, format=format)
    return buffer.getvalue()


class AudioAnalysisTests(unittest.TestCase):
    def test_stereo_resampling_and_features(self) -> None:
        sample_rate = 44100
        time = np.arange(sample_rate) / sample_rate
        tone = 0.5 * np.sin(2 * np.pi * 440 * time)
        result = analyze_audio(encode(np.column_stack((tone, tone)), sample_rate))
        self.assertEqual(result.sample_rate, SAMPLE_RATE)
        self.assertEqual(result.waveform.shape, (SAMPLE_RATE,))
        self.assertAlmostEqual(result.duration, 1.0)
        self.assertEqual(result.spectrogram_db.shape[0], 1025)
        self.assertEqual(result.mfccs.shape[0], 20)
        self.assertEqual(result.chromagram.shape[0], 12)
        self.assertEqual(
            result.mfccs.shape[1], result.chromagram.shape[1]
        )
        self.assertEqual(int(result.chromagram.mean(axis=1).argmax()), 9)  # A
        self.assertAlmostEqual(float(result.spectrogram_db.max()), 0.0, places=4)

    def test_mp3_decoding(self) -> None:
        time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        tone = 0.5 * np.sin(2 * np.pi * 440 * time)
        result = analyze_audio(encode(tone, SAMPLE_RATE, "MP3"))
        self.assertAlmostEqual(result.duration, 1.0, delta=0.1)
        self.assertEqual(int(result.chromagram.mean(axis=1).argmax()), 9)

    def test_short_silence_has_finite_features_and_original_duration(self) -> None:
        result = analyze_audio(encode(np.zeros(100), SAMPLE_RATE))
        self.assertEqual(len(result.waveform), 100)
        self.assertAlmostEqual(result.duration, 100 / SAMPLE_RATE)
        for feature in (
            result.spectrogram_db, result.mfccs, result.chromagram
        ):
            self.assertTrue(np.isfinite(feature).all())

    def test_empty_and_invalid_files_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            analyze_audio(encode(np.array([]), SAMPLE_RATE))
        with self.assertRaises(sf.LibsndfileError):
            analyze_audio(b"not an audio file")


if __name__ == "__main__":
    unittest.main()

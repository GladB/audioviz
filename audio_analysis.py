"""Decode audio and compute the features displayed by AudioViz."""

from dataclasses import dataclass
from io import BytesIO

import librosa
import numpy as np
import numpy.typing as npt
import soundfile as sf


SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_FFT = 2048
FloatArray = npt.NDArray[np.float32]


@dataclass(frozen=True)
class AudioAnalysis:
    waveform: FloatArray
    sample_rate: int
    spectrogram_db: FloatArray
    mfccs: FloatArray
    chromagram: FloatArray

    @property
    def duration(self) -> float:
        return len(self.waveform) / self.sample_rate


def analyze_audio(data: bytes) -> AudioAnalysis:
    """Analyze an encoded recording, MP3, or other libsndfile-supported file."""
    samples, sample_rate = sf.read(
        BytesIO(data), dtype="float32", always_2d=True
    )
    if samples.size == 0:
        raise ValueError("The audio file is empty. Please choose another recording.")
    if not np.isfinite(samples).all():
        raise ValueError("The audio contains invalid samples. Please use another file.")

    waveform = librosa.to_mono(samples.T)
    if sample_rate != SAMPLE_RATE:
        waveform = librosa.resample(
            waveform, orig_sr=sample_rate, target_sr=SAMPLE_RATE
        )

    # Pad only the feature input so very short clips still have a full FFT window.
    feature_audio = librosa.util.fix_length(
        waveform, size=max(N_FFT, len(waveform))
    )
    magnitude = np.abs(
        librosa.stft(feature_audio, n_fft=N_FFT, hop_length=HOP_LENGTH)
    )
    power = magnitude**2
    mel_power = librosa.feature.melspectrogram(
        S=power, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH
    )
    return AudioAnalysis(
        waveform=waveform,
        sample_rate=SAMPLE_RATE,
        spectrogram_db=librosa.amplitude_to_db(magnitude, ref=np.max),
        mfccs=librosa.feature.mfcc(
            S=librosa.power_to_db(mel_power), sr=SAMPLE_RATE, n_mfcc=20
        ),
        chromagram=librosa.feature.chroma_stft(
            S=power, sr=SAMPLE_RATE, n_fft=N_FFT,
            hop_length=HOP_LENGTH, tuning=0.0,
        ),
    )

"""Local single-melody audio-to-MIDI transcription using librosa pYIN."""

from io import BytesIO

import librosa
import numpy as np
import pretty_midi

from audio_analysis import FloatArray, HOP_LENGTH, N_FFT


def transcribe_to_midi(waveform: FloatArray, sample_rate: int) -> bytes:
    """Track one pitch at a time and export notes lasting at least 80 ms."""
    if (
        waveform.ndim != 1
        or waveform.size == 0
        or not np.isfinite(waveform).all()
        or sample_rate <= 0
    ):
        raise ValueError("MIDI transcription requires finite, nonempty mono audio.")

    no_notes = (
        "No musical notes were detected. Try singing, humming, or playing "
        "one clear melody with less background noise."
    )
    if np.max(np.abs(waveform)) < 1e-5:
        raise ValueError(no_notes)

    duration = len(waveform) / sample_rate
    feature_audio = librosa.util.fix_length(
        waveform, size=max(N_FFT, len(waveform))
    )
    frequencies, voiced, _ = librosa.pyin(
        feature_audio,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=min(float(librosa.note_to_hz("C7")), sample_rate / 2 * 0.99),
        sr=sample_rate,
        frame_length=N_FFT,
        hop_length=HOP_LENGTH,
    )
    rms = librosa.feature.rms(
        y=feature_audio, frame_length=N_FFT, hop_length=HOP_LENGTH
    )[0]
    valid = voiced & np.isfinite(frequencies) & (
        rms >= max(1e-5, float(rms.max()) * 0.03)
    )
    pitches = np.full(frequencies.shape, -1, dtype=np.int32)
    pitches[valid] = np.rint(librosa.hz_to_midi(frequencies[valid])).astype(np.int32)

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0, name="Melody")
    boundaries = np.flatnonzero(np.diff(pitches, prepend=-2, append=-2))
    for start_frame, end_frame in zip(boundaries[:-1], boundaries[1:]):
        pitch = int(pitches[start_frame])
        start = start_frame * HOP_LENGTH / sample_rate
        end = min(end_frame * HOP_LENGTH / sample_rate, duration)
        if pitch < 0 or end - start < 0.08:
            continue
        instrument.notes.append(
            pretty_midi.Note(velocity=100, pitch=pitch, start=start, end=end)
        )

    if not instrument.notes:
        raise ValueError(no_notes)
    midi.instruments.append(instrument)
    output = BytesIO()
    midi.write(output)
    return output.getvalue()

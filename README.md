# AudioViz

A Python app built with Streamlit and librosa. Upload an MP3 (also WAV,
FLAC, or OGG) or record with your microphone and explore:

- **Waveform**: amplitude over time.
- **Spectrogram**: short-time Fourier transform magnitude in decibels.
- **MFCCs**: 20 mel-frequency cepstral coefficients.
- **Chromagram**: energy across the 12 pitch classes.
- **MIDI download**: local single-melody / voice transcription with librosa.

## Run locally

Use Python 3.11 or 3.12 for the scientific-audio dependencies.

```bash
cd audioviz
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Or, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.11
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open http://localhost:8501. Select **Upload a file** or **Record audio**.
Microphone recording requires browser permission and localhost or HTTPS.
The first analysis may take longer while librosa initializes.

Analysis mixes channels to mono and resamples to 22,050 Hz, with a
2,048-sample FFT and a 512-sample hop. Audio is processed on the app server,
with up to three analysis
results cached in memory; the app does not persist uploads.
Streamlit's default upload limit applies. Long recordings need more
processing time and memory.

The SoundFile wheels include libsndfile with MP3 support on common platforms.
If installing from source, ensure your system libsndfile supports MP3.

## Download MIDI

After uploading or recording audio, click **Generate MIDI**, then **Download MIDI**.
The same feature works with both input sources. Changing the audio clears the
previous download so it cannot be confused with the new recording.

Librosa's pYIN algorithm tracks one fundamental frequency at a time, locally
and in memory. No additional transcription model, temporary audio file, or
external service is needed. The MIDI result is kept in the current Streamlit session.

Sing, hum, or play a solo instrument without accompaniment. This is approximate
monophonic transcription: chords, multiple voices, and backing tracks are not
supported. Ordinary speech and percussion do not reliably produce musical notes.
Pitches between C2 and C7 are rounded to the nearest MIDI semitone, with silence
and unvoiced frames treated as rests. Notes shorter than 80 ms are discarded.
Output notes use a piano instrument and fixed velocity; MIDI does not reproduce
the original voice, timbre, or vibrato. If no notes are detected, the app shows
a message instead of providing an empty download. Long recordings take longer
to convert.

## Tests

```bash
.venv/bin/python -m unittest -v
```

# Historical Speech Audio Preprocessing

A Python mini-project that prepares historical recordings of Mustafa Kemal Atatürk's speeches for audio analysis. It works with WAV inputs, generates shorter clips and exports processed audio, plots and CSV summaries.

## Run the pipeline

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 preprocess_audio.py --data-dir dataset --create-dataset --clip-duration 45 --clips-per-file 3
```

The example requests up to three 45-second clips per input recording.

| Path | What's inside |
| --- | --- |
| [`dataset/`](dataset/) | Source WAV recordings |
| [`preprocess_audio.py`](preprocess_audio.py) | Preprocessing and visualization pipeline |
| [`outputs/`](outputs/) | Generated clips, processed audio, plots and CSV summaries |
| [`mini_project.md`](mini_project.md) | Project description and poster material |

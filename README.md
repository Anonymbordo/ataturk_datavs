# ataturk_datavs

Audio data preprocessing mini project based on Mustafa Kemal Ataturk speech recordings.

## Contents

- `dataset/`: raw WAV speech recordings
- `preprocess_audio.py`: preprocessing and visualization pipeline
- `outputs/`: generated dataset clips, processed audio, plots, and CSV summaries
- `mini_project.md`: academic project and poster content

## Run

```bash
pip install -r requirements.txt
python3 preprocess_audio.py --data-dir dataset --create-dataset --clip-duration 45 --clips-per-file 3
```

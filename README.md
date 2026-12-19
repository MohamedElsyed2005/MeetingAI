# MeetingAI

MeetingAI is an end-to-end speech recognition and meeting analysis application developed for the Speech Recognition course at Alexandria National University.

It converts meeting audio into a timestamped, searchable, speaker-labelled transcript. The application combines:

1. Adaptive voice activity detection (VAD)
2. Whisper automatic speech recognition
3. ECAPA-TDNN speaker embeddings
4. K-means speaker clustering
5. Text-to-speaker alignment
6. A Gradio web interface

The result can be downloaded as TXT or JSON.

## Features

- Upload WAV or MP3 audio, or record directly in the browser
- Use baseline, AMI fine-tuned, or multilingual Whisper
- Select 2-4 expected speakers
- Adjust VAD sensitivity and speech interval settings
- Search the transcript and filter matching utterances
- View the waveform, spectrogram, and MFCC plots
- Export timestamps, speaker labels, text, and language data
- Train or evaluate Whisper locally or in Kaggle
- Run the non-neural components and unit tests without downloading ASR models

## Processing Pipeline

```text
Audio file
  -> decode to mono 16 kHz
  -> peak normalisation
  -> voice activity detection
  -> chunks of at most 30 seconds
  -> Whisper transcription
  -> ECAPA-TDNN speaker embeddings
  -> K-means clustering
  -> text/speaker alignment
  -> TXT and JSON export
```

Available models:

| Option | Model | Purpose |
|---|---|---|
| Baseline | `openai/whisper-small.en` | English ASR baseline |
| Fine-tuned | Local AMI checkpoint | English ASR fine-tuned on AMI |
| Multilingual | `openai/whisper-small` | Automatic per-chunk language detection and transcription |

The ECAPA-TDNN speaker model is `speechbrain/spkrec-ecapa-voxceleb`. It is loaded lazily and cached during a run.

## Project Structure

```text
meetingai/
  audio.py          Audio decoding, normalisation, and plots
  vad.py            Voice activity detection and chunking
  asr.py            Whisper transcription wrapper
  diarization.py    ECAPA-TDNN embeddings and speaker clustering
  align.py          Alignment of text chunks to speaker turns
  pipeline.py       End-to-end meeting pipeline
  gui.py            Gradio interface
  data.py           AMI dataset and training utilities
  evaluation.py     Clip-level and meeting-level evaluation
  metrics.py        WER and diarization metrics
  export.py         TXT and JSON export
  text_norm.py      ASR reference/hypothesis normalisation
  textproc.py       Repetition and chunk-boundary cleanup
scripts/
  check_dataset.py  Validate the prepared AMI dataset
  train_whisper.py  Fine-tune Whisper
  evaluate.py       Evaluate baseline and fine-tuned models
  make_report.py    Generate a Markdown report from evaluation JSON
tests/              Synthetic/unit/integration tests
run_gui.py          Local GUI entry point
requirements.txt    Runtime and training dependencies
requirements-dev.txt Development/test dependencies
```

## Requirements

### Recommended local setup

- Windows 10/11 or Linux
- Python 3.10-3.12 (Python 3.12 is used in the provided environment)
- NVIDIA GPU for practical inference and fine-tuning
- NVIDIA driver compatible with the selected PyTorch CUDA build
- Internet access for the first download of Hugging Face and SpeechBrain models
- FFmpeg or a compatible audio decoder for MP3 and some WAV formats

CPU inference is supported, but slower than GPU inference. A fine-tuned checkpoint is optional; baseline and multilingual models do not require it.

## Local Installation

The following commands use Windows PowerShell. WSL users can use the equivalent `python3`, virtual-environment, and `apt` commands.

### 1. Clone and enter the repository

```powershell
git clone https://github.com/MohamedElsyed2005/MeetingAI.git
cd MeetingAI
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If script execution is disabled:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install PyTorch and audio dependencies

Install the PyTorch build matching the machine first. For an NVIDIA GPU with CUDA 12.1:

```powershell
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only:

```powershell
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
```

Then install the project dependencies:

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

On WSL:

```bash
sudo apt update
sudo apt install -y ffmpeg python3-venv
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

Verify PyTorch:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

On a GPU build, `CUDA available:` should be `True`.

## Fine-Tune Locally

The local workflow is the recommended place to start. You need a prepared AMI dataset available on your computer; it is not included in this repository. Point `--root` to the directory containing `train.csv`, `val.csv`, `test.csv`, and the dataset's WAV files. The training script uses the train and validation splits; it does not read the test split.

First verify that Python sees the GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

### 1. Check the dataset

```powershell
python scripts/check_dataset.py --root "D:\datasets\ami-dataset-prepared"
```

The checker validates the prepared splits, audio clips, references, and meeting WAVs. Resolve any `FAIL` results before training.

### 2. Run a short smoke test

This checks that the dataset, model download, and training loop work before a longer run:

```powershell
python scripts/train_whisper.py `
  --root "D:\datasets\ami-dataset-prepared" `
  --out checkpoints/whisper-small-en-ami-smoke `
  --smoke
```

The first run downloads the base model `openai/whisper-small.en`; internet access and several gigabytes of free disk space are needed.

### 3. Choose a training mode

**LoRA (recommended for a 4 GB GPU):**

```powershell
python scripts/train_whisper.py `
  --root "D:\datasets\ami-dataset-prepared" `
  --out checkpoints/whisper-small-en-ami `
  --lora
```

LoRA defaults to rank 32, alpha 64, learning rate `1e-3`, batch size 4, gradient accumulation 4, and evaluation batch size 8. If GPU memory is still insufficient, reduce the batch sizes:

```powershell
python scripts/train_whisper.py `
  --root "D:\datasets\ami-dataset-prepared" `
  --out checkpoints/whisper-small-en-ami `
  --lora `
  --batch 2 `
  --grad-accum 8 `
  --eval-batch 4
```

**Full fine-tuning (requires a higher-memory GPU):**

```powershell
python scripts/train_whisper.py `
  --root "D:\datasets\ami-dataset-prepared" `
  --out checkpoints/whisper-small-en-ami
```

Full fine-tuning defaults to 3 epochs, learning rate `1e-5`, and batch size 16. Training selects the best checkpoint using validation WER.

Training saves the model to `<out>\best`, along with `training_summary.json`. LoRA training also saves the adapter to `<out>\lora_adapter`; the `best` model is merged and can be loaded by the application. To resume an interrupted run, pass `--resume` with the same output directory.

### 4. Use the resulting checkpoint

The default output location is already used by the app. Launch it with:

```powershell
python run_gui.py
```

Or point the app to a different checkpoint:

```powershell
$env:MEETINGAI_FT_PATH = "C:\path\to\whisper-small-en-ami\best"
python run_gui.py
```

### 5. Evaluate locally (optional)

The prepared dataset must also include the test references and full meeting recordings:

```powershell
python scripts/evaluate.py `
  --root "D:\datasets\ami-dataset-prepared" `
  --finetuned checkpoints/whisper-small-en-ami/best `
  --out results/local

python scripts/make_report.py results/local/summary.json
```

## Run the GUI

```powershell
python run_gui.py
```

Open <http://127.0.0.1:7860>.

Choose an audio file or microphone recording, select a model and expected speaker count, then press **Transcribe**.

Additional launch options:

```powershell
python run_gui.py --port 7861
python run_gui.py --share
python run_gui.py --help
```

### Run a fine-tuned checkpoint

Place a Hugging Face-style checkpoint under:

```text
checkpoints/whisper-small-en-ami/best/
```

The directory must contain files such as `config.json`, model weights, and processor configuration.

Alternatively, set the checkpoint path:

**PowerShell**

```powershell
$env:MEETINGAI_FT_PATH = "C:\path\to\whisper-small-en-ami-best"
python run_gui.py
```

**Linux/macOS/WSL**

```bash
export MEETINGAI_FT_PATH=/path/to/whisper-small-en-ami-best
python run_gui.py
```

The fine-tuned option is unavailable if the configured directory does not exist.

## Run the Tests

The test suite uses synthetic audio and fake models for paths that do not require external downloads.

```powershell
python -m pytest tests -q
```

If model or dataset tests need an external dependency, check the relevant skip or failure message before changing model or test configuration.

## Kaggle Training and Evaluation (Alternative)

The training workflow uses a prepared AMI dataset with `train.csv`, `val.csv`, `test.csv`, clip WAV files, and test meeting WAV files.

Recommended Kaggle settings:

- GPU: T4 or P100
- Internet: On
- Input dataset: `moatazahmedsamir/ami-dataset-prepared`

### 1. Upload the project

Create a Kaggle dataset containing this repository, then add it to the notebook. From the project directory:

```powershell
Compress-Archive -Path meetingai, scripts, tests, run_gui.py, requirements.txt, requirements-dev.txt -DestinationPath meetingai.zip
```

In Kaggle, copy the code to the working directory:

```python
import glob
import os
import shutil

src = os.path.dirname(os.path.dirname(
    glob.glob("/kaggle/input/**/scripts/train_whisper.py", recursive=True)[0]
))
shutil.copytree(src, "/kaggle/working/meetingai", dirs_exist_ok=True)
os.chdir("/kaggle/working/meetingai")
```

### 2. Install dependencies

```python
!pip install -q -r requirements.txt -r requirements-dev.txt
```

### 3. Validate the dataset

```python
!python scripts/check_dataset.py --root /kaggle/input/ami-dataset-prepared
```

Every required check should report `PASS`.

### 4. Run a smoke test

```python
!python scripts/train_whisper.py \
  --root /kaggle/input/ami-dataset-prepared \
  --out /kaggle/working/smoke \
  --smoke

!python scripts/evaluate.py \
  --root /kaggle/input/ami-dataset-prepared \
  --finetuned /kaggle/working/smoke/best \
  --out /kaggle/working/smoke-results \
  --limit-clips 20 \
  --limit-meetings 1
```

### 5. Fine-tune full Whisper

```python
!python scripts/train_whisper.py \
  --root /kaggle/input/ami-dataset-prepared \
  --out /kaggle/working/whisper-small-en-ami
```

This stores the best checkpoint in `best/` and a training summary in `training_summary.json`.

### 6. Evaluate the baseline and fine-tuned models

```python
!python scripts/evaluate.py \
  --root /kaggle/input/ami-dataset-prepared \
  --finetuned /kaggle/working/whisper-small-en-ami/best \
  --out /kaggle/working/results

!python scripts/make_report.py /kaggle/working/results/summary.json
```

The evaluation includes clip-level WER, meeting-level WER, and diarization metrics where the prepared references are available.

### 7. Download model and results

```python
import shutil

shutil.make_archive(
    "/kaggle/working/whisper-small-en-ami-best",
    "zip",
    "/kaggle/working/whisper-small-en-ami/best",
)
shutil.make_archive(
    "/kaggle/working/results",
    "zip",
    "/kaggle/working/results",
)
shutil.copy(
    "/kaggle/working/whisper-small-en-ami/training_summary.json",
    "/kaggle/working/",
)
```

Download `whisper-small-en-ami-best.zip`, `results.zip`, and `training_summary.json`.

## Evaluation Commands

Check one or more dataset splits:

```powershell
python scripts/check_dataset.py --root data/ami_prepared
```

Evaluate the baseline only:

```powershell
python scripts/evaluate.py --root data/ami_prepared --out results/baseline
```

Compare baseline with a fine-tuned model:

```powershell
python scripts/evaluate.py `
  --root data/ami_prepared `
  --finetuned checkpoints/whisper-small-en-ami/best `
  --out results/comparison
```

Create a Markdown report:

```powershell
python scripts/make_report.py results/comparison/summary.json
```

## Limitations

- The system assigns one speaker label to a segment even when speech overlaps.
- Training clips exclude overlapping AMI segments.
- Speaker names are generic labels such as `SPEAKER_1`; the system does not recognise identities.
- Speaker separation depends on recording length and signal quality.
- VAD parameters are fixed by default and may be adjusted in the GUI.
- The multilingual bonus uses per-chunk language detection; a mixed-language meeting does not require manual language selection.
- Whisper, ECAPA-TDNN, and Hugging Face checkpoints require downloads unless already cached.
- CPU inference and fine-tuning are significantly slower.

## Troubleshooting

### `Fine-tuned checkpoint not found`

Set `MEETINGAI_FT_PATH` to the extracted checkpoint directory or place the checkpoint in `checkpoints/whisper-small-en-ami/best/`.

### `CUDA available: False`

Check the NVIDIA driver and install a matching PyTorch CUDA build. A CPU build can still run the application.

### `Could not decode` or MP3 errors

Install FFmpeg and verify that the file is a valid audio recording.

### Hugging Face or SpeechBrain download failures

Check internet access, proxy settings, and available disk space. Model caches are reused after the first successful download.

### Out of memory

Try CPU mode, use a smaller effective batch size, choose fewer speakers, or use LoRA training instead of full fine-tuning.

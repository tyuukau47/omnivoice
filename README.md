# OmniVoice Helpers

Small helper scripts and manifests for generating Vietnamese call-center style
samples with `kjanh/KhanhTTS-OmniVoice`.

## Setup

The scripts expect:

- Python with `torch`, `soundfile`, and the `omnivoice` package available
- local reference WAVs at the absolute paths listed in the reference manifests
- a GPU device for practical generation speed, typically `cuda:0`

Run commands from the repo root:

```bash
cd /home/tyuukau/work/exp/tts/models/omnivoice
```

## Layout

- `scripts/`: generation scripts
- `manifests/`: text/reference manifests used by the scripts
- `refs/reference_clips.json`: metadata for local reference clips

Local runtime artifacts are intentionally not tracked:

- `.venv/`
- `logs/`
- `outputs/`
- `refs/*.wav`

## Scripts

- `scripts/generate_call_center_samples.py`
  Generates a fixed JSONL prompt set into an output directory and writes
  `metadata.jsonl`.
- `scripts/generate_from_call_center_manifest.py`
  Generates audio from a CSV manifest and writes an output manifest plus
  per-request results metadata.

## Sample Commands

Generate the bundled 30-item JSONL prompt set with the 5-reference manifest:

```bash
python3 scripts/generate_call_center_samples.py \
  --refs manifests/reference_clips.json \
  --texts manifests/call_center_vietnamese_30.jsonl \
  --out-dir outputs/call_center_vietnamese_khanhtts_omnivoice \
  --device-map cuda:0
```

Generate the Hannibal prompt set with the single-reference manifest:

```bash
python3 scripts/generate_call_center_samples.py \
  --refs manifests/hannibal.json \
  --texts manifests/call_center_vietnamese_30.jsonl \
  --out-dir outputs/hannibal_khanhtts_omnivoice_30 \
  --device-map cuda:0
```

Generate from a CSV manifest and preserve the CSV structure in the output:

```bash
python3 scripts/generate_from_call_center_manifest.py \
  --refs manifests/reference_clips.json \
  --manifest manifests/call_center_vietnamese_quynhanh_refs5.csv \
  --out-dir outputs/quynhanh_khanhtts_omnivoice_manifest \
  --device-map cuda:0
```

## Outputs

`generate_call_center_samples.py` writes:

- one WAV per prompt in the chosen output directory
- `metadata.jsonl` with `id`, `audio_path`, `text`, model name, reference info,
  and generation settings

`generate_from_call_center_manifest.py` writes:

- one WAV per CSV row
- `manifest.csv` with updated `source_audio`, `sample_rate`, and `duration_sec`
- `results.jsonl` with per-request timing and reference metadata
- `selection_summary.txt` with aggregate counts and average duration/RTF

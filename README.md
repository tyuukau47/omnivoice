# OmniVoice Helpers

Small helper scripts and manifests for generating Vietnamese call-center style
samples with `kjanh/KhanhTTS-OmniVoice`.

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

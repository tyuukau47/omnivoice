#!/usr/bin/env python3
import argparse
import csv
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from omnivoice import OmniVoice, OmniVoiceGenerationConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kjanh/KhanhTTS-OmniVoice")
    parser.add_argument("--refs", default="manifests/reference_clips.json")
    parser.add_argument(
        "--manifest",
        default="/home/tyuukau/samples/tts/call_center_vietnamese/quynhanh-vieneu-v3-mergedcut-step1500-30/manifest.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="/home/tyuukau/samples/tts/call_center_vietnamese/quynhanh-khanhtts-omnivoice-30",
    )
    parser.add_argument("--num-step", type=int, default=16)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--device-map", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    refs = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with Path(args.manifest).open("r", encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))

    dtype = torch.float16 if args.device_map.startswith("cuda") else torch.float32
    print(f"Loading {args.model} on {args.device_map} with {dtype} ...")
    model = OmniVoice.from_pretrained(args.model, device_map=args.device_map, dtype=dtype)

    print(f"Creating {len(refs)} cached voice prompts ...")
    prompts = []
    for ref in refs:
        prompt = model.create_voice_clone_prompt(ref_audio=ref["audio_path"], ref_text=ref["text"])
        prompts.append((ref, prompt))
        print(f"  {ref['id']}: {ref['duration']:.2f}s")

    generation_config = OmniVoiceGenerationConfig(num_step=args.num_step, guidance_scale=args.guidance_scale)

    manifest_path = out_dir / "manifest.csv"
    results_path = out_dir / "results.jsonl"
    summary_path = out_dir / "selection_summary.txt"

    with manifest_path.open("w", encoding="utf-8", newline="") as mf, results_path.open("w", encoding="utf-8") as rf:
        fieldnames = list(source_rows[0].keys())
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        writer.writeheader()

        rf.write(
            json.dumps(
                {
                    "event": "start",
                    "model": args.model,
                    "source_manifest": args.manifest,
                    "output_dir": str(out_dir.resolve()),
                    "sample_rate": 24000,
                    "num_step": args.num_step,
                    "guidance_scale": args.guidance_scale,
                    "reference_count": len(refs),
                },
                ensure_ascii=False,
            )
            + "\n"
        )

        durations = []
        rtfs = []
        for idx, row in enumerate(source_rows):
            ref, prompt = prompts[idx % len(prompts)]
            out_wav = out_dir / row["filename"]
            text = row["text"]
            print(f"[{idx + 1:02d}/{len(source_rows):02d}] {row['prompt_id']} -> {row['filename']}")

            start = time.perf_counter()
            audio = model.generate(
                text=text,
                language="vietnamese",
                voice_clone_prompt=prompt,
                generation_config=generation_config,
            )[0]
            elapsed = time.perf_counter() - start
            sf.write(out_wav, audio, 24000)

            info = sf.info(out_wav)
            duration = info.frames / info.samplerate
            rtf = elapsed / duration if duration else 0.0
            durations.append(duration)
            rtfs.append(rtf)

            new_row = dict(row)
            new_row["source_audio"] = str(out_wav.resolve())
            new_row["sample_rate"] = "24000"
            new_row["duration_sec"] = f"{duration:.3f}"
            writer.writerow(new_row)

            rf.write(
                json.dumps(
                    {
                        "event": "result",
                        "request_id": row["prompt_id"],
                        "bucket": row["bucket"],
                        "model": args.model,
                        "output_path": str(out_wav.resolve()),
                        "text": text,
                        "sample_rate": 24000,
                        "audio_duration_sec": duration,
                        "synthesis_time_sec": elapsed,
                        "rtf": rtf,
                        "num_step": args.num_step,
                        "guidance_scale": args.guidance_scale,
                        "ref_id": ref["id"],
                        "ref_audio": ref["audio_path"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    bucket_counts = {}
    for row in source_rows:
        bucket_counts[row["bucket"]] = bucket_counts.get(row["bucket"], 0) + 1

    summary_path.write_text(
        "\n".join(
            [
                "Quynh Anh KhanhTTS-OmniVoice 30-sample call-center set",
                f"output_dir: {out_dir.resolve()}",
                f"model: {args.model}",
                f"source_manifest: {args.manifest}",
                "sample_rate: 24000",
                f"num_step: {args.num_step}",
                f"guidance_scale: {args.guidance_scale}",
                "voice_prompt_refs: 5 clips from dataset_merged_parts_cut",
                f"count: {len(source_rows)}",
                f"bucket_counts: {bucket_counts}",
                f"avg_duration_sec: {sum(durations) / len(durations):.6f}",
                f"avg_rtf: {sum(rtfs) / len(rtfs):.6f}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Done. Wrote {len(source_rows)} samples to {out_dir}")


if __name__ == "__main__":
    main()

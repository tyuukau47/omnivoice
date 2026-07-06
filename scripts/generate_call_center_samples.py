#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from omnivoice import OmniVoice, OmniVoiceGenerationConfig


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="kjanh/KhanhTTS-OmniVoice")
    parser.add_argument("--refs", default="manifests/reference_clips.json")
    parser.add_argument("--texts", default="manifests/call_center_vietnamese_30.jsonl")
    parser.add_argument("--out-dir", default="outputs/call_center_vietnamese_khanhtts_omnivoice")
    parser.add_argument("--num-step", type=int, default=16)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device-map", default="cuda:0")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    refs = json.loads(Path(args.refs).read_text(encoding="utf-8"))
    texts = read_jsonl(Path(args.texts))
    if args.limit > 0:
        texts = texts[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "metadata.jsonl"

    dtype = torch.float16 if args.device_map.startswith("cuda") else torch.float32
    print(f"Loading {args.model} on {args.device_map} with {dtype} ...")
    model = OmniVoice.from_pretrained(args.model, device_map=args.device_map, dtype=dtype)

    print(f"Creating {len(refs)} cached voice prompts ...")
    prompts = []
    for ref in refs:
        prompt = model.create_voice_clone_prompt(ref_audio=ref["audio_path"], ref_text=ref["text"])
        prompts.append((ref, prompt))
        print(f"  {ref['id']}: {ref['duration']:.2f}s")

    generation_config = OmniVoiceGenerationConfig(
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
    )

    with meta_path.open("w", encoding="utf-8") as meta:
        for idx, item in enumerate(texts):
            ref, prompt = prompts[idx % len(prompts)]
            out_wav = out_dir / f"{item['id']}.wav"
            print(f"[{idx + 1:02d}/{len(texts):02d}] {item['id']} via {ref['id']}")
            audio = model.generate(
                text=item["text"],
                language="vietnamese",
                voice_clone_prompt=prompt,
                generation_config=generation_config,
            )
            sf.write(out_wav, audio[0], 24000)
            meta.write(
                json.dumps(
                    {
                        "id": item["id"],
                        "audio_path": str(out_wav.resolve()),
                        "text": item["text"],
                        "model": args.model,
                        "ref_id": ref["id"],
                        "ref_audio": ref["audio_path"],
                        "ref_text": ref["text"],
                        "sample_rate": 24000,
                        "num_step": args.num_step,
                        "guidance_scale": args.guidance_scale,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Done. Wrote {len(texts)} samples to {out_dir}")


if __name__ == "__main__":
    main()

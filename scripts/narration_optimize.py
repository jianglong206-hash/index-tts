#!/usr/bin/env python3
"""
Optimized narration synthesis for IndexTTS-2.5.

Based on local A/B of lycy narration (v1/v2/v3):
- Long one-shot text + auto-split causes uneven pacing and slow endings.
- Section-wise synth keeps char/sec more stable.
- Text normalization can mangle "2.5" / "——" — preprocess before infer.
- No external emotion for clean speaker clone.
- Milder sampling reduces pitch/speed wander vs stock 0.8 temperature.

Usage:
  .venv/bin/python scripts/narration_optimize.py \\
    --voice "/path/to/ref.wav" \\
    --markdown "/path/to/旁白.md" \\
    --output outputs/narration_opt.wav
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


# Tuned from lycy旁白 A/B (prefer stable pace / less ending drag)
OPT = {
    "temperature": 0.68,
    "top_p": 0.75,
    "top_k": 25,
    "do_sample": True,
    "num_beams": 3,
    "repetition_penalty": 10.0,
    "length_penalty": 0.0,
    "max_mel_tokens": 1500,
    # Keep each narration section as a single generation chunk when possible
    "max_text_tokens_per_segment": 220,
    "duration_factor": 1.0,
    "interval_silence": 160,
    "section_gap_ms": 260,
    "use_random": False,
}


def preprocess_text(text: str) -> str:
    """Fix common TN pitfalls before IndexTTS normalization."""
    t = text.strip()
    t = t.replace("——", "，").replace("—", "，")
    # Keep version readable without weird digit expansion side-effects
    t = re.sub(r"IndexTTS\s*2\.5", "IndexTTS两点五", t, flags=re.I)
    t = re.sub(r"\b2\.5\b", "两点五", t)
    # Prefer Chinese comma pacing; keep 。！？
    t = t.replace("...", "。")
    return t


def sections_from_markdown(md: str) -> list[str]:
    """Extract non-heading paragraphs as narration sections."""
    sections: list[str] = []
    buf: list[str] = []
    for line in md.splitlines():
        s = line.strip()
        if not s:
            if buf:
                sections.append(preprocess_text("".join(buf)))
                buf = []
            continue
        if s.startswith("#"):
            if buf:
                sections.append(preprocess_text("".join(buf)))
                buf = []
            continue
        buf.append(s)
    if buf:
        sections.append(preprocess_text("".join(buf)))
    return [x for x in sections if x]


def match_loudness(wav: torch.Tensor, target_rms: float, peak: float = 0.95) -> torch.Tensor:
    rms = torch.sqrt((wav ** 2).mean()).clamp_min(1e-8)
    scaled = wav * (target_rms / rms)
    m = scaled.abs().max().clamp_min(1e-8)
    if m > peak:
        scaled = scaled * (peak / m)
    return scaled


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--voice", required=True)
    p.add_argument("--markdown", default=None, help="Narration markdown path")
    p.add_argument("--text", default=None, help="Single text (optional if markdown given)")
    p.add_argument("--lang", default="ZH")
    p.add_argument("--output", default="outputs/narration_opt.wav")
    p.add_argument("--model-dir", default="checkpoints")
    p.add_argument("--temperature", type=float, default=OPT["temperature"])
    p.add_argument("--top-p", type=float, default=OPT["top_p"])
    p.add_argument("--top-k", type=int, default=OPT["top_k"])
    p.add_argument("--duration-factor", type=float, default=OPT["duration_factor"])
    p.add_argument("--section-gap-ms", type=int, default=OPT["section_gap_ms"])
    p.add_argument("--match-ref-loudness", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    voice = Path(args.voice)
    if not voice.is_file():
        print(f"ERROR: voice not found: {voice}", file=sys.stderr)
        return 2

    if args.markdown:
        md = Path(args.markdown).read_text(encoding="utf-8")
        sections = sections_from_markdown(md)
    elif args.text:
        sections = [preprocess_text(args.text)]
    else:
        print("ERROR: provide --markdown or --text", file=sys.stderr)
        return 2

    if not sections:
        print("ERROR: no narration sections parsed", file=sys.stderr)
        return 2

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path("outputs/tasks/narration_opt_sections")
    tmp.mkdir(parents=True, exist_ok=True)

    print(">> sections:")
    for i, s in enumerate(sections, 1):
        print(f"   [{i}] ({len(s)} chars) {s[:40]}...")

    from indextts.infer_v2_5 import IndexTTS2

    print(">> Loading IndexTTS-2.5...")
    tts = IndexTTS2(
        cfg_path=str(Path(args.model_dir) / "config.yaml"),
        model_dir=args.model_dir,
        use_bf16=False,
        use_cuda_kernel=False,
        use_torch_compile=False,
        use_qwen_emo=False,
    )

    ref_wav, ref_sr = torchaudio.load(str(voice))
    if ref_wav.shape[0] > 1:
        ref_wav = ref_wav.mean(0, keepdim=True)
    ref_rms = torch.sqrt((ref_wav ** 2).mean()).item()

    sr = 22050
    gap = torch.zeros(1, int(sr * args.section_gap_ms / 1000), dtype=torch.float32)
    parts: list[torch.Tensor] = []
    rates: list[float] = []

    gen = dict(
        do_sample=OPT["do_sample"],
        top_p=args.top_p,
        top_k=args.top_k,
        temperature=args.temperature,
        length_penalty=OPT["length_penalty"],
        num_beams=OPT["num_beams"],
        repetition_penalty=OPT["repetition_penalty"],
        max_mel_tokens=OPT["max_mel_tokens"],
    )

    for i, text in enumerate(sections, 1):
        seg_path = tmp / f"sec_{i}.wav"
        print(f">> synth {i}/{len(sections)}")
        tts.infer(
            spk_audio_prompt=str(voice),
            text=text,
            lang=args.lang,
            output_path=str(seg_path),
            emo_audio_prompt=None,
            emo_alpha=1.0,
            use_emo_text=False,
            use_random=False,
            interval_silence=OPT["interval_silence"],
            max_text_tokens_per_segment=OPT["max_text_tokens_per_segment"],
            duration_factor=args.duration_factor,
            text_normalization=True,
            verbose=args.verbose,
            **gen,
        )
        wav, s = torchaudio.load(str(seg_path))
        if s != sr:
            wav = torchaudio.functional.resample(wav, s, sr)
        if wav.shape[0] > 1:
            wav = wav.mean(0, keepdim=True)
        if args.match_ref_loudness:
            wav = match_loudness(wav, ref_rms)
        dur = wav.shape[-1] / sr
        rates.append(len(text) / max(dur, 1e-6))
        parts.append(wav)
        if i < len(sections):
            parts.append(gap)

    full = torch.cat(parts, dim=1)
    torchaudio.save(str(out), full, sr)

    import statistics as st
    print(
        f">> pace cps mean={st.mean(rates):.2f} stdev={st.pstdev(rates):.2f} "
        f"min={min(rates):.2f} max={max(rates):.2f}"
    )
    print(f"OK output={out} dur={full.shape[-1]/sr:.1f}s sr={sr}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

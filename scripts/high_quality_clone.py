#!/usr/bin/env python3
"""
Voice cloning helper for IndexTTS-2.5.

Defaults match the project WebUI / infer() system defaults.
Designed for agent / CLI reuse of this project's .venv.

Usage (from project root):
  .venv/bin/python scripts/high_quality_clone.py \\
    --voice examples/voice_01.wav \\
    --text "你好，这是克隆测试。" \\
    --lang ZH \\
    --output outputs/clone.wav
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


# Same as WebUI / indextts.infer_v2_5.IndexTTS2.infer defaults
HQ_DEFAULTS = {
    "temperature": 0.8,
    "top_p": 0.8,
    "top_k": 30,
    "do_sample": True,
    "num_beams": 3,
    "repetition_penalty": 10.0,
    "length_penalty": 0.0,
    "max_mel_tokens": 1500,
    "max_text_tokens_per_segment": 120,
    "duration_factor": 1.0,
    "interval_silence": 200,
    "use_random": False,
    "emo_alpha": 0.65,  # WebUI slider default when emotion ref is used
    "export_sr": 0,  # 0 = keep native 22050 (system behavior)
}

TUNING_PRESETS_CLI = (
    "none",
    "score92",
    "voice-clarity",
    "clear-narration",
    "smooth",
    "warm",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="IndexTTS-2.5 voice clone (system-default params)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--voice", required=True, help="Speaker reference wav (clean, 5–15s recommended)")
    p.add_argument("--text", required=True, help="Text to synthesize")
    p.add_argument("--lang", default="ZH", help="Language code: ZH / EN / JA / ES / AR ...")
    p.add_argument("--output", default=None, help="Output wav path (default: outputs/hq_<ts>.wav)")
    p.add_argument(
        "--tuning-preset",
        choices=TUNING_PRESETS_CLI,
        default="voice-clarity",
        help="Post-processing preset; use none to keep the raw model output",
    )
    p.add_argument("--keep-raw", action="store_true", help="Keep intermediate raw model WAV")

    p.add_argument("--model-dir", default="checkpoints", help="Model directory")
    p.add_argument("--cfg-path", default=None, help="Config yaml (default: <model-dir>/config.yaml)")

    p.add_argument("--emo-wav", default=None, help="Optional emotion reference wav")
    p.add_argument("--emo-text", default=None, help="Optional emotion description (needs QwenEmotion)")
    p.add_argument("--emo-alpha", type=float, default=HQ_DEFAULTS["emo_alpha"],
                   help="Emotion strength when emo-wav/emo-text is used (0–1)")
    p.add_argument("--qwen-emo", action="store_true", help="Load QwenEmotion for --emo-text")

    p.add_argument("--temperature", type=float, default=HQ_DEFAULTS["temperature"])
    p.add_argument("--top-p", type=float, default=HQ_DEFAULTS["top_p"])
    p.add_argument("--top-k", type=int, default=HQ_DEFAULTS["top_k"])
    p.add_argument("--do-sample", action=argparse.BooleanOptionalAction, default=HQ_DEFAULTS["do_sample"])
    p.add_argument("--num-beams", type=int, default=HQ_DEFAULTS["num_beams"])
    p.add_argument("--repetition-penalty", type=float, default=HQ_DEFAULTS["repetition_penalty"])
    p.add_argument("--length-penalty", type=float, default=HQ_DEFAULTS["length_penalty"])
    p.add_argument("--max-mel-tokens", type=int, default=HQ_DEFAULTS["max_mel_tokens"])
    p.add_argument("--max-text-tokens-per-segment", type=int,
                   default=HQ_DEFAULTS["max_text_tokens_per_segment"])
    p.add_argument("--duration-factor", type=float, default=HQ_DEFAULTS["duration_factor"],
                   help=">1 slower, <1 faster")
    p.add_argument("--interval-silence", type=int, default=HQ_DEFAULTS["interval_silence"],
                   help="Silence between segments in ms")
    p.add_argument("--use-random", action="store_true",
                   help="NOT recommended for clean cloning (lowers speaker fidelity)")
    p.add_argument("--export-sr", type=int, default=HQ_DEFAULTS["export_sr"],
                   help="Resample output for playback (0 = keep native 22050). "
                        "22050 mis-played as 44100 sounds one octave higher.")
    p.add_argument("--seed", type=int, default=None,
                   help="Fixed random seed for reproducible runs (GPT sampling + CFM noise)")
    p.add_argument("--diffusion-steps", type=int, default=25,
                   help="CFM Euler steps (25 default; 50 is steadier but slower)")
    p.add_argument("--inference-cfg-rate", type=float, default=0.7,
                   help="CFM classifier-free guidance (0.7 default; 0.8-0.9 tracks the "
                        "reference more closely, too high may over-smooth)")
    p.add_argument("--cfm-temperature", type=float, default=1.0,
                   help="CFM noise temperature (1.0 default; 0.8 reduces run-to-run wobble)")
    p.add_argument("--best-of", type=int, default=0,
                   help="Generate N candidates and keep the one whose median pitch is "
                        "closest to the reference (0 = off; try 3)")
    p.add_argument("--no-text-normalization", action="store_true")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def _median_f0(path: Path) -> float | None:
    """Median F0 (Hz) of the most voiced portion; None if unreliable."""
    try:
        import librosa
        import numpy as np
        y, sr = librosa.load(str(path), sr=22050)
        f0, _, _ = librosa.pyin(y, fmin=55, fmax=300, sr=sr, frame_length=2048, hop_length=256)
        voiced = f0[~np.isnan(f0)]
        return float(np.median(voiced)) if voiced.size else None
    except Exception:
        return None


def _warn_reference(path: Path) -> None:
    try:
        import torchaudio
        wav, sr = torchaudio.load(str(path))
        dur = wav.shape[-1] / float(sr)
        if dur < 4.0:
            print(
                f"WARN: reference is only {dur:.1f}s (recommend 5–15s). "
                "Short clips often cause unstable pitch / 变调感.",
                file=sys.stderr,
            )
        if dur > 20.0:
            print(
                f"WARN: reference is {dur:.1f}s; model truncates ~15s. "
                "Prefer a clean 5–15s mid-pitch speaking segment.",
                file=sys.stderr,
            )
    except Exception as e:
        print(f"WARN: could not inspect reference audio: {e}", file=sys.stderr)


def _resample_to(path: Path, export_sr: int, dest: Path) -> Path:
    import torchaudio
    wav, sr = torchaudio.load(str(path))
    if int(sr) != int(export_sr):
        wav = torchaudio.functional.resample(wav, sr, export_sr)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(dest), wav, export_sr)
    return dest


def main() -> int:
    args = parse_args()
    voice = Path(args.voice)
    if not voice.is_file():
        print(f"ERROR: voice file not found: {voice}", file=sys.stderr)
        return 2

    model_dir = Path(args.model_dir)
    cfg_path = Path(args.cfg_path) if args.cfg_path else model_dir / "config.yaml"
    if not cfg_path.is_file():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        return 2

    if args.emo_text and not args.qwen_emo:
        print("ERROR: --emo-text requires --qwen-emo", file=sys.stderr)
        return 2

    out = Path(args.output) if args.output else Path("outputs") / f"sys_{int(time.time())}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    needs_post = bool(args.export_sr) or args.tuning_preset != "none"
    # Always write model-native 22050 first when resampling or tuning is requested.
    native_out = (
        Path("outputs/tasks") / f"{out.stem}_{int(time.time())}_raw_22050.wav"
        if needs_post
        else out
    )
    native_out.parent.mkdir(parents=True, exist_ok=True)
    _warn_reference(voice)

    use_emo_text = bool(args.emo_text)
    emo_wav = args.emo_wav
    # No external emotion: match system (infer forces emo_alpha=1.0 with speaker audio)
    emo_alpha = 1.0 if not (emo_wav or use_emo_text) else float(args.emo_alpha)

    print(">> Loading IndexTTS-2.5 (first load is slow)...")
    from indextts.infer_v2_5 import IndexTTS2

    tts = IndexTTS2(
        cfg_path=str(cfg_path),
        model_dir=str(model_dir),
        use_bf16=False,  # MPS-safe; CUDA users may switch to True manually if desired
        use_cuda_kernel=False,
        use_torch_compile=False,
        use_qwen_emo=args.qwen_emo,
    )

    print(">> Synthesizing with system-default params...")
    print(f"   voice={voice}")
    print(f"   lang={args.lang}  temperature={args.temperature}  top_p={args.top_p}  top_k={args.top_k}")
    print(f"   segment_tokens={args.max_text_tokens_per_segment}  duration_factor={args.duration_factor}")
    print(f"   emo_wav={emo_wav}  emo_text={args.emo_text!r}  emo_alpha={emo_alpha}  use_random={args.use_random}")
    print(f"   export_sr={args.export_sr} (0 = native 22050)")
    print(f"   tuning_preset={args.tuning_preset}")
    print(f"   seed={args.seed}  diffusion_steps={args.diffusion_steps}  "
          f"cfg_rate={args.inference_cfg_rate}  cfm_temp={args.cfm_temperature}  best_of={args.best_of or 0}")

    def run_infer(out_path: Path, seed: int | None):
        return tts.infer(
            spk_audio_prompt=str(voice),
            text=args.text,
            lang=args.lang,
            output_path=str(out_path),
            emo_audio_prompt=emo_wav,
            emo_alpha=emo_alpha,
            use_emo_text=use_emo_text,
            emo_text=args.emo_text,
            use_random=bool(args.use_random),
            interval_silence=args.interval_silence,
            max_text_tokens_per_segment=args.max_text_tokens_per_segment,
            duration_factor=args.duration_factor,
            text_normalization=not args.no_text_normalization,
            verbose=args.verbose,
            do_sample=args.do_sample,
            top_p=args.top_p,
            top_k=args.top_k,
            temperature=args.temperature,
            length_penalty=args.length_penalty,
            num_beams=args.num_beams,
            repetition_penalty=args.repetition_penalty,
            max_mel_tokens=args.max_mel_tokens,
            seed=seed,
            diffusion_steps=args.diffusion_steps,
            inference_cfg_rate=args.inference_cfg_rate,
            cfm_temperature=args.cfm_temperature,
        )

    native: Path | None = None
    best_of = int(args.best_of or 0)
    if best_of > 1:
        base_seed = args.seed if args.seed is not None else int(time.time())
        print(f">> Best-of-{best_of}: generating candidates with seeds "
              f"{base_seed}..{base_seed + best_of - 1}, keeping the one closest to the reference pitch...")
        ref_med = _median_f0(voice)
        if ref_med is None:
            print("WARN: could not measure reference pitch; falling back to candidate 1.", file=sys.stderr)
        candidates: list[tuple[float, Path]] = []
        for i in range(best_of):
            cand = native_out.with_name(f"{native_out.stem}_cand{i}.wav")
            print(f">>   candidate {i + 1}/{best_of} (seed {base_seed + i})...")
            result = run_infer(cand, base_seed + i)
            cand_path = Path(result) if result else cand
            med = _median_f0(cand_path)
            score = abs(med - ref_med) if (med is not None and ref_med is not None) else float("inf")
            best_so_far = score == min((s for s, _ in candidates), default=float("inf"))
            print(f"      median F0={med if med is None else round(med, 1)} Hz "
                  f"(ref {ref_med if ref_med is None else round(ref_med, 1)} Hz)"
                  + ("  <- best so far" if best_so_far else ""))
            candidates.append((score, cand_path))
        _, native = min(candidates, key=lambda x: x[0])
        print(f">> Best candidate: {native}")
        for _, p in candidates:
            if p != native:
                p.unlink(missing_ok=True)
        if not needs_post and out != native:
            # Best-of without post-processing: deliver the winner under the requested name.
            native.rename(out)
            native = out
            print(f">> Renamed best candidate to {out}")
    else:
        result = run_infer(native_out, args.seed)
        native = Path(result) if result else native_out
    temporary_files: list[Path] = []
    source_for_tuning = native
    if args.export_sr and args.export_sr > 0:
        if args.tuning_preset == "none":
            source_for_tuning = _resample_to(native, args.export_sr, out)
        else:
            resampled = native.with_name(f"{native.stem}_{args.export_sr}.wav")
            source_for_tuning = _resample_to(native, args.export_sr, resampled)
            temporary_files.append(resampled)

    if args.tuning_preset != "none":
        from indextts.utils.audio_tuning import PRESET_FIELDS, TUNING_PRESETS, resolve_preset, tune_audio

        tuning_params = TUNING_PRESETS[resolve_preset(args.tuning_preset)]
        tuned, summary = tune_audio(
            str(source_for_tuning),
            *(tuning_params[field] for field in PRESET_FIELDS),
            output_path=str(out),
        )
        final = Path(tuned)
        print(f">> {summary.replace('  ', ' ')}")
    else:
        final = source_for_tuning

    if needs_post:
        print(f"OK raw_22050={native}")
    print(f"OK output={final}")

    if not args.keep_raw and final.resolve() != native.resolve():
        temporary_files.append(native)
    for path in temporary_files:
        path.unlink(missing_ok=True)

    print(
        "RESULT_JSON="
        + json.dumps(
            {
                "ok": True,
                "output": str(final),
                "sample_rate": args.export_sr or 22050,
                "tuning_preset": args.tuning_preset,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

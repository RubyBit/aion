# SPDX-License-Identifier: Apache-2.0
"""Transcribe a 16 kHz wav with the Nemotron FastConformer-Transducer on Aion.

Takes ONE self-contained .aion — in-graph log-mel + encoder + in-graph greedy
RNNT decode, raw audio in / token ids out — built by
scripts/convert_nemotron_asr_to_aion.py. The model kind and all runtime
parameters (chunk, window/buffer sizes) are auto-detected from the package
metadata:

  offline   (default converter build): the whole clip in one run.
  streaming (converter --streaming build): chunked; prints the transcript as
            it grows, threading all state inside the runtime via IoAlias.

Run:
  uv run --project bindings/python python \
    bindings/python/examples/nemotron_asr_streaming.py \
      models/nemotron-asr/nemotron.aion --wav models/nemotron-asr/test_audio.wav

`--tokenizer` defaults to `nemotron_tokenizer.model` next to the model (the
converter drops it there).
"""
from __future__ import annotations

import argparse
import os

import numpy as np


from _common import add_device_args, load_model_with_device, read_aion_metadata

SAMPLE_RATE = 16000
HOP = 160


def _fit_samples(audio: np.ndarray, n: int) -> np.ndarray:
    if len(audio) < n:
        return np.concatenate([audio, np.zeros(n - len(audio), np.float32)])
    return audio[:n]


def run_offline(model_path: str, md: dict, audio: np.ndarray, threads, args):
    """Run the offline whole-clip model once; returns emitted token ids.

    The fixed audio window (t_mel) comes from package metadata; audio is
    padded/truncated to it. Decode state is exposed as named Loop carries; only
    the inputs with a non-zero start are given (audio, the active flag) and the
    blank-SOS last_token is set as state — every input not given is zeros (LSTM
    state, frame/sym/count bookkeeping, the token buffer).
    """
    t_mel = int(md["t_mel"])
    blank = int(md["blank_id"])
    m, dev = load_model_with_device(model_path, args, thread_count=threads)
    s = m.session()
    print(f"device: {dev}")
    n = (t_mel - 1) * HOP  # samples whose center-STFT yields t_mel frames
    a = _fit_samples(audio, n).astype(np.float32)
    s.set_state("last_in", np.array([blank], np.int32))
    out = s.run({"audio": a.reshape(n, 1), "active_in": np.ones(1, np.int32)},
                outputs=("out_count", "out_tokens"))
    count = int(out["out_count"].reshape(-1)[0])
    return [int(x) for x in out["out_tokens"].reshape(-1)][:count]


def _calc_len(length):
    for _ in range(3):
        length = length // 2 + 1
    return length


def run_streaming(model_path: str, md: dict, audio: np.ndarray, sp, threads, args):
    """Cache-aware streaming: one run per chunk, printing the transcript as it grows.

    Per chunk (= att_right+1 encoder frames) it slides a left-context audio
    window and threads ALL state — per-layer projected-K/V + conv caches and the
    decode state (last_token + LSTM h/c) — via IoAlias, so it streams
    indefinitely. All streaming state lives *inside the session*: it starts at
    zero and the session carries it across runs; only `last_in` is set, because
    it starts at the (non-zero) blank SOS token. Each run is given the chunk's
    audio and attention mask and the active flag; the other per-run decode
    bookkeeping (frame/sym/count/toks Loop carries) starts at zero, which is
    what an input not given is.
    """
    chunk = int(md["chunk"])
    att_left = int(md["att_left"])
    t_kv = int(md["t_kv"])
    wmel = int(md["window_mel"])
    blank = int(md["blank_id"])
    wsamp = (wmel - 1) * HOP
    step = chunk * 8 * HOP                    # new audio samples per chunk
    pad = int(md["sub_drop"]) * 8 * HOP       # front-pad: chunk c window = buf[c*step : +wsamp]
    m, dev = load_model_with_device(model_path, args, thread_count=threads)
    s = m.session()
    print(f"device: {dev}")
    s.set_state("last_in", np.array([blank], np.int32))
    active = np.ones(1, np.int32)

    tokens = []
    buf = np.concatenate([np.zeros(pad, np.float32), audio.astype(np.float32)])
    t_out = _calc_len((len(buf) - pad) // HOP + 1)
    nchunks = (t_out + chunk - 1) // chunk
    for c in range(nchunks):
        w = buf[c * step:c * step + wsamp]
        if len(w) < wsamp:
            w = np.concatenate([w, np.zeros(wsamp - len(w), np.float32)])
        real = min(chunk, t_out - c * chunk)
        thr = max(0, att_left - c * chunk)
        mask = np.full((chunk, t_kv), -1e9, np.float32)
        mask[:, [j for j in range(t_kv) if thr <= j < att_left + real]] = 0.0
        out = s.run({"audio": w.reshape(wsamp, 1), "cache_mask": mask, "active_in": active},
                    outputs=("out_count", "out_tokens"))
        cnt = int(out["out_count"].reshape(-1)[0])
        tokens += [int(x) for x in out["out_tokens"].reshape(-1)][:cnt]
        t_ms = (c + 1) * step * 1000 // SAMPLE_RATE
        print(f"[{t_ms:6d}ms] {sp.DecodeIds([int(t) for t in tokens])}")
    return tokens


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="self-contained .aion from convert_nemotron_asr_to_aion.py")
    ap.add_argument("--wav", required=True, help="16 kHz wav to transcribe")
    ap.add_argument("--tokenizer", default=None,
                    help="sentencepiece model (default: nemotron_tokenizer.model next to the model)")
    ap.add_argument("--threads", type=int, default=None)
    add_device_args(ap)
    args = ap.parse_args()

    import soundfile as sf
    import sentencepiece as spm

    audio, sr = sf.read(args.wav)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)
    assert sr == SAMPLE_RATE, f"expected 16kHz, got {sr}"
    print(f"audio {len(audio)/sr:.1f}s ({len(audio)} samples)")

    tok_path = args.tokenizer or os.path.join(os.path.dirname(os.path.abspath(args.model)),
                                              "nemotron_tokenizer.model")
    sp = spm.SentencePieceProcessor()
    sp.Load(tok_path)

    md = read_aion_metadata(args.model)
    arch = md.get("arch", "")
    if arch == "nemotron-fastconformer-rnnt-stream-full":
        tokens = run_streaming(args.model, md, audio, sp, args.threads, args)
        print(f"\n[streaming, {len(tokens)} tokens] done\n")
    elif arch == "nemotron-fastconformer-rnnt-single":
        tokens = run_offline(args.model, md, audio, args.threads, args)
        text = sp.DecodeIds([int(t) for t in tokens])
        print(f"\n[offline, {len(tokens)} tokens] transcript:\n{text}\n")
    else:
        raise SystemExit(f"{args.model}: unrecognized arch {arch!r} — rebuild with "
                         "scripts/convert_nemotron_asr_to_aion.py")


if __name__ == "__main__":
    main()

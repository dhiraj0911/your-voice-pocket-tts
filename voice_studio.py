#!/usr/bin/env python3
"""voice_studio.py - emotion-aware speech with a light ambience layer, on top of Pocket TTS.

Commands
  make-voices    export one voice state per emotion from your emotion recordings
  speak          text -> wav (emotion guessed per sentence, natural pauses, light ambience)
  ambience-demo  write sample ambience clips (no model needed)
  selftest       check the audio chain with a stand-in voice (no model needed)

The Pocket TTS model itself is not modified. Emotion comes from which voice state
(recorded in that emotion) is used for each sentence, plus a per-emotion sampling temperature.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

DEFAULT_LANGUAGE = "english_18m_2026-10"
EMOTIONS = ("calm", "happy", "excited", "serious", "whisper")
CALM_FALLBACK_NAMES = ("calm", "neutral", "voice", "voice")

# temp  = sampling temperature (default model value is 0.3; higher = more varied delivery)
# loud  = loudness offset in dB, pause = (min, max) seconds of silence after a sentence
SETTINGS = {
    "calm":    {"temp": 0.30, "loud": 0.0,  "pause": (0.35, 0.65)},
    "happy":   {"temp": 0.50, "loud": 0.5,  "pause": (0.28, 0.50)},
    "excited": {"temp": 0.70, "loud": 1.0,  "pause": (0.20, 0.38)},
    "serious": {"temp": 0.30, "loud": -0.5, "pause": (0.45, 0.80)},
    "whisper": {"temp": 0.40, "loud": -6.0, "pause": (0.50, 0.90)},
}
SPEECH_TARGET_DB = -22.0  # loudness of speech before mixing, dBFS (active RMS)

# ----------------------------------------------------------------------------------------
# Emotion guessing (rule based; optional classifier on top)
# ----------------------------------------------------------------------------------------
CUES = {
    "whisper": (2.0, ["whisper", "whispers", "psst", "shh", "secret", "quietly", "softly",
                      "between us", "hush"]),
    "excited": (1.5, ["amazing", "incredible", "wow", "can't wait", "cannot wait", "finally",
                      "congratulations", "awesome", "fantastic", "unbelievable", "thrilled",
                      "brilliant", "best news"]),
    "happy":   (1.0, ["glad", "happy", "love", "enjoy", "thank", "thanks", "welcome",
                      "delighted", "great", "wonderful", "pleased", "smile", "hello", "hi",
                      "nice", "lovely", "good news", "fun"]),
    "serious": (1.0, ["warning", "important", "must", "never", "risk", "security", "legal",
                      "deadline", "critical", "urgent", "error", "failure", "caution",
                      "required", "policy", "safety", "danger", "unfortunately", "regret",
                      "note that", "do not", "don't"]),
}
TIE_ORDER = ("whisper", "serious", "excited", "happy")


def guess_emotion(text: str) -> str:
    low = text.lower()
    scores = {e: 0.0 for e in TIE_ORDER}
    for emo, (weight, words) in CUES.items():
        for w in words:
            if re.search(rf"(?<![\w']){re.escape(w)}(?![\w'])", low):
                scores[emo] += weight
    bangs = text.count("!")
    if bangs:
        scores["happy"] += 0.75
        scores["excited"] += 0.75
        if bangs >= 2:
            scores["excited"] += 1.5
    best = max(TIE_ORDER, key=lambda e: (scores[e], -TIE_ORDER.index(e)))
    return best if scores[best] >= 0.75 else "calm"


def make_classifier():
    """Optional, experimental: a small text-emotion model used when the rules see no cue."""
    try:
        from transformers import pipeline
        clf = pipeline("text-classification",
                       model="j-hartmann/emotion-english-distilroberta-base", top_k=1)
    except Exception as exc:  # noqa: BLE001
        print(f"[classifier] not available ({exc}); using rules only", file=sys.stderr)
        return None
    mapping = {"joy": "happy", "surprise": "excited", "anger": "serious", "fear": "serious",
               "disgust": "serious", "sadness": "calm", "neutral": "calm"}

    def classify(text: str) -> str:
        res = clf(text)
        if res and isinstance(res[0], list):
            res = res[0]
        best = res[0]
        return mapping.get(best["label"], "calm") if best["score"] >= 0.6 else "calm"

    return classify


# ----------------------------------------------------------------------------------------
# Text -> sentences / phrases
# ----------------------------------------------------------------------------------------
TAG_RE = re.compile(r"^\s*\[(" + "|".join(EMOTIONS) + r")\]\s*", re.I)


def split_phrases(sentence: str, max_words: int = 22) -> list[str]:
    if len(sentence.split()) <= max_words:
        return [sentence]
    out, cur = [], ""
    for part in re.split(r"(?<=[,;:])\s+", sentence):
        cand = (cur + " " + part).strip()
        if cur and len(cand.split()) > max_words:
            out.append(cur)
            cur = part
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def parse_text(text: str) -> list[dict]:
    """Split into chunks. A [happy]-style tag at the start of a paragraph or a sentence overrides
    the guess for that paragraph or sentence."""
    items = []
    for para in [p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]:
        para = " ".join(para.split())
        m = TAG_RE.match(para)
        ptag = m.group(1).lower() if m else None
        if m:
            para = para[m.end():]
        first_in_para = True
        for sent in re.split(r"(?<=[.!?])\s+", para):
            sent = sent.strip()
            m = TAG_RE.match(sent)
            stag = m.group(1).lower() if m else ptag
            if m:
                sent = sent[m.end():].strip()
            if not sent:
                continue
            for k, phrase in enumerate(split_phrases(sent)):
                items.append({"text": phrase, "sentence": sent, "tag": stag,
                              "sent_start": k == 0, "para_start": first_in_para and k == 0})
            first_in_para = False
    return items


# ----------------------------------------------------------------------------------------
# Audio helpers
# ----------------------------------------------------------------------------------------
def db(x: float) -> float:
    return 10 ** (x / 20)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-12))


def active_rms(x: np.ndarray, sr: int) -> float:
    n = int(0.02 * sr)
    if len(x) < 2 * n:
        return rms(x)
    frames = x[: len(x) // n * n].reshape(-1, n)
    r = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    sel = r[r > r.max() * 0.1]
    return float(np.sqrt(np.mean(sel ** 2))) if len(sel) else rms(x)


def to_numpy(audio) -> np.ndarray:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def trim_silence(x: np.ndarray, sr: int, thr_db: float = -50.0) -> np.ndarray:
    idx = np.flatnonzero(np.abs(x) > db(thr_db))
    if len(idx) == 0:
        return x
    start = max(0, idx[0] - int(0.06 * sr))
    end = min(len(x), idx[-1] + int(0.12 * sr))
    return x[start:end]


def fade(x: np.ndarray, sr: int, ms: float = 8.0) -> np.ndarray:
    n = min(int(sr * ms / 1000), len(x) // 2)
    if n > 0:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        x = x.copy()
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return x


def add_room(x: np.ndarray, sr: int, wet: float, rng: np.random.Generator) -> np.ndarray:
    """Very short synthetic room reflection so the voice sits in the scene."""
    if wet <= 0:
        return x
    n = int(0.35 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-t / 0.045)
    ir[: int(0.006 * sr)] = 0
    ir /= np.sqrt(np.sum(ir ** 2) + 1e-12)
    out = np.concatenate([x, np.zeros(n, dtype=x.dtype)])
    tail = fftconvolve(x, ir).astype(x.dtype)
    out[: len(tail)] += wet * tail
    return out


# ----------------------------------------------------------------------------------------
# Procedural ambience (no downloads, no licences). Each returns a signal with RMS about 1.
# ----------------------------------------------------------------------------------------
def band_noise(n: int, sr: int, rng, lo: float | None, hi: float, order: int = 4) -> np.ndarray:
    white = rng.standard_normal(n)
    if lo is None:
        sos = butter(order, hi, btype="low", fs=sr, output="sos")
    else:
        sos = butter(order, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfilt(sos, white)


def unit(x: np.ndarray) -> np.ndarray:
    return x / rms(x)


def make_fan(n: int, sr: int, rng) -> np.ndarray:
    """Ceiling fan: soft air noise, slow blade-rate wobble, faint motor hum."""
    t = np.arange(n) / sr
    air = unit(band_noise(n, sr, rng, 120, 1400))
    blade = rng.uniform(4.0, 5.5) * (1 + 0.03 * np.sin(2 * np.pi * 0.07 * t + rng.uniform(0, 6.28)))
    phase = 2 * np.pi * np.cumsum(blade) / sr
    air = air * (1 + 0.18 * np.sin(phase))
    hum = 0.06 * np.sin(2 * np.pi * 100 * t) + 0.03 * np.sin(2 * np.pi * 200 * t)
    return unit(air + hum)


def make_horn(sr: int, rng) -> np.ndarray:
    """Distant car horn (one longer blast) or bike/scooter horn (quick pip-pip)."""
    if rng.random() < 0.5:
        beeps = [(rng.uniform(0.28, 0.55), 0.0)]
        if rng.random() < 0.4:
            beeps.append((rng.uniform(0.15, 0.30), 0.12))
        freqs = (rng.uniform(380, 440), rng.uniform(480, 540))
    else:
        beeps = [(rng.uniform(0.10, 0.16), 0.0), (rng.uniform(0.10, 0.16), 0.09)]
        freqs = (rng.uniform(620, 700), rng.uniform(780, 860))
    parts = []
    for length, gap in beeps:
        parts.append(np.zeros(int(gap * sr)))
        t = np.arange(int(length * sr)) / sr
        wave = sum(0.5 * np.sign(np.sin(2 * np.pi * f * t)) + 0.5 * np.sin(2 * np.pi * f * t)
                   for f in freqs)
        env = np.minimum(1, t / 0.012) * np.minimum(1, (length - t) / 0.04)
        parts.append(wave * env)
    horn = np.concatenate(parts)
    horn = sosfilt(butter(3, 2200, btype="low", fs=sr, output="sos"), horn)
    n_ir = int(0.4 * sr)
    ir = rng.standard_normal(n_ir) * np.exp(-np.arange(n_ir) / (0.12 * sr)) * 0.15
    ir[0] = 1.0
    horn = fftconvolve(horn, ir)
    return horn / np.max(np.abs(horn))


def make_traffic(n: int, sr: int, rng, horn_times: list[float], horn_gain: float = 1.8) -> np.ndarray:
    """Distant road rumble, a few vehicles passing, and occasional far-off horns."""
    t = np.arange(n) / sr
    dur = n / sr
    base = unit(band_noise(n, sr, rng, None, 350, order=2))
    base *= 1 + 0.25 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6.28))
    mid = unit(band_noise(n, sr, rng, 150, 1800))
    env = np.zeros(n)
    for _ in range(max(1, int(dur / 10))):
        env += np.exp(-0.5 * ((t - rng.uniform(0, dur)) / rng.uniform(1.5, 3.0)) ** 2)
    bed = unit(0.7 * base + 0.5 * mid * np.minimum(env, 1.0))
    for ht in horn_times:
        horn = make_horn(sr, rng) * horn_gain
        start = int(max(0.0, ht) * sr - len(horn) / 2)
        start = max(0, min(start, n - 1))
        end = min(n, start + len(horn))
        bed[start:end] += horn[: end - start]
    return bed


def load_ambience_file(path: str, n: int, sr: int, rng) -> np.ndarray:
    rate, data = wavfile.read(path)
    data = data.astype(np.float32)
    if data.ndim > 1:
        data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer) or np.abs(data).max() > 1.5:
        data = data / 32768.0
    if rate != sr:
        data = resample_poly(data, sr, rate).astype(np.float32)
    if len(data) < sr * 2:
        raise SystemExit("ambience file must be at least 2 seconds long")
    xf = int(sr * 1.0)
    out = np.zeros(0, dtype=np.float32)
    start = int(rng.integers(0, len(data) - xf))
    data = np.roll(data, -start)
    while len(out) < n:
        if len(out) == 0:
            out = data.copy()
        else:
            ramp = np.linspace(0, 1, xf, dtype=np.float32)
            out[-xf:] = out[-xf:] * (1 - ramp) + data[:xf] * ramp
            out = np.concatenate([out, data[xf:]])
    return unit(out[:n])


def choose_ambience(kind: str, text: str) -> str:
    if kind != "auto":
        return kind
    low = text.lower()
    if re.search(r"\b(road|traffic|street|bike|car|bus|horn|outside|city|market)\b", low):
        return "traffic"
    return "fan"


def build_ambience(kind: str, n: int, sr: int, rng, horn_slots: list[float], file: str | None):
    if file:
        return load_ambience_file(file, n, sr, rng)
    dur = n / sr
    count = int(dur / 14) + (1 if rng.random() < (dur % 14) / 14 else 0)
    if horn_slots:
        picks = list(rng.choice(horn_slots, size=min(count, len(horn_slots)), replace=False))
    else:
        picks = list(rng.uniform(1.0, max(1.5, dur - 2.0), size=count))
    if kind == "fan":
        return make_fan(n, sr, rng)
    if kind == "traffic":
        return make_traffic(n, sr, rng, picks)
    if kind == "mix":
        return 0.8 * make_fan(n, sr, rng) + 0.6 * make_traffic(n, sr, rng, picks)
    raise ValueError(f"unknown ambience kind: {kind}")


def mix_ambience(voice: np.ndarray, sr: int, kind: str, level_db: float, rng,
                 pauses: list[tuple[int, int]], file: str | None,
                 pre: float = 0.6, post: float = 1.2) -> np.ndarray:
    n_pre, n_post = int(pre * sr), int(post * sr)
    total = n_pre + len(voice) + n_post
    slots = [(s + e) / 2 / sr + pre for s, e in pauses if e - s >= 0.4 * sr]
    amb = build_ambience(kind, total, sr, rng, slots, file)
    amb = amb * active_rms(voice, sr) * db(level_db)
    t = np.arange(total) / sr
    amb *= db(1.5 * np.sin(2 * np.pi * 0.04 * t + rng.uniform(0, 6.28)))  # slow level drift
    fin, fout = int(1.0 * sr), int(1.5 * sr)
    env = np.ones(total)
    env[:fin] = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fin))
    env[-fout:] = 0.5 + 0.5 * np.cos(np.linspace(0, np.pi, fout))
    out = np.concatenate([np.zeros(n_pre), voice, np.zeros(n_post)]) + amb * env
    return out.astype(np.float32)


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak > db(-1.0):
        x = x * (db(-1.0) / peak)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(path), sr, (np.clip(x, -1, 1) * 32767).astype(np.int16))


# ----------------------------------------------------------------------------------------
# Voices
# ----------------------------------------------------------------------------------------
def load_settings(path: str | None) -> dict:
    cfg = {k: dict(v) for k, v in SETTINGS.items()}
    if path:
        for emo, vals in json.loads(Path(path).read_text()).items():
            if emo in cfg:
                cfg[emo].update(vals)
                if "pause" in vals:
                    cfg[emo]["pause"] = tuple(vals["pause"])
    return cfg


def find_voice_files(voice_dir: Path) -> dict[str, Path]:
    files = {}
    for emo in EMOTIONS:
        p = voice_dir / f"{emo}.safetensors"
        if p.is_file():
            files[emo] = p
    if "calm" not in files:
        for name in CALM_FALLBACK_NAMES[1:]:
            p = voice_dir / f"{name}.safetensors"
            if p.is_file():
                files["calm"] = p
                break
    return files


def load_states(tts, voice_dir: Path) -> dict:
    files = find_voice_files(voice_dir)
    if "calm" not in files:
        raise SystemExit(f"No calm.safetensors (or voice.safetensors) found in {voice_dir}")
    states = {}
    for emo in EMOTIONS:
        path = files.get(emo, files["calm"])
        if emo not in files:
            print(f"[voices] no {emo}.safetensors; using the calm voice for {emo}", file=sys.stderr)
        states[emo] = tts.get_state_for_audio_prompt(str(path))
    return states


# ----------------------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------------------
def render_voice(tts, states: dict, items: list[dict], cfg: dict, rng, forced: str | None,
                 classify) -> tuple[np.ndarray, list[tuple[int, int]]]:
    sr = tts.sample_rate
    pieces: list[np.ndarray] = []
    pauses: list[tuple[int, int]] = []
    pos, prev, cur = 0, None, "calm"
    for it in items:
        if it["sent_start"]:
            cur = forced or it["tag"] or guess_emotion(it["sentence"])
            if cur == "calm" and not (forced or it["tag"]) and classify:
                cur = classify(it["sentence"])
        s = cfg[cur]
        tts.temp = s["temp"]
        wav = to_numpy(tts.generate_audio(states[cur], it["text"]))
        wav = fade(trim_silence(wav, sr), sr)
        wav = wav * (db(SPEECH_TARGET_DB + s["loud"]) / active_rms(wav, sr))
        if pieces:
            if it["para_start"]:
                gap = rng.uniform(*cfg[prev]["pause"]) * 1.8 + 0.2
            elif it["sent_start"]:
                gap = rng.uniform(*cfg[prev]["pause"])
            else:
                gap = rng.uniform(0.12, 0.28)
            silence = np.zeros(int(gap * sr), dtype=np.float32)
            pieces.append(silence)
            pauses.append((pos, pos + len(silence)))
            pos += len(silence)
        pieces.append(wav)
        pos += len(wav)
        prev = cur
        print(f"[{cur:7s}] {it['text']}")
    return np.concatenate(pieces), pauses


def cmd_speak(args, tts=None) -> None:
    voice_dir = Path(args.voice_dir)
    meta_path = voice_dir / "voice.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if args.language and meta.get("language") and args.language != meta["language"]:
        raise SystemExit(f"These voices were exported with {meta['language']} but you asked for "
                         f"{args.language}. Voice states only work with the model they came from.")
    language = args.language or meta.get("language") or DEFAULT_LANGUAGE
    text = Path(args.text_file).read_text() if args.text_file else args.text
    if not text or not text.strip():
        raise SystemExit("Give --text or --text-file")
    if args.emotion and args.emotion not in EMOTIONS:
        raise SystemExit(f"--emotion must be one of {', '.join(EMOTIONS)}")

    seed = args.seed
    rng = np.random.default_rng(seed)
    if tts is None:
        from pocket_tts import TTSModel
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass
        print(f"Loading model {language} ...")
        tts = TTSModel.load_model(language=language)
    states = load_states(tts, voice_dir)
    cfg = load_settings(args.settings)
    classify = make_classifier() if args.classifier else None

    items = parse_text(text)
    voice, pauses = render_voice(tts, states, items, cfg, rng, args.emotion, classify)
    sr = tts.sample_rate

    out = Path(args.out)
    if not args.no_dry:
        write_wav(out.with_name(out.stem + "_dry.wav"), voice, sr)
    kind = choose_ambience(args.ambience, text)
    if args.ambience_file:
        kind = "file"
    voice = add_room(voice, sr, args.room, rng)
    if kind != "none":
        level = args.ambience_level
        if level is None:
            level = {"fan": -32.0, "traffic": -34.0, "mix": -33.0, "file": -32.0}[kind]
        print(f"Ambience: {kind} at {level:.0f} dB below the voice")
        voice = mix_ambience(voice, sr, "mix" if kind == "file" else kind, level, rng,
                             pauses, args.ambience_file)
    write_wav(out, voice, sr)
    print(f"Wrote {out}")


def cmd_make_voices(args) -> None:
    from pocket_tts import TTSModel, export_model_state
    prompts, out_dir = Path(args.prompts_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading model {args.language} ...")
    tts = TTSModel.load_model(language=args.language)
    made = []
    for emo in EMOTIONS:
        wav = prompts / f"{emo}.wav"
        if wav.is_file():
            state = tts.get_state_for_audio_prompt(str(wav))
            export_model_state(state, str(out_dir / f"{emo}.safetensors"))
            made.append(emo)
            print(f"  {emo}: exported from {wav.name}")
        else:
            print(f"  {emo}: {wav.name} not found, skipped")
    if args.calm_from and "calm" not in made:
        shutil.copyfile(args.calm_from, out_dir / "calm.safetensors")
        made.append("calm")
        print(f"  calm: copied from {args.calm_from}")
    (out_dir / "voice.json").write_text(json.dumps({"language": args.language, "emotions": made}))
    print(f"Done. Voices in {out_dir}: {', '.join(made) or 'none'}")


def cmd_ambience_demo(args) -> None:
    sr, n = 24000, 24000 * 20
    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir)
    for kind in ("fan", "traffic", "mix"):
        amb = build_ambience(kind, n, sr, rng, [], None)
        write_wav(out / f"ambience_{kind}.wav", amb * db(-28), sr)
        print(f"Wrote {out / f'ambience_{kind}.wav'}")
    print("These are louder than they will be under speech (about 30 dB below the voice).")


class FakeTTS:
    """Stand-in voice for self tests: a buzzy tone with a syllable rhythm."""
    sample_rate = 24000
    temp = 0.3

    def get_state_for_audio_prompt(self, path):
        return path

    def generate_audio(self, state, text):
        sr = self.sample_rate
        n = int(0.06 * len(text) * sr)
        t = np.arange(n) / sr
        f0 = 110 + 20 * self.temp * np.sin(2 * np.pi * 0.7 * t)
        wave = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
        env = 0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)
        lead = np.zeros(int(0.15 * sr))
        return np.concatenate([lead, 0.2 * wave * env, lead]).astype(np.float32)


def cmd_selftest(args) -> None:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "calm.safetensors").write_bytes(b"x")
        ns = argparse.Namespace(
            voice_dir=d, text="Hello there, welcome! Please note that this is important.\n\n"
                            "[whisper] Come closer, it's a secret.",
            text_file=None, out=str(Path(d) / "t.wav"), language=None, emotion=None,
            ambience="mix", ambience_level=None, ambience_file=None, room=0.1, seed=7,
            settings=None, classifier=False, no_dry=False)
        cmd_speak(ns, tts=FakeTTS())
        sr, data = wavfile.read(Path(d) / "t.wav")
        print(f"selftest ok: {len(data) / sr:.1f} s of audio at {sr} Hz")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-voices", help="export emotion voice states from recordings")
    p.add_argument("--prompts-dir", required=True, help="folder with calm.wav, happy.wav, ...")
    p.add_argument("--out-dir", required=True, help="e.g. voices/dhiraj")
    p.add_argument("--language", default=DEFAULT_LANGUAGE)
    p.add_argument("--calm-from", help="existing .safetensors (e.g. voice.safetensors) to use as calm")
    p.set_defaults(func=cmd_make_voices)

    p = sub.add_parser("speak", help="text to speech with emotion and ambience")
    p.add_argument("--voice-dir", required=True)
    p.add_argument("--text")
    p.add_argument("--text-file")
    p.add_argument("--out", default="out/speech.wav")
    p.add_argument("--language", help="must match the model the voices were exported with")
    p.add_argument("--emotion", help="force one emotion for everything: " + ", ".join(EMOTIONS))
    p.add_argument("--ambience", default="auto", choices=["auto", "fan", "traffic", "mix", "none"])
    p.add_argument("--ambience-level", type=float, help="dB below the voice (default about -32)")
    p.add_argument("--ambience-file", help="your own ambience .wav, looped under the speech")
    p.add_argument("--room", type=float, default=0.10, help="light room reflection, 0 = off")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--settings", help="json file overriding per-emotion temp / loud / pause")
    p.add_argument("--classifier", action="store_true", help="experimental text-emotion model")
    p.add_argument("--no-dry", action="store_true", help="do not save the clean voice-only file")
    p.set_defaults(func=cmd_speak)

    p = sub.add_parser("ambience-demo", help="write sample ambience clips")
    p.add_argument("--out-dir", default="out")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_ambience_demo)

    p = sub.add_parser("selftest", help="check the audio chain without the model")
    p.set_defaults(func=cmd_selftest)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
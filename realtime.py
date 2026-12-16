from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
import logging
import math
import os
from pathlib import Path
import queue
import random
import re
import sys
import time
from threading import Event
from typing import TYPE_CHECKING

from faster_whisper import WhisperModel
from groq import APIError, Groq
from groq.types.chat import ChatCompletionMessageParam
import numpy as np
from numpy.typing import NDArray
import sounddevice as sd
import soundfile as sf
import webrtcvad

if TYPE_CHECKING:
    from engine import PersonalVoice


LOG = logging.getLogger("voice-assistant")
SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
EMOTIONS = ("calm", "happy", "excited", "serious", "whisper")
EMOTION_CUES = {
    "whisper": ("whisper", "secret", "quietly", "softly", "keep your voice down"),
    "excited": (
        "can't wait", "cannot wait", "incredible", "amazing", "unbelievable",
        "thrilled", "fantastic", "we did it",
    ),
    "happy": ("glad", "happy", "love", "thank you", "thanks", "wonderful", "great news"),
    "serious": (
        "important", "must", "deadline", "critical", "urgent", "warning",
        "safety", "do not", "don't",
    ),
}
SYSTEM_MESSAGE: ChatCompletionMessageParam = {
    "role": "system",
    "content": (
        "You are a helpful English voice assistant. Respond only in English. "
        "Keep replies brief, normally one to three short sentences. "
        "Your reply will be spoken aloud: use plain conversational text, "
        "not markdown, tables, bullet points, or code blocks."
    ),
}


def guess_emotion(text: str) -> str:
    low = text.lower()
    scores = {
        emotion: sum(
            1 for cue in cues
            if re.search(rf"(?<![\w']){re.escape(cue)}(?![\w'])", low)
        )
        for emotion, cues in EMOTION_CUES.items()
    }
    if "!" in text:
        scores["excited"] += 1
        scores["happy"] += 1
    best = max(EMOTION_CUES, key=lambda emotion: scores[emotion])
    return best if scores[best] else "calm"


def _read_ambience(path: str | Path, sample_rate: int) -> NDArray[np.float32]:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Ambience file contains no usable audio: {path}")
    audio = audio.mean(axis=1)
    if source_rate != sample_rate:
        target_length = round(len(audio) * sample_rate / source_rate)
        source_times = np.arange(len(audio), dtype=np.float64) / source_rate
        target_times = np.arange(target_length, dtype=np.float64) / sample_rate
        audio = np.interp(target_times, source_times, audio).astype(np.float32)
    level = float(np.sqrt(np.mean(audio * audio)))
    if level <= 1e-8:
        raise ValueError(f"Ambience file is silent: {path}")
    audio /= level
    crossfade = min(int(sample_rate * 0.2), len(audio) // 4)
    if crossfade:
        ramp = np.linspace(0.0, 1.0, crossfade, dtype=np.float32)
        seam = audio[-crossfade:] * (1.0 - ramp) + audio[:crossfade] * ramp
        audio = np.concatenate((audio[:-crossfade], seam))
    return audio.astype(np.float32, copy=False)


class AudioPlayer:
    """Keep one speaker stream alive for speech and a quiet, looping ambience bed."""

    def __init__(
        self,
        sample_rate: int,
        device: int | None,
        ambience_file: str | Path | None,
        ambience_level_db: float,
    ):
        self.sample_rate = sample_rate
        self.device = device
        self.ambience_level_db = ambience_level_db
        self._ambience = (
            _read_ambience(ambience_file, sample_rate) if ambience_file else None
        )
        self._ambience_position = 0
        self._speech_rms = 0.08
        self._speech_queue: queue.Queue[NDArray[np.float32] | Event] = queue.Queue()
        self._current_audio: NDArray[np.float32] | None = None
        self._current_offset = 0
        self._stream = None
        self._callback_error: Exception | None = None
        self._underflow_reported = False
        self._rng = random.Random()
        self._next_ambience_pause = time.monotonic() + self._rng.uniform(45.0, 90.0)
        self._ambience_pause: tuple[float, float] | None = None
        self._drift_phase = self._rng.uniform(0.0, 2.0 * math.pi)

    def __enter__(self) -> AudioPlayer:
        self._stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            latency="high",
            callback=self._callback,
        )
        try:
            self._stream.start()
        except Exception:
            self._stream.close()
            self._stream = None
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None

    def check(self) -> None:
        if self._callback_error is not None:
            raise RuntimeError(f"Speaker output failed: {self._callback_error}") from (
                self._callback_error
            )
        if self._stream is not None and not self._stream.active:
            raise RuntimeError("Speaker output stream stopped unexpectedly.")

    def _ambience_block(self, frames: int) -> NDArray[np.float32]:
        if self._ambience is None:
            return np.zeros(frames, dtype=np.float32)
        indices = (np.arange(frames) + self._ambience_position) % len(self._ambience)
        audio = self._ambience[indices]
        self._ambience_position = (self._ambience_position + frames) % len(self._ambience)

        now = time.monotonic()
        if self._ambience_pause and now >= self._ambience_pause[1]:
            self._ambience_pause = None
            self._next_ambience_pause = now + self._rng.uniform(45.0, 90.0)
        if self._ambience_pause is None and now >= self._next_ambience_pause:
            self._ambience_pause = (now, now + self._rng.uniform(2.0, 4.5))

        timeline = now + np.arange(frames, dtype=np.float64) / self.sample_rate
        envelope = np.ones(frames, dtype=np.float32)
        if self._ambience_pause:
            start, end = self._ambience_pause
            fade_seconds = 0.5
            fade_out = np.clip(
                (start + fade_seconds - timeline) / fade_seconds, 0.0, 1.0
            )
            fade_in = np.clip(
                (timeline - (end - fade_seconds)) / fade_seconds, 0.0, 1.0
            )
            envelope = np.minimum(
                np.sin(fade_out * (math.pi / 2)),
                np.sin(fade_in * (math.pi / 2)),
            ).astype(np.float32)
        drift = np.power(
            10.0,
            0.7 * np.sin(2.0 * math.pi * 0.035 * timeline + self._drift_phase) / 20.0,
        )
        gain = self._speech_rms * (10.0 ** (self.ambience_level_db / 20.0))
        return (audio * envelope * drift * gain).astype(np.float32, copy=False)

    def _callback(self, outdata, frames, _time_info, status) -> None:
        try:
            if status.output_underflow and not self._underflow_reported:
                LOG.warning(
                    "Speaker buffer underrun: playback may have gaps. "
                    "Close busy applications or use shorter replies."
                )
                self._underflow_reported = True
            outdata.fill(0)
            outdata[:, 0] = self._ambience_block(frames)
            written = 0
            while written < frames:
                if self._current_audio is None:
                    try:
                        item = self._speech_queue.get_nowait()
                    except queue.Empty:
                        break
                    if isinstance(item, Event):
                        item.set()
                        continue
                    self._current_audio = item
                    self._current_offset = 0
                available = len(self._current_audio) - self._current_offset
                count = min(frames - written, available)
                outdata[written:written + count, 0] += self._current_audio[
                    self._current_offset:self._current_offset + count
                ]
                written += count
                self._current_offset += count
                if self._current_offset >= len(self._current_audio):
                    self._current_audio = None
                    self._current_offset = 0
            np.clip(outdata, -1.0, 1.0, out=outdata)
        except Exception as exc:
            self._callback_error = exc
            LOG.exception("Speaker output callback failed.")
            raise sd.CallbackAbort from exc

    def play_sentence(self, voice: PersonalVoice, text: str, emotion: str) -> None:
        stop = Event()
        chunks = voice.stream(text, stop=stop, emotion=emotion)
        received_audio = False
        try:
            for chunk in chunks:
                audio = chunk.detach().cpu().numpy().astype(np.float32, copy=False)
                audio = audio.reshape(-1)
                if not np.isfinite(audio).all():
                    raise RuntimeError("The voice model returned non-finite audio.")
                if len(audio):
                    received_audio = True
                    level = float(np.sqrt(np.mean(audio * audio)))
                    if level > 1e-5:
                        self._speech_rms = 0.8 * self._speech_rms + 0.2 * level
                    self._speech_queue.put(audio)
        finally:
            stop.set()
            chunks.close()
        if not received_audio:
            raise RuntimeError("The voice model returned no audio.")
        gap = self._rng.uniform(0.10, 0.22)
        self._speech_queue.put(
            np.zeros(int(self.sample_rate * gap), dtype=np.float32)
        )
        finished = Event()
        self._speech_queue.put(finished)
        while not finished.wait(0.05):
            self.check()
        self.check()


class TurnDetector:
    """Keep a short pre-roll and collect one speech turn with bounded memory."""

    def __init__(self, silence_seconds: float, max_seconds: float):
        self.silence_frames = math.ceil(silence_seconds * 1000 / FRAME_MS)
        self.max_frames = math.ceil(max_seconds * 1000 / FRAME_MS)
        self.reset()

    def reset(self) -> None:
        self.pre_roll: deque[bytes] = deque(maxlen=10)
        self.frames: list[bytes] = []
        self.consecutive_voice = 0
        self.voiced_frames = 0
        self.quiet_frames = 0
        self.limit_reached = False

    def feed(self, frame: bytes, voiced: bool) -> bytes | None:
        if not self.frames:
            self.pre_roll.append(frame)
            self.consecutive_voice = self.consecutive_voice + 1 if voiced else 0
            if self.consecutive_voice >= 3:
                self.frames = list(self.pre_roll)
                self.voiced_frames = self.consecutive_voice
            return None

        self.frames.append(frame)
        self.voiced_frames += int(voiced)
        self.quiet_frames = 0 if voiced else self.quiet_frames + 1
        self.limit_reached = len(self.frames) >= self.max_frames
        if self.quiet_frames >= self.silence_frames or self.limit_reached:
            if self.voiced_frames >= 6:
                return b"".join(self.frames)
            self.reset()
        return None


class Microphone:
    def __init__(
        self,
        device: int | None,
        silence_seconds: float,
        max_seconds: float,
        energy_threshold: float,
    ):
        self.device = device
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.energy_threshold = energy_threshold
        self.vad = webrtcvad.Vad(2)

    def listen(self) -> NDArray[np.float32]:
        detector = TurnDetector(self.silence_seconds, self.max_seconds)
        print("\nListening... (say 'stop listening' to exit)", flush=True)
        with sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            blocksize=FRAME_SAMPLES,
            device=self.device,
            channels=1,
            dtype="int16",
        ) as microphone:
            while True:
                data, overflowed = microphone.read(FRAME_SAMPLES)
                if overflowed:
                    raise RuntimeError(
                        "Microphone overflow: audio was lost. Close busy applications "
                        "or select another input device."
                    )
                frame = bytes(data)
                samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
                samples /= 32768.0
                rms = float(np.sqrt(np.mean(samples * samples)))
                voiced = (
                    self.vad.is_speech(frame, SAMPLE_RATE)
                    and rms >= self.energy_threshold
                )
                audio = detector.feed(frame, voiced)
                if audio is not None:
                    if detector.limit_reached:
                        LOG.warning(
                            "Maximum utterance length reached; processing this turn."
                        )
                    return (
                        np.frombuffer(audio, dtype=np.int16).astype(np.float32)
                        / 32768.0
                    )


class SpeechBuffer:
    def __init__(self, max_chars: int = 240):
        self.pending = ""
        self.max_chars = max_chars

    def feed(self, text: str) -> list[str]:
        self.pending += text
        ready = []
        while self.pending:
            # Wait for whitespace so token boundaries do not split "3.14".
            boundary = re.search(r"""[.!?]["')\]]*(?=\s)""", self.pending)
            if boundary and boundary.end() <= self.max_chars:
                end = boundary.end()
            elif len(self.pending) >= self.max_chars:
                end = self.pending.rfind(" ", 0, self.max_chars + 1)
                if end <= 0:
                    end = self.max_chars
            else:
                break
            phrase = self.pending[:end].strip()
            self.pending = self.pending[end:].lstrip()
            if phrase:
                ready.append(phrase)
        return ready

    def finish(self) -> str:
        result = self.pending.strip()
        self.pending = ""
        return result


def play_sentence(
    voice: PersonalVoice, text: str, player: AudioPlayer, emotion: str
) -> None:
    player.play_sentence(voice, text, emotion)


def transcribe(
    recognizer: WhisperModel, audio: NDArray[np.float32]
) -> str:
    segments, _ = recognizer.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def answer(
    client: Groq,
    voice: PersonalVoice,
    history: list[ChatCompletionMessageParam],
    user_text: str,
    model: str,
    player: AudioPlayer,
    emotion: str = "auto",
) -> str:
    messages: list[ChatCompletionMessageParam] = [
        SYSTEM_MESSAGE,
        *history[-12:],
        {"role": "user", "content": user_text},
    ]
    buffer = SpeechBuffer()
    parts: list[str] = []
    print("Assistant: ", end="", flush=True)
    with client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
        temperature=0.5,
        max_completion_tokens=192,
    ) as stream:
        for chunk in stream:
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason == "content_filter":
                raise RuntimeError("Groq filtered the response; no complete reply.")
            if choice.finish_reason == "length":
                LOG.warning("Reply reached the token limit and may be incomplete.")
            text = choice.delta.content
            if text:
                parts.append(text)
                print(text, end="", flush=True)
                for sentence in buffer.feed(text):
                    selected_emotion = (
                        guess_emotion(sentence) if emotion == "auto" else emotion
                    )
                    play_sentence(voice, sentence, player, selected_emotion)
        remaining = buffer.finish()
        if remaining:
            selected_emotion = (
                guess_emotion(remaining) if emotion == "auto" else emotion
            )
            play_sentence(voice, remaining, player, selected_emotion)
    print()
    response = "".join(parts).strip()
    if not response:
        raise RuntimeError("Groq returned an empty reply.")
    history[:] = [
        *messages[1:],
        {"role": "assistant", "content": response},
    ][-12:]
    return response


def is_exit(text: str) -> bool:
    return re.sub(r"[^a-z ]", "", text.lower()).strip() in {
        "quit", "exit", "stop listening", "goodbye",
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="English microphone -> local ASR -> Groq -> local voice playback."
    )
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--input-device", type=int, help="Microphone device index")
    parser.add_argument("--output-device", type=int, help="Speaker device index")
    parser.add_argument(
        "--llm-model",
        default=os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        help="Groq model ID (default: GROQ_MODEL or llama-3.1-8b-instant)",
    )
    parser.add_argument(
        "--asr-model", default="base.en",
        help="Faster Whisper model name or local model folder (default: base.en)",
    )
    parser.add_argument(
        "--asr-offline", action="store_true",
        help="Only use already-downloaded speech recognition weights",
    )
    parser.add_argument("--silence-seconds", type=float, default=0.75)
    parser.add_argument("--max-utterance-seconds", type=float, default=20.0)
    parser.add_argument("--energy-threshold", type=float, default=0.008)
    parser.add_argument(
        "--emotion", choices=("auto", *EMOTIONS), default="auto",
        help="Automatic emotion selection or one emotion for every response",
    )
    parser.add_argument(
        "--ambience", choices=("fan", "none"), default="fan",
        help="Loop the quiet fan bed during conversation or disable it",
    )
    parser.add_argument(
        "--ambience-file",
        help="Optional mono/stereo WAV to use for the fan bed",
    )
    parser.add_argument(
        "--ambience-level", type=float, default=-42.0,
        help="Ambience level in dB relative to speech RMS (default: -42)",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.silence_seconds) or args.silence_seconds < 0.15:
        parser.error("--silence-seconds must be finite and at least 0.15")
    if (
        not math.isfinite(args.max_utterance_seconds)
        or args.max_utterance_seconds < 1
        or args.max_utterance_seconds <= args.silence_seconds + 0.3
    ):
        parser.error(
            "--max-utterance-seconds must be finite, at least 1, "
            "and more than silence-seconds + 0.3"
        )
    if not math.isfinite(args.energy_threshold) or not 0 <= args.energy_threshold <= 1:
        parser.error("--energy-threshold must be between 0 and 1")
    if (
        not math.isfinite(args.ambience_level)
        or not -80 <= args.ambience_level <= 0
    ):
        parser.error("--ambience-level must be between -80 and 0 dB")
    if not args.llm_model.strip() or not args.asr_model.strip():
        parser.error("Model names must not be empty")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        if args.list_devices:
            print(sd.query_devices())
            return 0
        if not os.environ.get("GROQ_API_KEY", "").strip():
            LOG.error(
                'Set GROQ_API_KEY in this terminal first: $env:GROQ_API_KEY = "your-key"'
            )
            return 1
        sd.check_input_settings(
            device=args.input_device, channels=1, dtype="int16", samplerate=SAMPLE_RATE
        )
        print(
            "English voice assistant. Speech and ambience stay local; "
            "conversation text goes to Groq.\n"
            "The microphone is open only while 'Listening...' is shown. "
            "Use headphones to reduce fan-ambience pickup.\n"
            "Press Ctrl+C at any time to exit.",
            flush=True,
        )
        print("Loading speech recognition (first run may download base.en)...", flush=True)
        recognizer = WhisperModel(
            args.asr_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=min(4, os.cpu_count() or 1),
            local_files_only=args.asr_offline,
        )
        # The existing engine enables HF_HUB_OFFLINE, so initialize ASR first.
        from engine import PersonalVoice

        print("Loading your local voice...", flush=True)
        package_dir = Path(__file__).resolve().parent
        voice = PersonalVoice(package_dir, emotions_dir=package_dir / "emotions")
        loaded_emotions = sorted(voice.emotion_voices)
        print(
            "Loaded emotion profiles: "
            + (", ".join(loaded_emotions) if loaded_emotions else "none; using base voice"),
            flush=True,
        )
        sd.check_output_settings(
            device=args.output_device,
            channels=1,
            dtype="float32",
            samplerate=voice.model.sample_rate,
        )
        microphone = Microphone(
            args.input_device, args.silence_seconds,
            args.max_utterance_seconds, args.energy_threshold,
        )
        history: list[ChatCompletionMessageParam] = []
        ambience_file = args.ambience_file
        if args.ambience == "fan" and ambience_file is None:
            ambience_file = str(package_dir / "emotions" / "ambience_fan.wav")
        if args.ambience == "none":
            ambience_file = None
        with (
            AudioPlayer(
                voice.model.sample_rate, args.output_device,
                ambience_file, args.ambience_level,
            ) as player,
            Groq(timeout=20.0, max_retries=1) as client,
        ):
            while True:
                player.check()
                audio = microphone.listen()
                player.check()
                print("Transcribing...", flush=True)
                text = transcribe(recognizer, audio)
                if not text:
                    LOG.warning("No words recognized. Please speak clearly and try again.")
                    continue
                print(f"You: {text}", flush=True)
                if is_exit(text):
                    print("Goodbye!")
                    return 0
                answer(
                    client, voice, history, text, args.llm_model, player, args.emotion
                )
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    except APIError as exc:
        LOG.error(
            "Groq request failed: %s. Check your API key, account limits, "
            "connection, and --llm-model.", exc,
        )
        return 1
    except (sd.PortAudioError, OSError, RuntimeError, ValueError) as exc:
        LOG.error(
            "%s: %s. Use --list-devices for audio issues. "
            "For ASR download errors, check your connection and HF_HUB_OFFLINE.",
            type(exc).__name__, exc,
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from groq import Groq, RateLimitError
import httpx
import numpy as np
import torch

from engine import PersonalVoice
import realtime


def sse_response(parts):
    events = []
    for text in parts:
        events.append({
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [{
                "index": 0, "delta": {"content": text}, "finish_reason": None,
            }],
        })
    events.append({
        "id": "test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "test-model",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    })
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(
        200, text=body + "data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )


def test_client(handler):
    return Groq(
        api_key="test-key-not-a-secret",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


class TurnDetectorTests(unittest.TestCase):
    def test_silence_and_short_noise_do_not_trigger_a_turn(self):
        detector = realtime.TurnDetector(0.15, 2)
        for voiced in [False] * 100 + [True] * 4 + [False] * 10:
            self.assertIsNone(detector.feed(b"x", voiced))
        self.assertEqual(len(detector.frames), 0)
        self.assertLessEqual(len(detector.pre_roll), 10)

    def test_turn_preserves_onset_and_waits_for_silence(self):
        detector = realtime.TurnDetector(0.15, 2)
        for _ in range(10):
            self.assertIsNone(detector.feed(b"p", False))
        for _ in range(7):
            self.assertIsNone(detector.feed(b"v", True))
        for _ in range(4):
            self.assertIsNone(detector.feed(b"s", False))
        self.assertEqual(detector.feed(b"s", False), b"p" * 7 + b"v" * 7 + b"s" * 5)
        self.assertFalse(detector.limit_reached)

    def test_continuous_speech_is_capped(self):
        detector = realtime.TurnDetector(0.15, 1)
        result = None
        for _ in range(34):
            result = detector.feed(b"v", True)
        self.assertEqual(result, b"v" * 34)
        self.assertTrue(detector.limit_reached)


class StreamingTests(unittest.TestCase):
    def test_auto_emotion_selection_uses_text_cues_and_defaults_to_calm(self):
        examples = {
            "I am so happy, thank you!": "happy",
            "This is incredible, I can't wait!": "excited",
            "Please keep your voice down.": "whisper",
            "The deadline is critical.": "serious",
            "The meeting starts at ten.": "calm",
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(realtime.guess_emotion(text), expected)

    def test_sentence_buffer_handles_partial_tokens_decimals_and_tail(self):
        buffer = realtime.SpeechBuffer()
        self.assertEqual(buffer.feed("It costs 3."), [])
        self.assertEqual(buffer.feed("14. Next"), ["It costs 3.14."])
        self.assertEqual(buffer.feed(" sentence! "), ["Next sentence!"])
        self.assertEqual(buffer.feed("Last phrase"), [])
        self.assertEqual(buffer.finish(), "Last phrase")
        self.assertEqual(buffer.finish(), "")

    def test_unpunctuated_output_is_split_into_bounded_phrases(self):
        buffer = realtime.SpeechBuffer(max_chars=20)
        phrases = buffer.feed("word " * 25)
        phrases.append(buffer.finish())
        self.assertTrue(all(len(phrase) <= 20 for phrase in phrases))
        self.assertEqual(" ".join(phrases).split(), ["word"] * 25)

    def test_speech_is_played_before_llm_stream_finishes_and_history_is_bounded(self):
        stream_finished = False

        def events():
            nonlocal stream_finished
            yield SimpleNamespace(choices=[
                SimpleNamespace(delta=SimpleNamespace(content="First. "), finish_reason=None)
            ])
            stream_finished = True
            yield SimpleNamespace(choices=[
                SimpleNamespace(delta=SimpleNamespace(content="Second."), finish_reason="stop")
            ])

        client = MagicMock()
        client.chat.completions.create.return_value.__enter__.return_value = events()
        history = []
        for index in range(6):
            history.extend([
                {"role": "user", "content": f"Question {index}"},
                {"role": "assistant", "content": f"Answer {index}"},
            ])

        player = MagicMock()

        def speak(_voice, text, _player, _emotion):
            if text == "First.":
                self.assertFalse(stream_finished)

        with patch("realtime.play_sentence", side_effect=speak) as playback:
            with redirect_stdout(io.StringIO()):
                reply = realtime.answer(
                    client, MagicMock(), history, "Hello", "test", player
                )
        self.assertEqual(reply, "First. Second.")
        self.assertEqual([call.args[1] for call in playback.call_args_list],
                         ["First.", "Second."])
        self.assertEqual([call.args[3] for call in playback.call_args_list],
                         ["calm", "calm"])
        self.assertEqual(len(history), 12)
        self.assertEqual(history[-2:], [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "First. Second."},
        ])

    def test_manual_emotion_override_applies_to_every_spoken_sentence(self):
        client = MagicMock()
        client.chat.completions.create.return_value.__enter__.return_value = iter([
            SimpleNamespace(choices=[
                SimpleNamespace(delta=SimpleNamespace(content="First. Second."),
                               finish_reason="stop")
            ])
        ])
        with patch("realtime.play_sentence") as playback:
            with redirect_stdout(io.StringIO()):
                realtime.answer(
                    client, MagicMock(), [], "Hello", "test", MagicMock(),
                    emotion="whisper",
                )
        self.assertEqual(
            [call.args[3] for call in playback.call_args_list],
            ["whisper", "whisper"],
        )

    def test_real_groq_sdk_parses_stream_and_sends_only_text(self):
        requests = []

        def handler(request):
            requests.append(json.loads(request.content))
            return sse_response(["Hello. ", "How can I help?"])

        history = []
        with test_client(handler) as client:
            with patch("realtime.play_sentence") as playback:
                with redirect_stdout(io.StringIO()):
                    reply = realtime.answer(
                        client, MagicMock(), history, "Hi", "test-model", MagicMock()
                    )
        self.assertEqual(reply, "Hello. How can I help?")
        self.assertEqual(playback.call_count, 2)
        self.assertTrue(requests[0]["stream"])
        self.assertEqual(requests[0]["model"], "test-model")
        self.assertEqual(requests[0]["messages"][-1], {"role": "user", "content": "Hi"})

    def test_api_failure_is_visible_and_does_not_commit_history(self):
        history = [{"role": "user", "content": "Existing"}]
        original = list(history)
        with test_client(lambda _request: httpx.Response(
            429, json={"error": {"message": "Test rate limit"}}
        )) as client:
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(RateLimitError):
                    realtime.answer(
                        client, MagicMock(), history, "Hi", "test", MagicMock()
                    )
        self.assertEqual(history, original)

    def test_empty_reply_is_not_silently_accepted(self):
        history = []
        with test_client(lambda _request: sse_response([])) as client:
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "empty reply"):
                    realtime.answer(
                        client, MagicMock(), history, "Hi", "test", MagicMock()
                    )
        self.assertEqual(history, [])


class AudioTests(unittest.TestCase):
    def test_stream_uses_saved_voice_and_preserves_original_state(self):
        voice = PersonalVoice.__new__(PersonalVoice)
        voice.voice = {}
        voice.model = MagicMock()
        voice.model.generate_audio_stream.return_value = iter([torch.ones(8)])
        self.assertEqual(len(list(voice.stream(" Hello "))), 1)
        voice.model.generate_audio_stream.assert_called_once_with(
            voice.voice, "Hello", copy_state=True, stop=None
        )
        for invalid in ("", "   "):
            with self.assertRaises(ValueError):
                list(voice.stream(invalid))

    def test_stream_selects_emotion_profile_when_available(self):
        voice = PersonalVoice.__new__(PersonalVoice)
        voice.voice = {"profile": "base"}
        voice.emotion_voices = {"happy": {"profile": "happy"}}
        voice.model = MagicMock()
        voice.model.generate_audio_stream.return_value = iter([torch.ones(8)])
        self.assertEqual(len(list(voice.stream("Hello", emotion="happy"))), 1)
        voice.model.generate_audio_stream.assert_called_once_with(
            voice.emotion_voices["happy"], "Hello", copy_state=True, stop=None
        )

    def test_emotion_profiles_load_from_existing_recordings_only(self):
        with tempfile.TemporaryDirectory() as directory:
            prompts = Path(directory) / "emotions"
            prompts.mkdir()
            (prompts / "happy.wav").write_bytes(b"prompt")
            voice = PersonalVoice.__new__(PersonalVoice)
            voice.package_dir = Path(directory)
            voice.model = MagicMock()
            voice.model.get_state_for_audio_prompt.return_value = {"profile": "happy"}
            self.assertEqual(voice._load_emotion_voices(prompts), {
                "happy": {"profile": "happy"},
            })
            voice.model.get_state_for_audio_prompt.assert_called_once_with(
                str(prompts / "happy.wav")
            )

    def test_persistent_player_mixes_speech_with_quiet_ambience(self):
        player = realtime.AudioPlayer(24000, None, None, -42)
        player._ambience = np.ones(16, dtype=np.float32)
        player._speech_rms = 0.1
        player._speech_queue.put(np.full(8, 0.25, dtype=np.float32))
        out = np.empty((8, 1), dtype=np.float32)
        with patch("realtime.time.monotonic", return_value=0):
            player._callback(out, 8, None, SimpleNamespace(output_underflow=False))
        self.assertTrue(np.all(out[:, 0] > 0.25))
        self.assertTrue(np.all(out[:, 0] < 0.251))

    def test_random_ambience_pause_fades_out_background(self):
        player = realtime.AudioPlayer(24000, None, None, -42)
        player._ambience = np.ones(24000, dtype=np.float32)
        player._speech_rms = 0.1
        player._next_ambience_pause = 10
        with patch("realtime.time.monotonic", return_value=10):
            player._ambience_block(8)
        with patch("realtime.time.monotonic", return_value=10.5):
            paused = player._ambience_block(8)
        self.assertTrue(np.all(paused == 0))

    def test_playback_queues_voice_stream_in_memory_and_cancels_on_failure(self):
        cancelled = []
        closed = []

        def generate(_text, stop, emotion):
            cancelled.append(stop)
            try:
                yield torch.ones(8)
                yield torch.ones(8)
            finally:
                closed.append(True)

        voice = MagicMock()
        voice.stream.side_effect = generate
        player = realtime.AudioPlayer(24000, None, None, -42)
        stop_callback = threading.Event()
        callback_audio = []

        def consume():
            while not stop_callback.is_set():
                out = np.empty((8, 1), dtype=np.float32)
                player._callback(
                    out, 8, None, SimpleNamespace(output_underflow=False)
                )
                callback_audio.append(out.copy())
                time.sleep(0.001)

        callback_thread = threading.Thread(target=consume)
        callback_thread.start()
        try:
            realtime.play_sentence(voice, "Hello", player, "happy")
        finally:
            stop_callback.set()
            callback_thread.join()
        self.assertTrue(cancelled[0].is_set())
        self.assertEqual(closed, [True])
        voice.stream.assert_called_once_with(
            "Hello", stop=cancelled[0], emotion="happy"
        )
        self.assertTrue(any(np.any(block) for block in callback_audio))

    def test_playback_cancels_voice_stream_when_generation_fails(self):
        cancelled = []
        closed = []

        def generate(_text, stop, emotion):
            cancelled.append(stop)
            try:
                yield torch.ones(8)
                raise RuntimeError("Test generation failure")
            finally:
                closed.append(True)

        voice = MagicMock()
        voice.stream.side_effect = generate
        player = realtime.AudioPlayer(24000, None, None, -42)
        with self.assertRaisesRegex(RuntimeError, "generation failure"):
            realtime.play_sentence(voice, "Hello", player, "calm")
        self.assertTrue(cancelled[0].is_set())
        self.assertEqual(closed, [True])

    def test_microphone_closes_before_returning_normalized_audio(self):
        pcm = np.full(realtime.FRAME_SAMPLES, 1000, dtype=np.int16).tobytes()
        microphone = realtime.Microphone(None, 0.15, 2, 0.008)
        microphone.vad = MagicMock()
        microphone.vad.is_speech.side_effect = [True] * 7 + [False] * 5
        with patch("realtime.sd.RawInputStream") as stream_type:
            stream_type.return_value.__enter__.return_value.read.return_value = (pcm, False)
            with redirect_stdout(io.StringIO()):
                audio = microphone.listen()
            stream_type.return_value.__exit__.assert_called_once()
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(len(audio), 12 * realtime.FRAME_SAMPLES)
        self.assertTrue(np.allclose(audio, 1000 / 32768))

    def test_microphone_overflow_is_not_silently_ignored(self):
        with patch("realtime.sd.RawInputStream") as stream_type:
            stream_type.return_value.__enter__.return_value.read.return_value = (b"", True)
            with redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "overflow"):
                    realtime.Microphone(None, 0.15, 2, 0.008).listen()
            stream_type.return_value.__exit__.assert_called_once()


class ApplicationTests(unittest.TestCase):
    def test_invalid_timing_and_nonfinite_thresholds_are_rejected(self):
        for args in (
            ["--silence-seconds", "nan"],
            ["--max-utterance-seconds", "0"],
            ["--energy-threshold", "inf"],
            ["--silence-seconds", "2", "--max-utterance-seconds", "1"],
            ["--ambience-level", "1"],
            ["--ambience-level", "nan"],
        ):
            with self.subTest(args=args):
                with patch("sys.stderr", new=io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        realtime.parse_args(args)
                self.assertEqual(exc.exception.code, 2)

    def test_missing_key_fails_before_loading_models_or_listening(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("realtime.WhisperModel") as recognizer:
                with self.assertLogs("voice-assistant", level="ERROR"):
                    self.assertEqual(realtime.main([]), 1)
        recognizer.assert_not_called()

    def test_complete_conversation_then_local_exit_without_second_api_call(self):
        requests = []

        def handler(request):
            requests.append(request)
            return sse_response(["Hello. ", "I am ready."])

        audio = np.zeros(16000, dtype=np.float32)
        recognizer = MagicMock()
        recognizer.transcribe.side_effect = [
            (iter([SimpleNamespace(text="Hello")]), None),
            (iter([SimpleNamespace(text="Stop listening.")]), None),
        ]
        voice = MagicMock()
        voice.model.sample_rate = 24000
        voice.emotion_voices = {}
        player = MagicMock()
        player_context = MagicMock()
        player_context.__enter__.return_value = player
        with test_client(handler) as client:
            with (
                patch.dict(os.environ, {"GROQ_API_KEY": "test-key-not-a-secret"}),
                patch("realtime.WhisperModel", return_value=recognizer),
                patch("engine.PersonalVoice", return_value=voice),
                patch("realtime.Groq", return_value=client),
                patch("realtime.Microphone") as microphone,
                patch("realtime.AudioPlayer", return_value=player_context),
                patch("realtime.sd.check_input_settings"),
                patch("realtime.sd.check_output_settings"),
                patch("realtime.play_sentence") as playback,
                redirect_stdout(io.StringIO()),
            ):
                microphone.return_value.listen.side_effect = [audio, audio]
                self.assertEqual(realtime.main([]), 0)
        self.assertEqual(len(requests), 1)
        self.assertEqual(playback.call_count, 2)
        self.assertEqual(recognizer.transcribe.call_count, 2)
        self.assertTrue(realtime.is_exit("Goodbye!"))
        self.assertFalse(realtime.is_exit("Please explain the exit command."))


if __name__ == "__main__":
    unittest.main()

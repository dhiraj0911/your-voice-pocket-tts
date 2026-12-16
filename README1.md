# English real-time voice assistant

For multiple speakers and recording requirements, see [multi-voice setup](README.md).
For the current notebook workflow, see [voice notebook guide](VOICE_NOTEBOOK_GUIDE.md).

Talk into your microphone, receive a streamed Groq response, and hear it in your
existing Pocket TTS voice. Microphone and generated audio stay in memory: the app
does not create WAV or MP3 files. Your existing `speak.py` still works unchanged.

## Setup (Windows PowerShell)

Run these commands from this project folder, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-realtime.txt
$secret = Read-Host "Groq API key" -AsSecureString
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new("", $secret).Password
.\.venv\Scripts\python.exe realtime.py --ambience none
```

Create a key at <https://console.groq.com/keys>. Do not put keys in source files or
share them in chat. The environment variable above lasts for this terminal session.
The masked prompt keeps the key itself out of shell history.

The existing local voice assets must be present: `model\model.safetensors`,
`model\tokenizer.json`, and `voice.safetensors`. Optional emotion recordings go in
`emotions\` as `calm.wav`, `happy.wav`, `excited.wav`, `serious.wav`, and
`whisper.wav`. The app uses recordings that exist and falls back to your saved
voice for missing emotions. These are voice-conditioning recordings, not new model
weights; they are loaded locally and are not uploaded.

Model weights, personal voice/audio assets, credentials, the virtual environment,
and generated `config_local.yaml` are intentionally excluded from Git. Supply your
own local assets before running; the app generates `config_local.yaml` from
`config_template.yaml`. The startup command above disables ambience because the
fan recording is not distributed. To enable it, supply
`emotions\ambience_fan.wav` and omit `--ambience none`.

The default LLM is `llama-3.1-8b-instant`. Availability depends on your Groq account.
Select another chat model with `--llm-model MODEL_ID` or `$env:GROQ_MODEL`.
The app never silently switches providers or models.

Speech recognition uses Faster Whisper `base.en` on CPU with INT8 computation.
The first launch downloads its public model weights from Hugging Face; subsequent
launches reuse the cache. Your existing TTS weights and voice profile stay local.
Use `--asr-model tiny.en` for faster, less accurate recognition, or `small.en` for
better recognition on a sufficiently fast CPU. A local Faster Whisper model folder
also works. Use `--asr-offline` after the recognition weights are cached.

If `HF_HUB_OFFLINE=1` is already set in your terminal, unset it for the first ASR
download: `Remove-Item Env:\HF_HUB_OFFLINE`. ASR loads before the existing TTS
engine, which enables offline mode for the rest of the process.

## Conversation

1. Wait for `Listening...`, then speak English.
2. Pause for about 0.75 seconds to finish your turn.
3. The app closes the microphone, transcribes locally, and sends your text and
   recent conversation to Groq.
4. It speaks short phrases as the LLM response arrives, using local TTS streaming.
   The speaker stream stays open between phrases and turns.
5. Once playback finishes, listening resumes automatically.

Say **stop listening**, **quit**, **exit**, or **goodbye** as a complete turn to
exit without an LLM request. Press **Ctrl+C** to exit while listening or replying.
Only the last six completed exchanges are retained, in memory. Transcripts are
shown in the terminal but are not written to a log by the app.

Emotion is selected from simple text cues per spoken phrase. It can miss subtle
meaning; force one delivery for the whole session with `--emotion happy` (choices:
`auto`, `calm`, `happy`, `excited`, `serious`, `whisper`). Emotion recordings are
loaded at startup, which can add some startup time.

By default, a low-level fan recording loops continuously through the speaker,
including while listening. The ambience is mixed about 42 dB below speech and
fades out briefly at random intervals; those pauses affect only the background,
not the spoken audio. Tune or disable it with `--ambience-level -50`,
`--ambience-file emotions\ambience_fan.wav`, or `--ambience none`.

This is turn-based voice conversation, not full-duplex audio: it does not listen
while thinking or speaking, and voice interruption/barge-in is not implemented.
Because fan ambience plays from the speaker during listening, use headphones or
set `--ambience none` if it triggers the microphone. Silence detection uses
WebRTC VAD plus an adjustable minimum volume, not just a fixed recording timer.

## Audio devices and tuning

```powershell
.\.venv\Scripts\python.exe realtime.py --list-devices
.\.venv\Scripts\python.exe realtime.py --input-device 1 --output-device 4
.\.venv\Scripts\python.exe realtime.py --silence-seconds 1.0 --energy-threshold 0.005
.\.venv\Scripts\python.exe realtime.py --emotion excited --ambience-level -48
.\.venv\Scripts\python.exe realtime.py --help
```

Use the indices listed on your computer, not necessarily the example indices.
The microphone must support 16 kHz mono input; the speakers must support the
voice model's sample rate (24 kHz with the supplied configuration).
Allow microphone access for desktop apps in Windows privacy settings.

- Missed quiet speech: move closer or lower `--energy-threshold`.
- Background noise triggers: raise `--energy-threshold` (default `0.008`).
- Pauses cut off your sentence: increase `--silence-seconds`.
- Long utterances are capped at 20 seconds including pre-roll; adjust
  `--max-utterance-seconds`. A warning is printed when the cap is reached.
- Playback gaps: the CPU may not generate audio fast enough; close busy apps.
  Streaming does not guarantee a particular latency on every computer.
- API errors: check the key, model availability, network and Groq account limits.
  Request timeout is 20 seconds with one SDK retry.

## Privacy and limitations

Only recognized conversation text is sent to Groq, using its normal authenticated
API. Audio, model weights, and the voice profile are not uploaded. Groq's service
terms and data policies apply to that text. Internet is required for LLM replies,
and for the first speech-recognition model download. Do not speak secrets or
sensitive information you do not want sent to that provider.

The supplied voice model is English-only. No multilingual speech or translation
is added. The existing engine still updates `config_local.yaml` when loading,
as it did before; audio is never saved by `realtime.py`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests use fake audio/API streams and do not capture microphone audio or call Groq.

# `my-voice.ipynb` guide

This document explains the notebook currently in this repository. It is a
Google Colab-oriented prototype for creating and testing **one Pocket TTS voice
profile**. It does not train a new TTS model, create emotion profiles, or add
multi-voice selection to `realtime.py`.

## What the notebook currently does

The notebook contains several independent paths, not one clean end-to-end
workflow:

| Notebook section | What it does | Important detail |
| --- | --- | --- |
| Install and login | Installs packages and calls `huggingface_hub.login()` | Runs in Colab; any recording used there is uploaded to that hosted runtime |
| Build `personal_voice_model` | Loads `english_18m_2026-10`, conditions on `/content/prompt3.wav`, exports `voice.safetensors`, writes metadata, an example `engine.py`, requirements and README, generates a preview, and zips the folder | Deletes `/content/personal_voice_model` first if it already exists |
| CLI test | Exports `/content/my_voice.safetensors`, generates a test WAV, and downloads the state | This is a separate single-file export/download path |
| Offline package cell | Loads an engine from `/content/personal_voice_offline`, generates audio, zips it, and downloads the ZIP | It assumes this folder and its `model` files already exist; earlier notebook cells do not create them |

Saved cell outputs in a notebook are historical outputs, not proof that the
current cells will run successfully in order.

## Before running it

1. Decide whether you are comfortable processing voice recordings in Google
   Colab. A private voice recording is uploaded to Google's hosted runtime when
   you provide it as `/content/prompt3.wav`; the notebook does not keep that
   processing local to this computer.
2. Record only your own voice or a speaker who has explicitly agreed to this
   use. Avoid private conversations and unrelated people's voices.
3. Prepare one clean, intelligible WAV recording with a single speaker, in a
   quiet room and without music or added effects. The notebook accepts a single
   prompt; it does not inspect recording quality or enforce a duration limit.
4. Upload the recording to the Colab runtime and ensure the path matches
   `PROMPT_PATH` in the build cell (`/content/prompt3.wav` by default).
5. Review the output path before running the build cell. That cell recursively
   removes its configured `/content/personal_voice_model` directory before
   rebuilding it. Keep valuable files elsewhere and do not point that operation
   at a directory containing anything you need.
6. Keep Hugging Face credentials out of notebook source, outputs, and Git.
   The notebook explicitly asks for a Hugging Face login token. Use the
   provider's supported secret/login mechanism and only grant credentials you
   understand. Do not paste a token into a committed cell.

The notebook installs `faster-whisper`, `jiwer`, `librosa`, and `transformers`
along with Pocket TTS, although the shown profile-building cells do not use
those packages. Install only what the workflow needs when streamlining the
notebook.

## Running the single-profile path

For a basic profile, use the build cell with these values:

```python
MODEL_NAME = "english_18m_2026-10"
PROMPT_PATH = "/content/prompt3.wav"
PACKAGE_DIR = Path("/content/personal_voice_model")
```

The cell encodes the prompt using that named model and saves the resulting
conditioning state as `voice.safetensors`. It also writes `metadata.json` and a
small example inference module. The general Pocket TTS model weights are
downloaded separately when that generated module loads the named model; the
voice state itself is not a replacement for those weights.

Listen to the generated `test_output.wav` before relying on the profile. The
separate CLI test can also export and test a standalone state. Downloaded
artifacts need to be stored in a clearly named local folder after download.

The `offline package` cell is **not** a continuation of the `personal_voice_model`
build as currently written: its `PACKAGE_DIR` is `/content/personal_voice_offline`,
and it expects a compatible engine and bundled model assets at that location.
Do not run it expecting the previous cell to have populated those files. Its
saved output in the notebook does not establish that the current runtime has
them.

## Preparing more than one speaker

Repeat the single-profile build once per consenting speaker. For each run:

1. Give the profile a non-identifying folder name, such as `speaker_a`.
2. Use that speaker's own prompt WAV.
3. Change `PACKAGE_DIR` to a new, separate destination, for example
   `/content/voice_packs/speaker_a`.
4. Save the resulting profile and metadata together, and keep a private backup.
5. Repeat with a different prompt and destination for the next speaker.

Use the same verified model identifier for every speaker. Do not overwrite
another speaker's profile, and do not mix one speaker's prompt with another
speaker's saved state.

This creates separate profile files; it does **not** let the current application
select among them. The real-time app currently loads its root `voice.safetensors`
and emotion WAVs at startup. The notebook also uses the named
`english_18m_2026-10` model, while the app loads its local YAML configuration.
Those are not proven to be the same model. Do not copy a notebook-generated
state into the app's active voice assets until compatibility with the actual
local model and configuration is verified.

For expressive delivery, the notebook would need a further workflow to accept
separate emotion prompts and export their states. It currently uses one prompt
to create one state; it does not create `calm`, `happy`, `excited`, `serious`, or
`whisper` profiles.

## Expected output and handoff

The first build cell is intended to create:

```text
personal_voice_model\
  voice.safetensors
  metadata.json
  engine.py
  requirements.txt
  README.md
  test_output.wav
```

It also creates a ZIP of that directory. Treat both the WAV and the voice state
as sensitive personal voice assets. Store them in a private location and keep
them out of public repositories or shared notebook outputs.

The generated state is for use with its compatible Pocket TTS model. The
notebook metadata records the named model but does not fingerprint the model
weights, tokenizer, Pocket TTS package version, or local configuration. Record
those details separately if you need reproducible exports.

## Known gaps before relying on it

- The input path is hard-coded and the notebook does not prompt for, upload, or
  validate a recording.
- The destructive output-directory cleanup has no confirmation prompt.
- The notebook contains two package paths with different assumptions.
- The final offline-packaging section requires files not created by the earlier
  notebook workflow.
- Generated assets are for one model identifier; app compatibility is unverified.
- Only one voice prompt/state is generated, with no emotion-specific states.
- No voice-pack selector is implemented in the app.

Until these gaps are addressed, use the notebook as a Colab profile-export
prototype. Test the exported profile with the same model it was created for,
and keep it separate from the application's local voice assets.

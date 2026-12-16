# Multi-voice setup and recording guide

## 1. Recommended approach

Keep one compatible Pocket TTS base model and create a separate **voice pack**
for each consenting speaker. Select the pack instead of editing application code
or overwriting another speaker's files.

For example:

```text
Shared Pocket TTS model
    + speaker_a voice pack -> Speaker A's voice
    + speaker_b voice pack -> Speaker B's voice
```

Changing the speaker normally does **not** require training or replacing the
large model weights. A saved voice state conditions the shared model on a
speaker's recording. Emotion recordings condition delivery as well as identity.

**Important:** a voice state must be generated with the compatible base model,
configuration, and Pocket TTS implementation used for playback. A matching
filename or `.safetensors` extension does not establish compatibility.

This document is an implementation plan and operating guide. It does not add
profile selection or a notebook to the application.

## 2. What the repository supports today

| Component | Current behavior | Multiple speakers |
| --- | --- | --- |
| [engine.py](engine.py) | Loads local configuration, model assets, and root `voice.safetensors`; optionally encodes emotion WAVs | No voice-pack selector |
| [speak.py](speak.py) | Calls `PersonalVoice(".")` and generates a fixed example | Uses the root voice; no CLI selector |
| [realtime.py](realtime.py) | Uses the script directory as its package directory and loads that directory's `emotions` folder | No `--voice` or `--voice-dir` option |
| [voice_studio.py](voice_studio.py) | Exports per-emotion states with `make-voices`; renders using `speak --voice-dir` | Already supports separate folders |
| Notebook | No `.ipynb` file was found in the repository during this review | Proposed workflow in section 7 |

Two differences matter:

1. The engine loads a **local YAML configuration**. Voice Studio loads a
   **named model**, defaulting to `english_18m_2026-10`. The origin of the local
   weights is not established by the repository. Do not assume both are the
   same model.
2. The real-time engine uses emotion **WAVs**, falling back to root
   `voice.safetensors` when an emotion is absent. Voice Studio uses emotion
   **saved states**, falling back to its calm state.

The existing [newPlan.md](newPlan.md) describes the Voice Studio workflow.
Its statement that recordings longer than 30 seconds are ignored should not be
treated as enforced behavior: the installed Pocket TTS API defaults to
`truncate=False`, and the repository calls do not enable truncation.
Use short, deliberately trimmed prompts instead.

## 3. Files you need for each speaker

### Required and optional assets

| Asset | Purpose | Needed when |
| --- | --- | --- |
| Shared model weights, tokenizer, and matching configuration | General speech generation | Always |
| `neutral.wav` | Clean, normal delivery used to create the base voice state | Preparing a new engine-compatible pack |
| `voice.safetensors` | Exported base speaker state, not the general model weights | Engine and real-time playback |
| `calm.wav` | Calm delivery prompt | Recommended for emotion support; required by the normal Studio export route unless a compatible calm state is supplied |
| `happy.wav`, `excited.wav`, `serious.wav`, `whisper.wav` | Additional delivery prompts from the same speaker | Optional |
| Per-emotion `.safetensors` files | Cached emotion states | Voice Studio playback; proposed engine enhancement |
| Pack metadata | Compatibility and asset inventory | Recommended now; validated by the proposed selector |
| Ambience WAV | Optional background sound | Not part of speaker identity |
| Filler recordings | Optional future feature | Not required; no filler integration was found in the reviewed playback paths |

Do not confuse `model\model.safetensors` with `voice.safetensors`.
The former contains the base model; the latter contains a speaker-conditioning
state. They are not interchangeable.

### Proposed pack layout

This is the target organization, **not an existing real-time directory contract**:

```text
personal_voice_offline\
  model\
    model.safetensors
    tokenizer.json
  config_template.yaml
  voice_packs\
    speaker_a\
      manifest.json
      voice.safetensors
      prompts\
        neutral.wav
        calm.wav
        happy.wav
        excited.wav
        serious.wav
        whisper.wav
      states\
        calm.safetensors
        happy.safetensors
        excited.safetensors
        serious.safetensors
        whisper.safetensors
    speaker_b\
      ...same structure...
  ambience\
    fan.wav
```

Use anonymous folder IDs rather than personal details. Keep permissions/consent
records separately in protected storage, not in public pack metadata.

Suggested metadata fields:

- Pack format version and anonymous speaker ID.
- Base model identifier, when known, and SHA-256 of the actual weights.
- Tokenizer and configuration fingerprints.
- Pocket TTS version used for export.
- Relative paths for the base state, available prompts, and emotion states.
- Recording format and measured durations.

The proposed manifest is not read by current code. Voice Studio currently writes
a different file, `voice.json`, containing only `language` and `emotions`; retain
that file when using the existing Studio commands.

Keep packs private. Current ignore rules exclude WAVs and the root voice state,
but **do not exclude arbitrary nested `.safetensors` files or pack metadata**.
Before preparing packs in this repository, add the chosen private asset folders
to your local `.git\info\exclude`, or keep them outside the repository. A future
implementation should add the agreed pack directory to `.gitignore`.

## 4. What to record

### Recording checklist

- Record only your own voice or a speaker who explicitly permits this use.
- Use one speaker, one microphone, and consistent distance and input settings.
- Use a quiet, non-echoing room. Turn off fans and background playback.
- Record normal speech without music, effects, artificial reverb, or other voices.
- Prefer mono PCM WAV, 16-bit, at 24 kHz for the prepared prompt files.
  Higher-rate originals can be retained; the installed library resamples prompts.
- Aim for **10-20 seconds of useful speech per selected prompt**, with a
  project preparation limit of **30 seconds**. These are preparation targets,
  not a claim that the current app enforces those limits.
- Leave a short natural pause at the end; remove long silence and false starts.
- Keep peaks approximately between -12 and -3 dBFS and never clipped.
  This is recording guidance, not a current application validator.
- Record two or three takes of each delivery; select the clearest natural take.
- Listen to every selected WAV with headphones before exporting.

**Minimum engine pack:** one good neutral recording and its exported base state.
**Recommended expressive pack:** neutral plus the five emotion recordings.
Six selected prompts at 10-20 seconds each are about 1-2 minutes of usable audio,
not hours of training data. Allow roughly 15-30 minutes for recording and review;
generation/export time depends on the computer.

### Original sample scripts

Read naturally. Exact words are not required by the voice-conditioning API.
You may use the same sentence content for several emotions to compare delivery.

| Filename | Delivery | Sample text |
| --- | --- | --- |
| `neutral.wav` | Your ordinary conversational voice | Hello, thanks for joining me today. I have a few ideas to share, and we can work through them together. Take your time, and let me know when you are ready to begin. |
| `calm.wav` | Relaxed and reassuring, not sleepy | There is no need to rush. We can take one small step at a time and see how things go. Settle into your chair, breathe comfortably, and we will begin whenever you feel ready. |
| `happy.wav` | Warm, smiling, conversational | It is lovely to hear from you. I really enjoyed our conversation, and I am glad we have another chance to catch up. There is some good news I have been looking forward to sharing. |
| `excited.wav` | Energetic, clear, not shouting | We did it! Everything is ready, and I cannot wait to show you what we built. The first demonstration went really well, and now we finally get to share the result with everyone. |
| `serious.wav` | Firm and measured, not threatening | Please check the details before you continue. Every step matters, and we should confirm the result before moving on. If something does not look right, pause the process and review it carefully with the team. |
| `whisper.wav` | Gentle, clear whisper; avoid breath hitting the mic | Let us keep our voices low for a moment. The room is quiet, and we do not need to speak loudly. I will explain the next part slowly, so you can follow every word comfortably. |

If whispering loses speaker identity or intelligibility, omit that emotion until
a better take is available. Missing emotions can use the appropriate fallback.
Do not substitute another speaker's recording.

### What you do not need

- A transcribed speech dataset or word-level timestamps.
- Separate training weights for each speaker.
- Video, face recordings, background noise, or recordings of private conversation.
- A Groq API key for voice recording, state export, or local WAV generation.
- A GPU as a mandatory prerequisite. Start with the existing CPU setup and
  measure its processing time.

Keep a text copy of your scripts for repeatability, but Pocket TTS conditioning
here receives the WAV, not an accompanying transcript.

## 5. Multiple voices with Voice Studio today

This is the simplest existing path for generating WAV files. It does not change
the real-time assistant's selected speaker.

Prepare separate private directories:

```text
prompts\speaker_a\calm.wav
prompts\speaker_a\happy.wav
...other optional emotions...
prompts\speaker_b\calm.wav
...other optional emotions...
```

From the project directory, export each speaker independently:

```powershell
.\.venv\Scripts\python.exe voice_studio.py make-voices --prompts-dir .\prompts\speaker_a --out-dir .\voices\speaker_a --language english_18m_2026-10
.\.venv\Scripts\python.exe voice_studio.py make-voices --prompts-dir .\prompts\speaker_b --out-dir .\voices\speaker_b --language english_18m_2026-10
```

The language above is the current Studio default, not a certification of your
local model's identity. Use the same verified named model for export and Studio
playback. Do not copy these states into the local engine unless compatibility
with its weights and configuration has been established.

Switch speakers by changing only the folder:

```powershell
.\.venv\Scripts\python.exe voice_studio.py speak --voice-dir .\voices\speaker_a --text "Hello, this is a voice quality check." --emotion calm --ambience none --room 0 --out .\out\speaker_a.wav
.\.venv\Scripts\python.exe voice_studio.py speak --voice-dir .\voices\speaker_b --text "Hello, this is a voice quality check." --emotion calm --ambience none --room 0 --out .\out\speaker_b.wav
```

These commands disable ambience and room effects so you can judge identity.
Studio also writes a `_dry.wav` output unless `--no-dry` is supplied.

Prerequisites and cautions:

- The named model must be available locally or downloaded during setup.
  This route does not automatically use `model\model.safetensors`.
- Complete any model access/license steps before downloading if required.
  Do not share credentials or embed tokens in notebooks.
- Studio imports NumPy and SciPy. Its dependencies are not completely declared
  by the basic requirements file. If it reports a missing package, install that
  package in the same environment; the implementation phase should formally
  declare Studio's dependencies.
- Export to a fresh folder when rebuilding a pack. The current exporter does
  not remove old emotion states, and can report completion without creating a
  usable calm state if the required source is missing.
- `--calm-from` copies an existing state; it does not convert it to another model.

## 6. Switching the real-time assistant today

There is currently no safe folder selector. The existing runtime expects:

```text
voice.safetensors
emotions\calm.wav
emotions\happy.wav
emotions\excited.wav
emotions\serious.wav
emotions\whisper.wav
```

For a temporary manual switch:

1. Stop all running instances of the application.
2. Back up the current base state and the complete emotion asset set together.
3. Use a pack exported with the exact compatible local model configuration.
4. Replace the root base state and **all** speaker emotion prompts as one set.
   Move old prompts out of the active folder when the new pack lacks them.
   Otherwise an old speaker may still be selected for that emotion.
5. Leave general model weights unchanged when only changing the speaker.
6. Restart and test without ambience:

   ```powershell
   .\.venv\Scripts\python.exe realtime.py --ambience none --emotion calm
   ```

7. Test each supplied emotion explicitly, then test `--emotion auto`.

The existing Groq key and speech-recognition setup described in
[README.md](README.md) are still required for conversation. These are independent
of speaker selection. Real-time conversation sends recognized text to Groq;
it is not a completely offline assistant.

Prefer the profile-selector implementation below over repeated manual copying.
Do not swap live files while the application is running: voice states are loaded
at startup, and changing disk files does not reliably change the active voice.

## 7. Notebook: responsibility, requirements, and cell plan

### Is there an existing notebook?

No preparation notebook was found in this checkout. Consequently, its original
name, training process, or external location cannot be verified.

Proposed new notebook: `prepare_voice_pack.ipynb`.
Its job should be **recording validation, conditioning-state export, and preview**,
not model training. The application should consume its exported pack without
requiring Jupyter at playback time.

### Inputs and software

| Requirement | Details |
| --- | --- |
| Kernel | Use the project's Python environment to avoid package/API mismatches |
| Notebook support | Jupyter support in VS Code and `ipykernel` in that environment, if missing |
| Export libraries | Pocket TTS, PyTorch, SoundFile, PyYAML; NumPy for audio checks |
| Local model assets | The exact weights, tokenizer, and template used by the local engine |
| Source recordings | Neutral WAV and optional same-speaker emotion WAVs |
| Output location | A new private folder, with explicit confirmation before overwriting |
| Listening equipment | Headphones for source and generated-audio review |

Use an external recording application if convenient; direct microphone recording
inside the notebook is optional, not a required new dependency.

### Cell-by-cell specification

| Cell | Responsibility | Required result |
| --- | --- | --- |
| 1. Instructions | Explain consent, privacy, shared model versus voice state, and supported language | User understands what will be created |
| 2. Parameters | Set project directory, anonymous pack ID, input folder, output folder, and selected emotions | One place to change for the next speaker |
| 3. Preflight | Check imports, versions, local assets, output collisions, and required neutral recording | Fail clearly before expensive loading |
| 4. Recording inspection | Display duration, channels, sample rate, peak level, finite samples, and silence warnings; play each source | Reject empty/non-finite/silent files and prompts exceeding the chosen 30-second limit; flag clipping for re-recording |
| 5. Preparation | Preserve originals; downmix/resample selected copies if needed; trim unwanted silence with review | Clean, explicit prepared inputs; no destructive edits |
| 6. Load model once | Resolve template model/tokenizer paths against the project directory; write a temporary resolved YAML; load with `TTSModel.load_model(config=...)` | Same local model configuration as the engine, without requiring an existing root voice |
| 7. Export base state | Condition on neutral audio and export with `export_model_state` | `voice.safetensors` |
| 8. Export emotions | Condition separately on each available emotion recording with the same model | Corresponding `states\<emotion>.safetensors` |
| 9. Round-trip preview | Reload each exported state and generate fixed unseen evaluation sentences | A playable neutral preview and previews for each available emotion |
| 10. Package and metadata | Copy selected prompts, write model fingerprints/version and asset inventory; check every referenced file | Complete pack in the proposed layout |
| 11. Handoff | Display pack path, compatibility summary, review checklist, and supported playback instructions | No automatic overwrite of the active voice |

Resolve both weights fields and the tokenizer path as the current engine does.
Do not load `PersonalVoice` just to prepare the first pack: that constructor
already requires root `voice.safetensors` to exist.

The core export sequence uses existing public Pocket TTS APIs:

```text
Load exact local configuration once
  -> get_state_for_audio_prompt(prepared neutral WAV)
  -> export_model_state(base state, voice.safetensors)
  -> repeat conditioning/export for each available emotion
  -> reload saved states
  -> generate and listen to evaluation speech
```

Store the base state before generation, and use independent/copy-safe states
for previews so generation does not contaminate the exported conditioning state.
Never describe a successful export alone as proof that the voice sounds correct.

### What changes for the next speaker?

Change only the pack ID, source recording folder, and fresh destination folder.
Run validation, export, and previews again. Keep the model selection unchanged
unless intentionally migrating models.

### Offline and privacy boundaries

- Prefer local preparation rather than a hosted notebook for private voices.
- Do not upload recordings or voice states to third-party notebook services
  without the speaker's informed permission.
- Provision dependencies/model assets first. Verify local-only export in a fresh
  process with network access disabled before promising offline operation.
- The engine enables Hugging Face offline mode when imported. Avoid importing
  it before any intentional first-time download in the notebook.
- Do not put recordings, states, consent records, API keys, or personal identifiers
  into notebook outputs intended for sharing.
- Raw recordings can be archived privately after export, but the current
  real-time engine still needs emotion WAVs. Do not remove those active inputs
  until cached emotion-state loading is implemented.

## 8. Implementation plan for easy application-wide switching

### Phase 1: Establish compatibility and pack preparation

1. Identify/fingerprint the actual local weights, tokenizer, and configuration.
2. Define the manifest and private pack location.
3. Build the preparation notebook described above.
4. Prepare two clearly distinguishable, consented speaker packs.
5. Validate both with the same local configuration used for playback.

**Done when:** both packs reload and produce intelligible unseen text without
changing the shared weights.

### Phase 2: Add startup voice selection

1. Add an optional pack-path argument to `PersonalVoice`, preserving today's
   root-asset behavior when omitted.
2. Add the same `--voice-dir` option to real-time playback and the simple speech
   entry point; retain their existing defaults when the option is absent.
3. Validate the entire selected pack before use, including compatibility.
   Resolve manifest asset paths within the selected pack; reject missing assets,
   malformed metadata, and escaping paths with explicit errors.
4. Prefer exported emotion states when present. Support WAV conditioning only
   as an explicit backward-compatible path.
5. For a selected pack, resolve missing emotions to **that pack's base state**,
   never another speaker's root assets.
6. Print the selected pack and available emotions at startup.
7. Keep ambience selection independent from speaker identity.

Proposed usage after implementation, **not valid commands today**:

```powershell
.\.venv\Scripts\python.exe realtime.py --voice-dir .\voice_packs\speaker_a --ambience none
.\.venv\Scripts\python.exe realtime.py --voice-dir .\voice_packs\speaker_b --ambience none
```

This phase selects one speaker per process/session. Simultaneous multi-speaker
dialogue and hot switching during playback are separate features, not required
for simple pack replacement.

### Phase 3: Make Studio and notebook outputs interoperable

1. Let Studio load the same explicit local configuration as the engine.
2. Make Studio, the notebook, and engine agree on the pack layout and metadata.
3. Preserve existing Studio `voice.json` folders through an explicit legacy path;
   do not assume their named model matches local weights.
4. Declare preparation/Studio dependencies separately from real-time-only ones.
5. Ignore the private pack directory and document setup and migration.

**Done when:** one exported pack can be selected in both rendering and
conversation without manual file copying or editing Python.

### Phase 4: Focused verification

Automated checks should cover:

- Omitting the new option preserves existing behavior.
- Selecting pack A versus B uses the requested pack's base/emotion assets.
- A missing emotion falls back within the selected pack.
- Malformed, incomplete, path-escaping, or incompatible packs fail clearly.
- Loading cached states does not re-encode WAV prompts.
- State export/reload works against the intended model in an opt-in local
  integration check; ordinary unit tests should not download model weights.

Manual acceptance checks:

- Hear two recognizably different speakers reading the same unseen sentences.
- Listen to all supplied emotions for identity, pronunciation, and artifacts.
- Restart with each selected pack and confirm no other speaker's assets load.
- Verify local WAV generation with the network disconnected.
- Verify real-time playback separately with its normal online text API.
- Record startup time and speech-generation performance on the target machine;
  do not promise a latency threshold before measuring it.

## 9. Quality and troubleshooting

Use the same evaluation sentences for every speaker:

1. "Hello, I am ready to help you with today's tasks."
2. "Your appointment is at nine thirty on Thursday morning."
3. "Please check the settings before you continue."
4. "That is wonderful news, and I am very happy for you!"
5. "Take your time. We can go through the details together."

| Symptom | First checks |
| --- | --- |
| Identity changes with emotion | Wrong speaker's prompt/state; stale files; exaggerated delivery |
| Speech is noisy or echoing | Source recording quality; ambience or room effects left enabled |
| Words are skipped or speech fails to end | Model/state compatibility first, then prompt quality and synthesis settings |
| New voice does not take effect | Application not restarted; real-time still loading root assets |
| Export works but real-time voice sounds wrong | Named Studio model may differ from the engine's local model |
| Slow startup | Engine re-encodes emotion WAVs; proposed cached-state loading addresses this |
| Missing emotion | Check exact lowercase filename; confirm fallback belongs to the selected pack |

**Recommended sequence:** start with two neutral-only packs, confirm correct
identity and compatible export, then add emotions, and add ambience last.
The stable shared model stays in place; only the selected speaker pack changes.

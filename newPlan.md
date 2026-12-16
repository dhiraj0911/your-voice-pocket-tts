Voice Studio: emotion and light ambience on Pocket TTS

The Pocket TTS model is unchanged. This script adds:

Emotion (calm, happy, excited, serious, whisper) guessed per sentence from the text
Natural pauses between sentences and phrases
A light background layer (ceiling fan, distant traffic with occasional far-off horns)

I could test the logic with a stand-in voice but not listen to real output, so tune the numbers by ear.

1. Install (laptop)
pip install pocket-tts

Hugging Face: accept the terms on kyutai/pocket-tts and run hf auth login once, if it asks.

Folder layout:

voice_studio.py
prompts/dhiraj/   calm.wav happy.wav excited.wav serious.wav whisper.wav
voices/dhiraj/    (created by make-voices)
2. Record the five emotion prompts

One file per emotion, under 30 seconds each (anything longer is ignored). Quiet room, same mic, WAV. Read it the way you would really say it; the model copies the delivery, noise included.

calm.wav

It's a quiet evening, and the day has finally slowed down. I like to sit by the window with a cup of tea, listen to the soft sounds outside, and let my thoughts settle. There is no hurry now. Everything that needed to be done is done, and tomorrow can wait until morning.

happy.wav

Hi, it's so good to hear from you! I was just thinking about our last chat, and it made me smile. Things have been going really well lately, and I'm genuinely glad to share some good news with you. Thank you for everything, and I hope your day is just as bright as mine.

excited.wav

You won't believe it, we actually did it! After weeks of hard work, the launch is finally happening today, and I can't wait to show you everything. It looks amazing, it works perfectly, and the response has been incredible. Honestly, this is the best news I've had all year!

serious.wav

I need you to listen carefully, because this is important. The deadline cannot move, and the details must be exactly right. Please review every step before you proceed, and do not skip the checks. If anything looks wrong, stop immediately and let me know.

whisper.wav (really whisper, close to the mic, not too loud)

Come a little closer, and keep your voice down. I want to tell you something, but it's a secret between us. Nobody else knows yet, so please don't say a word. Just listen quietly, and I will explain everything in a moment.

Only calm is required. Any missing emotion falls back to the calm voice.

3. Make the voice files

Use the same model you used for voice.safetensors (english_18m_2026-10). A voice file only works with the model it was made with.

python voice_studio.py make-voices --prompts-dir prompts/dhiraj --out-dir voices/dhiraj

To reuse your existing file as the calm voice, add --calm-from voice.safetensors, or copy it into voices/dhiraj/ yourself.

4. Speak
python voice_studio.py speak --voice-dir voices/dhiraj --text-file script.txt --out out/demo.wav

It prints the emotion it chose for every sentence, and saves two files: demo.wav (with ambience) and demo_dry.wav (voice only, so you can remix).

Choosing emotion yourself. Put a tag at the start of a sentence or paragraph:

[happy] We got the contract! [serious] But please read the terms carefully.

Or force one for everything with --emotion whisper.

Useful options

Option	What it does
--ambience fan / traffic / mix / none / auto	Background type. auto picks traffic if the text mentions road, street, bike, car and so on, otherwise fan.
--ambience-level -32	dB below the voice. Use -28 for more, -38 for less.
--ambience-file room.wav	Your own background recording, looped under the voice.
--room 0.10	Light room reflection. 0 turns it off.
--seed 7	Change it for a different variation of pauses and background.
--settings settings.json	Override per-emotion temp, loud and pause.
--classifier	Experimental, untested: a small text-emotion model used when the rules see no cue.

Example settings.json:

{"excited": {"temp": 0.8}, "whisper": {"loud": -8}}
5. Try the ambience alone
python voice_studio.py ambience-demo
python voice_studio.py selftest

ambience-demo writes fan, traffic and mix clips so you can judge them before using the model. selftest checks the audio chain without the model.

Tuning notes
Emotion quality comes from the prompts. If happy sounds flat, record it again with more energy.
Temperature (0.3 default) changes how varied the delivery is. Higher is more expressive but can make words less clear.
Emotion is guessed by simple word and punctuation rules, so it will miss subtle cases. Use tags where it matters.
Never record the prompts with background noise. Pocket TTS copies it. Add ambience afterwards.
For a new voice: make a new prompts/<name>/ folder, run make-voices, and use --voice-dir voices/<name>. The script doesn't change.
Pauses are added by the script because the model doesn't create them from text.
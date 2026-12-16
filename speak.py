from engine import PersonalVoice

# Loads model weights and voice profile locally (takes a few seconds once)
voice = PersonalVoice(".")

# Generate as many clips as you want while the model stays in RAM
voice.generate("Lorem ipsum is standard placeholder text used in graphic design, publishing, and web development to preview layouts, spacing, and typography without distracting viewers with readable words", "new1.wav")
print("Done!")
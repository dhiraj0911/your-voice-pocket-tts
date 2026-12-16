import json
import os
from collections.abc import Generator
from pathlib import Path
from threading import Event
import soundfile as sf
import yaml
from pocket_tts import TTSModel
from torch import Tensor

os.environ["HF_HUB_OFFLINE"] = "1"

class PersonalVoice:
    def __init__(self, package_dir, emotions_dir=None):
        self.package_dir = Path(package_dir).resolve()
        cfg = yaml.safe_load(
            (self.package_dir / "config_template.yaml").read_text(encoding="utf-8")
        )

        def resolve_paths(obj):
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if isinstance(v, str) and v.startswith("model/"):
                        obj[k] = str((self.package_dir / v).resolve())
                    else:
                        resolve_paths(v)
            elif isinstance(obj, list):
                for item in obj:
                    resolve_paths(item)

        resolve_paths(cfg)
        for asset in (
            cfg["weights_path"],
            cfg["flow_lm"]["lookup_table"]["tokenizer_path"],
            self.package_dir / "voice.safetensors",
        ):
            if not Path(asset).is_file():
                raise FileNotFoundError(f"Required local voice asset not found: {asset}")
        resolved_cfg = self.package_dir / "config_local.yaml"
        resolved_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        self.model = TTSModel.load_model(config=str(resolved_cfg))
        self.voice = self.model.get_state_for_audio_prompt(
            str(self.package_dir / "voice.safetensors")
        )
        self.emotion_voices = {}
        if emotions_dir is not None:
            self.emotion_voices = self._load_emotion_voices(emotions_dir)

    def _load_emotion_voices(self, emotions_dir):
        emotion_dir = Path(emotions_dir)
        if not emotion_dir.is_absolute():
            emotion_dir = self.package_dir / emotion_dir
        voices = {}
        for emotion in ("calm", "happy", "excited", "serious", "whisper"):
            prompt = emotion_dir / f"{emotion}.wav"
            if prompt.is_file():
                voices[emotion] = self.model.get_state_for_audio_prompt(str(prompt))
        return voices

    def generate(self, text, output_path="output.wav"):
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        audio = self.model.generate_audio(self.voice, text.strip())
        sf.write(output_path, audio.detach().cpu().numpy(), self.model.sample_rate)
        return output_path

    def stream(
        self, text: str, stop: Event | None = None, emotion: str | None = None
    ) -> Generator[Tensor, None, None]:
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        voice = (
            getattr(self, "emotion_voices", {}).get(emotion, self.voice)
            if emotion else self.voice
        )
        yield from self.model.generate_audio_stream(
            voice, text.strip(), copy_state=True, stop=stop
        )

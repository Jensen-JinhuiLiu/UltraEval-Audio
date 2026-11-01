"""UltraEval bridge for direct Qwen-template speech/text SFT checkpoints."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import re
from pathlib import Path
from typing import Any

from audio_evals.base import PromptStruct
from audio_evals.models.model import OfflineModel

ADAPTER_VERSION = "uea_taste_slm_qwen_template_v1"
_BUILD_LOCK = threading.Lock()


def _as_bool(value, name):
    if isinstance(value, bool): return value
    if str(value).lower() in {"1", "true", "yes", "on"}: return True
    if str(value).lower() in {"0", "false", "no", "off"}: return False
    raise ValueError(f"{name} must be boolean, got {value!r}")


def _audio_path(prompt: PromptStruct) -> str:
    paths = [content["value"] for turn in prompt for content in turn.get("contents", [])
             if content.get("type") == "audio"]
    text = [content["value"] for turn in prompt for content in turn.get("contents", [])
            if content.get("type") == "text"]
    if text or len(paths) != 1:
        raise ValueError("Qwen-template SLM requires exactly one audio-only direct-aqa prompt")
    return paths[0]


class QwenTemplateTasteSLM(OfflineModel):
    def __init__(self, config_path: str, gpu_id=None, sample_params=None, **overrides):
        super().__init__(is_chat=True, sample_params=sample_params)
        self.config_path = os.path.abspath(os.path.expandvars(config_path))
        self.gpu_id = gpu_id
        self.overrides = overrides
        self._models = self._cfg = self._events = self._events_by_audio = None
        self._audio_decoder = None
        self._lock = threading.Lock()

    def _build(self):
        if self._models is not None:
            return
        with _BUILD_LOCK:
            if self._models is not None:
                return
            import yaml
            cfg = yaml.safe_load(open(self.config_path, encoding="utf-8"))
            if cfg.get("adapter") != "taste_s_qwen_template":
                raise ValueError(f"{self.config_path}: expected taste_s_qwen_template")
            cfg = dict(cfg["config"])
            cfg.update(self.overrides)
            for key, value in list(cfg.items()):
                if isinstance(value, str):
                    cfg[key] = os.path.expandvars(value)
                if key.endswith(("_dir", "_path")) and isinstance(value, str):
                    cfg[key] = os.path.abspath(os.path.expandvars(value))
            if self.gpu_id is not None:
                visible = [value for value in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if value]
                cfg["device"] = f"cuda:{visible.index(str(self.gpu_id)) if str(self.gpu_id) in visible else self.gpu_id}"
            root = cfg["turnbased_eval_dir"]
            for path in (root, os.path.dirname(root)):
                if path not in sys.path:
                    sys.path.insert(0, path)
            from turnbased_eval.qwen_template_eval import load_models
            self._models = load_models(cfg["recipe_path"], cfg["ckpt_dir"], cfg["taste_s_tokenizer_dir"],
                                       cfg["qwen_model_dir"], cfg.get("device", "cuda:0"))
            event_path = os.environ.get("TASTE_USER_EVENTS_JSONL", "")
            alias = os.environ.get("TASTE_USER_EVENTS_DATASET", "")
            if not event_path or not alias:
                raise ValueError("set TASTE_USER_EVENTS_JSONL and TASTE_USER_EVENTS_DATASET")
            events, events_by_audio = {}, {}
            for line_no, line in enumerate(open(event_path, encoding="utf-8"), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("dataset_alias") != alias:
                    raise ValueError(f"event alias mismatch at line {line_no}")
                events[int(row["id"])] = row
                audio_name = row.get("audio_filename")
                if audio_name:
                    audio_name = os.path.basename(str(audio_name))
                    if audio_name in events_by_audio:
                        raise ValueError(f"duplicate event audio filename {audio_name!r}")
                    events_by_audio[audio_name] = row
            if not events:
                raise ValueError("no user events loaded")
            self._cfg, self._events, self._events_by_audio = cfg, events, events_by_audio

    def _build_audio_decoder(self):
        if self._audio_decoder is None:
            from turnbased_eval.qwen_template_eval import load_audio_decoder
            self._audio_decoder = load_audio_decoder(self._cfg["taste_s_tokenizer_dir"], self._cfg["device"])
        return self._audio_decoder

    def _inference(self, prompt: PromptStruct, **kwargs: Any) -> str:
        audio_name = os.path.basename(_audio_path(prompt))
        with self._lock:
            self._build()
            event = self._events_by_audio.get(audio_name)
            if event is None:
                try:
                    event = self._events[int(os.path.splitext(audio_name)[0])]
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"no cached user event for benchmark audio {audio_name!r}") from exc
            sample_id = int(event["id"])
            from turnbased_eval.qwen_template_eval import generate
            started = time.perf_counter()
            out = generate(self._models, event,
                           input_mode=self._cfg.get("input_mode", "asr_taste"),
                           max_new_tokens=int(self._cfg.get("max_new_tokens", 128)))
            synthesize_audio = _as_bool(self._cfg.get("synthesize_audio", False), "synthesize_audio")
            audio_path_out = None
            audio_meta = None
            if synthesize_audio:
                artifact_dir = self._cfg.get("artifact_dir")
                if not artifact_dir:
                    raise ValueError("artifact_dir is required when synthesize_audio=true")
                os.makedirs(artifact_dir, exist_ok=True)
                source_audio = str(event.get("audio_filename") or audio_name)
                audio_filename = Path(os.path.basename(source_audio)).name
                artifact_name = re.sub(r"[^A-Za-z0-9._-]+", "_", audio_filename).strip("._-")
                if not artifact_name:
                    raise ValueError(f"cannot derive a safe artifact directory from {source_audio!r}")
                run_dir = os.path.join(artifact_dir, artifact_name)
                os.makedirs(run_dir, exist_ok=True)
                if not out["text_ids"] or len(out["text_ids"]) != len(out["taste"]):
                    raise ValueError("generated text IDs and TASTE codes must be non-empty and token aligned")
                import numpy as np
                import soundfile as sf
                from turnbased_eval.decode_audio import decode_one
                decoder_model, decoder_config, _ = self._build_audio_decoder()
                speaker_path = str(self._cfg.get("speaker_embedding_npy", "") or "")
                speaker = np.load(speaker_path) if speaker_path else np.zeros(192, np.float32)
                wav, sample_rate, n_units, decoder_stats = decode_one(
                    decoder_model, decoder_config, out["text_ids"], out["taste"], speaker,
                    self._cfg["device"], int(self._cfg.get("unit_top_k", 25)),
                    float(self._cfg.get("unit_top_p", .8)), float(self._cfg.get("unit_temperature", 1.0)),
                    str(self._cfg.get("unit_decoder_mode", "non_streaming")),
                    int(self._cfg.get("max_unit_text_ratio", 25)))
                output_rate = int(self._cfg.get("output_sample_rate", sample_rate))
                if output_rate != sample_rate:
                    import librosa
                    wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=output_rate)
                audio_path_out = os.path.join(run_dir, "agent_generated.wav")
                sf.write(audio_path_out, wav, output_rate)
                with open(os.path.join(run_dir, "generation.json"), "w", encoding="utf-8") as handle:
                    json.dump(out, handle, ensure_ascii=False, indent=2)
                audio_meta = {"path": audio_path_out, "sample_rate": output_rate,
                              "native_sample_rate": sample_rate, "n_unit_tokens": int(n_units),
                              "decoder": decoder_stats, "speaker_embedding": speaker_path or "zero_192d_generic"}
                with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as handle:
                    json.dump({"sample_id": sample_id, "input_mode": out["input_mode"],
                               "predicted_text": out["text"], "audio": audio_meta},
                              handle, ensure_ascii=False, indent=2)
        return json.dumps({"text": out["text"], "status": "ok", "sample_id": sample_id,
                           "adapter_version": ADAPTER_VERSION, "finish_reason": out["finish_reason"],
                           "input_mode": out["input_mode"], "prompt_length": out["prompt_length"],
                           "elapsed_sec": round(time.perf_counter() - started, 4),
                           "audio_filename": event.get("audio_filename", audio_name),
                           "audio": audio_path_out, "audio_synthesis": audio_meta}, ensure_ascii=False)

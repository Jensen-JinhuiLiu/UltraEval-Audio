"""UltraEval bridge for direct Qwen-template speech/text SFT checkpoints."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any

from audio_evals.base import PromptStruct
from audio_evals.models.model import OfflineModel

ADAPTER_VERSION = "uea_taste_slm_qwen_template_v1"
_BUILD_LOCK = threading.Lock()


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
        self._models = self._cfg = self._events = None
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
            events = {}
            for line_no, line in enumerate(open(event_path, encoding="utf-8"), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("dataset_alias") != alias:
                    raise ValueError(f"event alias mismatch at line {line_no}")
                events[int(row["id"])] = row
            if not events:
                raise ValueError("no user events loaded")
            self._cfg, self._events = cfg, events

    def _inference(self, prompt: PromptStruct, **kwargs: Any) -> str:
        sample_id = int(os.path.splitext(os.path.basename(_audio_path(prompt)))[0])
        with self._lock:
            self._build()
            if sample_id not in self._events:
                raise ValueError(f"no cached user event for benchmark row {sample_id}")
            from turnbased_eval.qwen_template_eval import generate
            started = time.perf_counter()
            out = generate(self._models, self._events[sample_id],
                           input_mode=self._cfg.get("input_mode", "asr_taste"),
                           max_new_tokens=int(self._cfg.get("max_new_tokens", 128)))
        return json.dumps({"text": out["text"], "status": "ok", "sample_id": sample_id,
                           "adapter_version": ADAPTER_VERSION, "finish_reason": out["finish_reason"],
                           "input_mode": out["input_mode"], "prompt_length": out["prompt_length"],
                           "elapsed_sec": round(time.perf_counter() - started, 4)}, ensure_ascii=False)

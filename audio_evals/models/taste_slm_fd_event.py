"""UltraEval-Audio adapter for the event-sequence full-duplex TASTE-S SLM (INV-013).

ADDED BY US. A thin bridge: all model-side behaviour (user-event serialization, speak-head ticks,
agent generation, MODEL-TOK-015 speech decoding) lives in
``full_streaming_taste_s_training/train_slm/evaluation/full_duplex_eval/fd_event_generate.py``
(``load_models`` once, ``run_one`` per sample).

Input: the benchmark audio identifies the sample; the model input is its precomputed user event
(``TASTE_USER_EVENTS_JSONL``, built by ``fd_event_oab_events.py`` from the Unified streaming-ASR
commit units encoded with MODEL-TOK-015), looked up by audio file name and checked against
``TASTE_USER_EVENTS_DATASET``. No benchmark text reaches the model.

Protocol: ``turn_mode`` from the config. ``logged`` (researcher decision 2026-11-28, EVAL-SLM-135/136):
the whole question is fed; speak-head firings inside it are logged only; after it, ``<sil>`` ticks
until p(speak) > 0.5 or 10 ticks, then ``<spk>`` is forced; greedy answer up to 80 words.
``knowledge`` (setting 1, 2026-11-30): ``<spk>`` right after the question. ``deploy`` (setting 2):
the first firing anywhere starts the answer there. Output is a JSON string with ``text`` (S2T) and, for the
S2S profile, ``audio`` (the agent answer alone).
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from typing import Any

from audio_evals.base import PromptStruct
from audio_evals.models.model import OfflineModel
from audio_evals.models.taste_slm_turnbased import _audio_path_from_prompt, _local_cuda_device

logger = logging.getLogger(__name__)
ADAPTER_VERSION = "uea_taste_slm_fd_event_adapter_v3"   # v2: turn_mode (knowledge / deploy); v3: user_punct
_BUILD_LOCK = threading.Lock()


class FullDuplexEventTasteSLM(OfflineModel):
    def __init__(self, config_path: str, gpu_id=None, sample_params=None, **overrides):
        super().__init__(is_chat=True, sample_params=sample_params)
        self.config_path = os.path.abspath(os.path.expandvars(config_path))
        self.gpu_id, self.overrides = gpu_id, overrides
        self._cfg: dict[str, Any] | None = None
        self._models = None
        self._lock = threading.Lock()
        self._events_path = os.path.expandvars(os.environ.get("TASTE_USER_EVENTS_JSONL", "").strip())
        self._events_dataset = os.environ.get("TASTE_USER_EVENTS_DATASET", "").strip()
        self._events = None

    def _build(self):
        if self._models is None:
            with _BUILD_LOCK:
                if self._models is None:
                    self._build_locked()
        return self._models

    def _build_locked(self):
        import yaml
        with open(self.config_path, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        if raw.get("adapter") != "taste_s_fd_event":
            raise ValueError(f"{self.config_path}: expected adapter 'taste_s_fd_event'")
        cfg = {k: (os.path.expandvars(v) if isinstance(v, str) else v) for k, v in raw["config"].items()}
        cfg.update(self.overrides)
        for key in ("fd_eval_dir", "ckpt_dir", "decoder_tokenizer_dir", "qwen_model_dir"):
            if not cfg.get(key) or "$" in str(cfg[key]) or not os.path.isdir(cfg[key]):
                raise ValueError(f"{key} must be an existing directory, got {cfg.get(key)!r}")
        if self.gpu_id is not None:
            cfg["device"] = _local_cuda_device(self.gpu_id)
        if cfg["fd_eval_dir"] not in sys.path:
            sys.path.insert(0, cfg["fd_eval_dir"])
        import fd_event_generate
        self._gen = fd_event_generate
        self._models = fd_event_generate.load_models(
            cfg["ckpt_dir"], cfg["decoder_tokenizer_dir"], cfg["qwen_model_dir"], cfg.get("device", "cuda:0"),
            cfg.get("recipe_path") or None, cfg.get("slm_tokenizer_dir") or None)
        self._cfg = cfg
        logger.info("FD event TASTE-SLM loaded from %s", cfg["ckpt_dir"])

    def _load_events(self):
        if self._events is not None:
            return self._events
        if not self._events_path or not os.path.isfile(self._events_path):
            raise FileNotFoundError(f"TASTE_USER_EVENTS_JSONL must name the FD event file, got {self._events_path!r}")
        if not self._events_dataset:
            raise ValueError("TASTE_USER_EVENTS_DATASET must match the benchmark alias")
        by_name = {}
        with open(self._events_path, encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("dataset_alias") != self._events_dataset:
                    raise ValueError(f"event dataset mismatch at line {line_no}: {row.get('dataset_alias')!r}")
                name = os.path.basename(str(row["audio_filename"]))
                if name in by_name:
                    raise ValueError(f"duplicate event audio file name {name!r}")
                by_name[name] = row
        ids = sorted(int(r["id"]) for r in by_name.values())
        if ids != list(range(len(ids))):
            raise ValueError("event ids must be contiguous benchmark row indices from zero")
        self._events = by_name
        logger.info("Loaded %d FD user events from %s", len(by_name), self._events_path)
        return by_name

    def _inference(self, prompt: PromptStruct, **kwargs) -> str:
        audio_path = _audio_path_from_prompt(prompt)
        audio_name = os.path.basename(audio_path)
        event = self._load_events().get(audio_name)
        if event is None:
            raise ValueError(f"no FD user event for {audio_name!r} in {self._events_path}")
        with self._lock:
            models = self._build()
            cfg = self._cfg
            synth = bool(cfg.get("synthesize_audio", False))
            cleanup = None
            if synth and cfg.get("artifact_dir"):
                safe = re.sub(r"[^A-Za-z0-9._-]+", "_", audio_name).strip("._-")
                run_dir = os.path.join(cfg["artifact_dir"], safe)
            else:
                cleanup = tempfile.TemporaryDirectory(prefix="taste_fd_event_")
                run_dir = cleanup.name
            started = time.perf_counter()
            try:
                result, gen = self._gen.run_one(
                    models, event, run_dir, skip_audio=not synth,
                    output_sample_rate=int(cfg.get("output_sample_rate", 24000)),
                    gen_kwargs={"max_ticks": int(cfg.get("max_ticks", 10)),
                                "spk_logit_threshold": float(cfg.get("spk_logit_threshold", 0.0)),
                                "max_words": int(cfg.get("max_words", 80)), "greedy": bool(cfg.get("greedy", True)),
                                "eob_logit_bias": float(cfg.get("eob_logit_bias", 0.0)),
                                "turn_mode": str(cfg.get("turn_mode", "logged")),
                                "user_punct": str(cfg.get("user_punct", "keep"))},
                    audio_kwargs={"unit_decoder_mode": cfg.get("unit_decoder_mode", "interleaved"),
                                  "top_k": int(cfg.get("unit_top_k", 25)), "top_p": float(cfg.get("unit_top_p", 0.8)),
                                  "temperature": float(cfg.get("unit_temperature", 1.0)),
                                  "max_unit_text_ratio": int(cfg.get("max_unit_text_ratio", 25)),
                                  "phase2_fill": cfg.get("unit_phase2_fill", "skip"),
                                  "align_task": bool(cfg.get("unit_align_task", True))})
            finally:
                if cleanup is not None:
                    cleanup.cleanup()
        text = str(gen["text"]).strip()
        out = {"text": text, "status": "ok" if text else "empty", "sample_id": int(event["id"]),
               "audio_path": audio_path, "adapter_version": ADAPTER_VERSION, "protocol_version": result["protocol"],
               "finish_reason": "max_words" if gen["forced_eob"] else "eob", "forced_eob": gen["forced_eob"],
               "n_predicted_text_tokens": len(gen["text_ids"]), "asr_transcript": event.get("asr_text", ""),
               "input_text_source": "unified_streaming_commit_units_tok015",
               "turn_taking": {k: v for k, v in gen["turn_taking"].items()
                               if k not in ("in_question_decisions", "after_question")},
               "after_question_spk_logits": [d["spk_logit"] for d in gen["turn_taking"]["after_question"]],
               "elapsed_sec": round(time.perf_counter() - started, 4)}
        if synth:
            wav = os.path.join(run_dir, "agent_generated.wav")
            out.update(audio=wav, audio_synthesis={**result["audio"], "path": wav, "generation_dir": run_dir})
        return json.dumps(out, ensure_ascii=False)

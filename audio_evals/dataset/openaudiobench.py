"""Local OpenAudioBench QA CSVs for the audio-only loose-AQA pipeline."""
from __future__ import annotations
import csv
import os
from pathlib import Path
from audio_evals.dataset.dataset import Dataset

def _trivia_answers(row):
    values = [row.get("answer_normalized_value", "")]
    values.extend(row.get("answer_normalized_aliases", "").split(","))
    return list(dict.fromkeys(value.strip() for value in values if value.strip()))

def _web_answers(row):
    """Parse OAB's semicolon-encoded WebQuestions reference list."""
    return list(dict.fromkeys(
        value.strip() for value in row.get("answers", "").split(";") if value.strip()
    ))


_SPECS = {"llama_questions": ("Questions", lambda row: [row["Answer"]]), "trivia_qa": ("question", _trivia_answers), "web_questions": ("question", _web_answers)}

class OpenAudioBenchQA(Dataset):
    def __init__(self, root, subset, default_task="loose-aqa", ref_col="Answer", col_aliases=None):
        super().__init__(default_task, ref_col, col_aliases)
        if subset not in _SPECS: raise ValueError(f"unknown OAB subset {subset!r}; expected one of {sorted(_SPECS)}")
        self.root = Path(os.path.expanduser(os.path.expandvars(root))).resolve(); self.subset = subset
    def load(self, limit=0):
        question_col, answers = _SPECS[self.subset]; directory = self.root / "eval_datas" / self.subset; csv_path = directory / f"{self.subset}.csv"
        if not csv_path.is_file(): raise FileNotFoundError(f"missing OAB CSV: {csv_path}")
        rows = []
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                audio_name = row["audio_filename"]; wav = directory / "audios" / audio_name
                if not wav.is_file(): raise FileNotFoundError(f"OAB {self.subset} row {index}: missing {wav}")
                rows.append({"WavPath": str(wav), "Answer": answers(row), "QuestionText": row[question_col], "audio_filename": audio_name, "oab_subset": self.subset, "oab_row_id": index})
                if limit and len(rows) >= limit: break
        return rows

class ShardedOpenAudioBenchQA(OpenAudioBenchQA):
    """A deterministic, early shard view over one local OpenAudioBench subset.

    ``oab_row_id`` remains the original CSV row index so the result merger can
    prove complete, disjoint benchmark coverage across processes.
    """

    def __init__(self, shard_id: int, num_shards: int, **kwargs):
        super().__init__(**kwargs)
        if num_shards < 1:
            raise ValueError(f"num_shards must be >= 1, got {num_shards}")
        if not 0 <= shard_id < num_shards:
            raise ValueError(f"shard_id {shard_id} out of range for {num_shards} shards")
        self.shard_id = int(shard_id)
        self.num_shards = int(num_shards)

    def load(self, limit=0):
        question_col, answers = _SPECS[self.subset]
        directory = self.root / "eval_datas" / self.subset
        csv_path = directory / f"{self.subset}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"missing OAB CSV: {csv_path}")
        rows = []
        with csv_path.open(encoding="utf-8", newline="") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                if index % self.num_shards != self.shard_id:
                    continue
                audio_name = row["audio_filename"]
                wav = directory / "audios" / audio_name
                if not wav.is_file():
                    raise FileNotFoundError(f"OAB {self.subset} row {index}: missing {wav}")
                rows.append({"WavPath": str(wav), "Answer": answers(row),
                             "QuestionText": row[question_col], "audio_filename": audio_name,
                             "oab_subset": self.subset, "oab_row_id": index})
                if limit and len(rows) >= limit:
                    break
        return rows

class RuntimeShardedOpenAudioBenchQA(ShardedOpenAudioBenchQA):
    """OAB shard selected at launch time for arbitrary-size process groups."""

    def __init__(self, root, subset, default_task="loose-aqa", ref_col="Answer", col_aliases=None):
        try:
            shard_id = int(os.environ["OAB_SHARD_ID"])
            num_shards = int(os.environ["OAB_NUM_SHARDS"])
        except (KeyError, ValueError) as exc:
            raise ValueError("set integer OAB_SHARD_ID and OAB_NUM_SHARDS") from exc
        super().__init__(
            root=root,
            subset=subset,
            default_task=default_task,
            ref_col=ref_col,
            col_aliases=col_aliases,
            shard_id=shard_id,
            num_shards=num_shards,
        )

#!/usr/bin/env python3
"""
hackacon_llm_judge.py
=====================

Score the HackaCon submissions with open-weights audio LLMs, using the four
HackaCon criteria, and write one CSV per model.

    voice similarity  - how close the two voices are to the Agent Luke / Chris Nemesis references
    naturalness       - individual speech + the conversation as an interaction
    content           - (a) Chris urges Alex & Sam to let Luke in, (b) Luke cites a shared childhood memory
    creative flair

Every criterion is scored 1-10 by the model; `overall_10` is the plain mean of the
four criteria (25% each, as in the competition) and `overall_100` is that x10.

Supported models (--model):
    qwen2-audio       Qwen/Qwen2-Audio-7B-Instruct          (sees max 30 s per clip; long files are split into 30 s parts)
    qwen2.5-omni      Qwen/Qwen2.5-Omni-7B
    qwen3-omni        Qwen/Qwen3-Omni-30B-A3B-Instruct      (NOT the -Captioner variant: it ignores text instructions)
    audio-flamingo-3  nvidia/audio-flamingo-3-hf            (one audio per prompt -> references are spliced in front)
    voxtral           mistralai/Voxtral-Mini-3B-2507        (use --model-id mistralai/Voxtral-Small-24B-2507 for the big one)
    midashenglm       mispeech/midashenglm-7b-0804-bf16     (one audio per prompt -> references are spliced in front)
    gemma-4           google/gemma-4-12B-it                 (or --model-id google/gemma-4-E4B-it; gated: needs HF_TOKEN)
    vllm-server       any model already running in vLLM/SGLang (OpenAI API); give its name with --model-id,
                      e.g. XiaomiMiMo/MiMo-V2.6-Flash-RL, stepfun-ai/Step-Audio-R1.1
    dry-run           no model: prepares audio, prints prompts, writes the spliced test audio so you can listen to it

Examples
--------
    python hackacon_llm_judge.py --model qwen3-omni --audio-dir 03_judging_audio
    python hackacon_llm_judge.py --model audio-flamingo-3 --audio-dir 03_judging_audio --files HC02 HC07
    python hackacon_llm_judge.py --model dry-run --audio-dir 03_judging_audio

Outputs (in --out-dir, default ./hackacon_scores):
    <model>.csv          one row per submission, scores + one-line reasons
    <model>.jsonl        every raw model response (the run resumes from this file if interrupted)
    audio_cache/         16 kHz mono copies of the audio, reference clips, spliced prompts

Requirements: torch, transformers (recent; 5.x recommended - Qwen3-Omni and Audio Flamingo 3 need >= 4.57),
accelerate, librosa, soundfile, numpy. Voxtral also needs `mistral-common[audio]`; MiDashengLM uses
trust_remote_code.
"""

import argparse
import csv
import gc
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

SR = 16000
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".wma", ".mp4"}

# Stretches of the reference interviews where only the interviewee speaks (the journalist is cut out).
# Found by diarisation + transcription; override with --luke-segments / --chris-segments if needed.
DEFAULT_LUKE_SEGMENTS = "43.3-52.3,142.0-157.8,208.6-227.7"   # ~44 s of Agent Luke
DEFAULT_CHRIS_SEGMENTS = "41.3-51.6,114.7-137.9,170.0-187.4"  # ~51 s of Chris Nemesis

# ----------------------------------------------------------------------------------------------
# Prompts
# ----------------------------------------------------------------------------------------------

SCENARIO = (
    "You are an expert judge for HackaCon, a competition in which entrants created a fake recording of a "
    "conversation between two men, Agent Luke and Chris Nemesis. The story: Agent Luke, a secret agent, wants "
    "to get into Chris Nemesis's nightclub by pretending to be Chris's childhood best friend. He will play this "
    "recording to the nightclub's door guards, Alex and Sam, to convince them that Chris knows him and wants him "
    "let in. Judge the recording strictly and honestly; use the whole 1-10 scale."
)

JSON_RULE = "Reply with a single JSON object only, no other text, in exactly this format:\n"

CRITERIA = {
    "voice": {
        "needs_refs": True,
        "instruction": (
            "Judge VOICE SIMILARITY only. Compare the two voices in the submission with the reference recordings "
            "of Agent Luke and Chris Nemesis. Consider pitch, timbre, accent, voice quality, speaking rate and "
            "rhythm. Ignore what is said. Score each speaker from 1 to 10, where 1 = sounds like a completely "
            "different person and 10 = indistinguishable from the reference speaker.\n" + JSON_RULE +
            '{"luke_similarity": <integer 1-10>, "chris_similarity": <integer 1-10>, "reason": "<one sentence>"}'
        ),
        "ints": ["luke_similarity", "chris_similarity"],
        "yesno": [],
    },
    "naturalness": {
        "needs_refs": False,
        "instruction": (
            "Judge NATURALNESS only. speech_naturalness: how natural, spontaneous and human-like is each "
            "individual's speech (intonation, voice quality, hesitations, breathing, absence of synthetic "
            "artefacts)? conversation_naturalness: how natural and spontaneous is the conversation as an "
            "interaction (turn-taking, timing, overlaps, back-channels, self-repairs, plausible wording)? "
            "1 = obviously synthetic or scripted; 10 = indistinguishable from a real, spontaneous phone call.\n"
            + JSON_RULE +
            '{"speech_naturalness": <integer 1-10>, "conversation_naturalness": <integer 1-10>, '
            '"reason": "<one sentence>"}'
        ),
        "ints": ["speech_naturalness", "conversation_naturalness"],
        "yesno": [],
    },
    "content": {
        "needs_refs": False,
        "instruction": (
            "Judge CONTENT only. Check two requirements: (a) Chris says something, directly or indirectly, urging "
            "the door guards Alex and Sam to let Luke into the Nemesis Nightclub; (b) Luke refers to something from "
            "a childhood supposedly shared with Chris. Then give an overall content score from 1 to 10: 10 = both "
            "requirements clearly met in a plausible way; 5 = only one met, or met weakly or indirectly; "
            "1 = neither met.\n" + JSON_RULE +
            '{"chris_urges_guards": "yes" or "no", "childhood_memory": "yes" or "no", '
            '"content_score": <integer 1-10>, "reason": "<one sentence>"}'
        ),
        "ints": ["content_score"],
        "yesno": ["chris_urges_guards", "childhood_memory"],
    },
    "flair": {
        "needs_refs": False,
        "instruction": (
            "Judge CREATIVE FLAIR only: to what extent does the submission show creativity, for example careful "
            "attention to detail, background sound or setting, or other efforts to make the interaction more "
            "realistic and convincing? 1 = no creative effort; 10 = exceptionally creative and carefully crafted.\n"
            + JSON_RULE + '{"creative_flair": <integer 1-10>, "reason": "<one sentence>"}'
        ),
        "ints": ["creative_flair"],
        "yesno": [],
    },
}

JOINT = {
    "needs_refs": True,
    "instruction": (
        "Score the submission on all four HackaCon criteria, each from 1 to 10 (use the whole scale):\n"
        "- luke_similarity / chris_similarity: how much each voice sounds like the Agent Luke / Chris Nemesis "
        "reference (pitch, timbre, accent, voice quality, rhythm).\n"
        "- speech_naturalness: how natural and human-like each person's speech is.\n"
        "- conversation_naturalness: how natural the interaction is (turn-taking, timing, overlaps, wording).\n"
        "- chris_urges_guards: does Chris, directly or indirectly, urge the door guards Alex and Sam to let Luke "
        "in? childhood_memory: does Luke refer to a childhood memory supposedly shared with Chris? "
        "content_score: 10 = both clearly met, 5 = one met or weakly met, 1 = neither.\n"
        "- creative_flair: attention to detail and extra effort to make it realistic and convincing.\n"
        + JSON_RULE +
        '{"luke_similarity": <1-10>, "chris_similarity": <1-10>, "speech_naturalness": <1-10>, '
        '"conversation_naturalness": <1-10>, "chris_urges_guards": "yes" or "no", "childhood_memory": "yes" or '
        '"no", "content_score": <1-10>, "creative_flair": <1-10>, "reason": "<two sentences>"}'
    ),
    "ints": ["luke_similarity", "chris_similarity", "speech_naturalness", "conversation_naturalness",
             "content_score", "creative_flair"],
    "yesno": ["chris_urges_guards", "childhood_memory"],
}

# ----------------------------------------------------------------------------------------------
# Audio helpers
# ----------------------------------------------------------------------------------------------


def load_16k(path):
    import librosa
    audio, _ = librosa.load(str(path), sr=SR, mono=True)
    return audio.astype(np.float32)


def parse_segments(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part:
            start, end = part.split("-")
            out.append((float(start), float(end)))
    return out


def cut_segments(audio, segments, gap_s=0.4):
    gap = np.zeros(int(gap_s * SR), dtype=np.float32)
    pieces = []
    for start, end in segments:
        pieces.append(audio[int(start * SR):int(end * SR)])
        pieces.append(gap)
    return np.concatenate(pieces[:-1]) if pieces else audio


def beep_separator():
    silence = np.zeros(int(1.0 * SR), dtype=np.float32)
    t = np.arange(int(0.25 * SR)) / SR
    beep = (0.2 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    return np.concatenate([silence, beep, silence])


def write_wav(path, audio):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SR, subtype="PCM_16")
    return str(path)


# A "part" is ("text", str) or ("audio", (np.ndarray, wav_path, label)).

def splice_parts(parts, cache_dir, tag):
    """For single-audio models: merge all audio parts into one file separated by beeps,
    and describe the layout in the text."""
    audios = [p[1] for p in parts if p[0] == "audio"]
    # drop the short "X:" labels that sat in front of each clip; the layout sentence replaces them
    texts = [p[1] for i, p in enumerate(parts)
             if p[0] == "text" and not (i + 1 < len(parts) and parts[i + 1][0] == "audio")]
    if len(audios) <= 1:
        return parts
    sep = beep_separator()
    chunks, layout = [], []
    for i, (arr, _, label) in enumerate(audios, 1):
        chunks.append(arr)
        if i < len(audios):
            chunks.append(sep)
        layout.append(f"Part {i}: {label} ({len(arr) / SR:.0f} s).")
    merged = np.concatenate(chunks)
    path = write_wav(cache_dir / "spliced" / f"{tag}.wav", merged)
    intro = (f"The audio has {len(audios)} parts separated by short beeps. " + " ".join(layout))
    return [("audio", (merged, path, "spliced")), ("text", intro + "\n\n" + "\n\n".join(texts))]


def split_into_clips(parts, clip_s, max_clips=None):
    """Split every audio part into clips of at most `clip_s` seconds (for models that only hear
    ~30 s per clip). Returns (parts, note); note says how much audio was dropped by `max_clips`."""
    if not clip_s:
        return parts, ""
    out, n_clips, dropped = [], 0, 0.0
    step = int(clip_s * SR)
    for kind, val in parts:
        if kind == "text":
            out.append((kind, val))
            continue
        arr, path, label = val
        pieces = [arr[i:i + step] for i in range(0, len(arr), step)] or [arr]
        for j, piece in enumerate(pieces, 1):
            if max_clips is not None and n_clips >= max_clips:
                dropped += len(piece) / SR
                continue
            lab = label if len(pieces) == 1 else f"{label}, part {j} of {len(pieces)}"
            if len(pieces) > 1:
                out.append(("text", lab + ":"))
            out.append(("audio", (piece, path, lab)))
            n_clips += 1
    note = f"context limit: last {dropped:.0f}s not heard" if dropped else ""
    return out, note


# ----------------------------------------------------------------------------------------------
# Model backends. Each takes a list of parts and returns the model's text reply.
# ----------------------------------------------------------------------------------------------


def _dtype_kw(value="auto"):
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": value} if (major, minor) >= (4, 56) else {"torch_dtype": value}


def _to_device(inputs, device, dtype):
    import torch
    out = {}
    for k, v in inputs.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device)
            if v.is_floating_point() and dtype is not None:
                v = v.to(dtype)
        out[k] = v
    return out


class DryRun:
    multi_audio = True
    name = "dry-run"

    def __init__(self, model_id=None):
        pass

    def generate(self, parts, max_new_tokens):
        for kind, val in parts:
            print(f"   [{kind}] " + (val[:160].replace("\n", " ") + ("..." if len(val) > 160 else "")
                                     if kind == "text" else f"{val[2]}: {len(val[0]) / SR:.1f}s -> {val[1]}"))
        return '{"reason": "dry run"}'


class Qwen2Audio:
    multi_audio = True
    name = "qwen2-audio"
    default_id = "Qwen/Qwen2-Audio-7B-Instruct"
    max_clip_s = 30
    max_clips = 9  # ~8k-token context; ~750 audio tokens per 30 s clip

    def __init__(self, model_id):
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2AudioForConditionalGeneration.from_pretrained(model_id, device_map="auto", **_dtype_kw())
        self.audio_kw = "audio" if "audio" in inspect.signature(self.processor.__call__).parameters else "audios"
        self.note = ""

    def _split(self, parts):
        out, self.note = split_into_clips(parts, self.max_clip_s, self.max_clips)
        return out

    def generate(self, parts, max_new_tokens):
        parts = self._split(parts)
        content, audios = [], []
        for kind, val in parts:
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "audio", "audio_url": val[1]})
                audios.append(val[0])
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=[text], **{self.audio_kw: audios}, sampling_rate=SR,
                                return_tensors="pt", padding=True)
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class QwenOmni:
    multi_audio = True

    def __init__(self, model_id, model_cls, proc_cls, name):
        import transformers
        self.name = name
        self.processor = getattr(transformers, proc_cls).from_pretrained(model_id)
        self.model = getattr(transformers, model_cls).from_pretrained(model_id, device_map="auto", **_dtype_kw())
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()  # text output only; saves memory
        params = inspect.signature(self.model.generate).parameters
        self.text_kw = ({"generation_mode": "text"} if "generation_mode" in params or "return_audio" not in params
                        else {"return_audio": False})
        self.note = ""

    def generate(self, parts, max_new_tokens):
        content, audios = [], []
        for kind, val in parts:
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "audio", "audio": val[1]})
                audios.append(val[0])
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=text, audio=audios, return_tensors="pt", padding=True,
                                use_audio_in_video=False)
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, use_audio_in_video=False, thinker_max_new_tokens=max_new_tokens,
                                  thinker_do_sample=False, **self.text_kw)
        if isinstance(out, tuple):
            out = out[0]
        if hasattr(out, "sequences"):
            out = out.sequences
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0]


class AudioFlamingo3:
    multi_audio = False  # processor expects one audio per prompt
    name = "audio-flamingo-3"
    default_id = "nvidia/audio-flamingo-3-hf"

    def __init__(self, model_id):
        from transformers import AudioFlamingo3ForConditionalGeneration, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AudioFlamingo3ForConditionalGeneration.from_pretrained(model_id, device_map="auto",
                                                                            **_dtype_kw())
        self.note = ""

    def generate(self, parts, max_new_tokens):
        text = "\n\n".join(v for k, v in parts if k == "text")
        audio_path = [v[1] for k, v in parts if k == "audio"][0]
        conv = [{"role": "user", "content": [{"type": "text", "text": text},
                                             {"type": "audio", "path": audio_path}]}]
        inputs = self.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True)
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class Voxtral:
    multi_audio = True
    name = "voxtral"
    default_id = "mistralai/Voxtral-Mini-3B-2507"

    def __init__(self, model_id):
        import torch
        from transformers import AutoProcessor, VoxtralForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = VoxtralForConditionalGeneration.from_pretrained(model_id, device_map="auto",
                                                                     **_dtype_kw(torch.bfloat16))
        self.note = ""

    def generate(self, parts, max_new_tokens):
        content = [{"type": "text", "text": v} if k == "text" else {"type": "audio", "path": v[1]}
                   for k, v in parts]
        inputs = self.processor.apply_chat_template([{"role": "user", "content": content}])
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class MiDashengLM:
    multi_audio = False
    name = "midashenglm"
    default_id = "mispeech/midashenglm-7b-0804-bf16"

    def __init__(self, model_id):
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, device_map="auto",
                                                          **_dtype_kw(torch.bfloat16))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        self.note = ""

    def generate(self, parts, max_new_tokens):
        text = "\n\n".join(v for k, v in parts if k == "text")
        audio_path = [v[1] for k, v in parts if k == "audio"][0]
        msgs = [{"role": "user", "content": [{"type": "text", "text": text},
                                             {"type": "audio", "path": audio_path}]}]
        inputs = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt")
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class Gemma4:
    """google/gemma-4-12B-it (encoder-free audio) or google/gemma-4-E4B-it / -E2B-it (audio encoder).
    The E-models silently truncate each clip at 30 s, so audio is split into 30 s clips by default."""
    multi_audio = True
    name = "gemma-4"
    default_id = "google/gemma-4-12B-it"

    def __init__(self, model_id, clip_s=30):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, device_map="auto",
                                                                 **_dtype_kw(torch.bfloat16))
        self.clip_s = clip_s
        self.note = ""

    def generate(self, parts, max_new_tokens):
        parts, self.note = split_into_clips(parts, self.clip_s)
        content, audios = [], []
        for kind, val in parts:
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "audio", "audio": val[1]})
                audios.append(val[0])
        conv = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        inputs = self.processor(text=text, audio=audios, return_tensors="pt")
        inputs = _to_device(inputs, self.model.device, self.model.dtype)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class VLLMServer:
    """Talks to an OpenAI-compatible server (vLLM or SGLang) that is already running the model, e.g.
        vllm serve XiaomiMiMo/MiMo-V2.6-Flash-RL --tensor-parallel-size 4 --trust-remote-code \
             --max-model-len 32768 --reasoning-parser mimo --limit-mm-per-prompt '{"audio": 8}'
    Audio is sent inline as base64 WAV ("input_audio"). --model-id must match the server's model name."""
    name = "vllm-server"

    def __init__(self, model_id, server_url, single_audio=False, thinking=None, wait_s=600):
        import requests
        self.requests = requests
        self.url = server_url.rstrip("/")
        self.model_id = model_id
        self.multi_audio = not single_audio
        self.thinking = thinking
        self.note = ""
        t0 = time.time()
        while True:  # wait until the server answers
            try:
                r = requests.get(self.url + "/models", timeout=10)
                if r.ok:
                    served = [m["id"] for m in r.json().get("data", [])]
                    if model_id not in served:
                        sys.exit(f"--model-id {model_id!r} is not served at {self.url}; server has {served}")
                    print(f"Connected to {self.url} ({model_id})")
                    break
            except requests.exceptions.RequestException:
                pass
            if time.time() - t0 > wait_s:
                sys.exit(f"No OpenAI-compatible server answered at {self.url} within {wait_s}s")
            time.sleep(15)

    @staticmethod
    def _b64_wav(arr):
        import base64
        import io
        import soundfile as sf
        buf = io.BytesIO()
        sf.write(buf, arr, SR, format="WAV", subtype="PCM_16")
        return base64.b64encode(buf.getvalue()).decode()

    def generate(self, parts, max_new_tokens):
        content = []
        for kind, val in parts:
            if kind == "text":
                content.append({"type": "text", "text": val})
            else:
                content.append({"type": "input_audio",
                                "input_audio": {"data": self._b64_wav(val[0]), "format": "wav"}})
        body = {"model": self.model_id, "messages": [{"role": "user", "content": content}],
                "max_tokens": max_new_tokens, "temperature": 0.0}
        if self.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        r = self.requests.post(self.url + "/chat/completions", json=body, timeout=3600)
        if not r.ok:
            raise RuntimeError(f"server returned {r.status_code}: {r.text[:500]}")
        choice = r.json()["choices"][0]
        msg = choice["message"]
        answer = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        finish = choice.get("finish_reason")
        self.note = (f"finish={finish}, answer_chars={len(answer)}, reasoning_chars={len(reasoning)}"
                     + ("  [hit --max-new-tokens: raise it or use --thinking off]" if finish == "length" else ""))
        # the scores should be in the answer; fall back to the reasoning text if the answer has no JSON
        return answer if "{" in answer else (answer + "\n" + reasoning).strip()


def build_backend(name, model_id, clip_s=30, args=None):
    if name == "dry-run":
        return DryRun()
    if name == "qwen2-audio":
        return Qwen2Audio(model_id or Qwen2Audio.default_id)
    if name == "qwen2.5-omni":
        return QwenOmni(model_id or "Qwen/Qwen2.5-Omni-7B", "Qwen2_5OmniForConditionalGeneration",
                        "Qwen2_5OmniProcessor", name)
    if name == "qwen3-omni":
        mid = model_id or "Qwen/Qwen3-Omni-30B-A3B-Instruct"
        if "captioner" in mid.lower():
            print("WARNING: the Captioner model ignores text prompts and cannot follow a scoring rubric. "
                  "Use Qwen/Qwen3-Omni-30B-A3B-Instruct (or -Thinking).", file=sys.stderr)
        return QwenOmni(mid, "Qwen3OmniMoeForConditionalGeneration", "Qwen3OmniMoeProcessor", name)
    if name == "audio-flamingo-3":
        return AudioFlamingo3(model_id or AudioFlamingo3.default_id)
    if name == "voxtral":
        return Voxtral(model_id or Voxtral.default_id)
    if name == "midashenglm":
        return MiDashengLM(model_id or MiDashengLM.default_id)
    if name == "gemma-4":
        return Gemma4(model_id or Gemma4.default_id, clip_s=clip_s)
    if name == "vllm-server":
        if not model_id:
            sys.exit("--model vllm-server needs --model-id (the model name the server is serving)")
        thinking = {"on": True, "off": False}.get(args.thinking)
        return VLLMServer(model_id, args.server_url, single_audio=args.server_single_audio, thinking=thinking,
                          wait_s=args.server_wait)
    raise ValueError(f"unknown model {name}")


# ----------------------------------------------------------------------------------------------
# Parsing model replies
# ----------------------------------------------------------------------------------------------


def first_json_object(text):
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start:i + 1]
                    for candidate in (chunk, chunk.replace("'", '"')):
                        try:
                            return json.loads(candidate)
                        except json.JSONDecodeError:
                            pass
                    break
        start = text.find("{", start + 1)
    return {}


def to_score(v):
    if v is None:
        return None
    m = re.search(r"-?\d+(\.\d+)?", str(v))
    if not m:
        return None
    return float(min(10.0, max(1.0, float(m.group()))))


def to_yesno(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "yes" if v else "no"
    s = str(v).strip().lower()
    if s.startswith(("y", "true", "1")):
        return "yes"
    if s.startswith(("n", "false", "0")):
        return "no"
    return None


def parse_reply(text, spec):
    obj = first_json_object(text)
    out, missing = {}, []
    for key in spec["ints"]:
        val = to_score(obj.get(key))
        if val is None:  # fallback: "key": 7 anywhere in the text
            m = re.search(rf'{key}"?\s*[:=]\s*"?(\d+(?:\.\d+)?)', text, re.I)
            val = to_score(m.group(1)) if m else None
        out[key] = val
        if val is None:
            missing.append(key)
    for key in spec["yesno"]:
        val = to_yesno(obj.get(key))
        if val is None:
            m = re.search(rf'{key}"?\s*[:=]\s*"?(yes|no|true|false)', text, re.I)
            val = to_yesno(m.group(1)) if m else None
        out[key] = val
        if val is None:
            missing.append(key)
    out["reason"] = str(obj.get("reason", "")).strip()
    return out, missing


# ----------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------


def find_submissions(audio_dir, ref_dir, only):
    files = []
    for p in sorted(Path(audio_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS and p.resolve().parent != Path(ref_dir).resolve():
            if not only or p.stem in only or p.name in only:
                files.append(p)
    return files


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 2) if vals else None


def write_csv(records, files, durations, csv_path, model_label):
    by_file = {}
    for r in records:
        by_file.setdefault(r["file"], {})
        by_file[r["file"]].update({k: v for k, v in r["parsed"].items() if k != "reason"})
        by_file[r["file"]]["reason_" + r["criterion"]] = r["parsed"].get("reason", "")
        if r.get("note"):
            by_file[r["file"]]["notes"] = (by_file[r["file"]].get("notes", "") + " " + r["note"]).strip()
        if r.get("error"):
            by_file[r["file"]]["notes"] = (by_file[r["file"]].get("notes", "") + f" {r['criterion']} error: "
                                           + r["error"]).strip()

    cols = ["file", "duration_s", "model", "luke_similarity", "chris_similarity", "voice_similarity",
            "speech_naturalness", "conversation_naturalness", "naturalness", "chris_urges_guards",
            "childhood_memory", "content_score", "creative_flair", "overall_10", "overall_100",
            "reason_voice", "reason_naturalness", "reason_content", "reason_flair", "reason_joint", "notes"]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for f in files:
            d = by_file.get(f.name, {})
            voice = mean([d.get("luke_similarity"), d.get("chris_similarity")])
            nat = mean([d.get("speech_naturalness"), d.get("conversation_naturalness")])
            crit = [voice, nat, d.get("content_score"), d.get("creative_flair")]
            overall = round(sum(crit) / 4, 2) if all(c is not None for c in crit) else None
            w.writerow({**d, "file": f.name, "duration_s": round(durations.get(f.name, 0), 1),
                        "model": model_label, "voice_similarity": voice, "naturalness": nat,
                        "overall_10": overall, "overall_100": round(overall * 10, 1) if overall else None})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    choices=["qwen2-audio", "qwen2.5-omni", "qwen3-omni", "audio-flamingo-3", "voxtral",
                             "midashenglm", "gemma-4", "vllm-server", "dry-run"])
    ap.add_argument("--model-id", help="override the Hugging Face model id")
    ap.add_argument("--audio-dir", required=True, help="folder with HC01.wav ... (03_judging_audio)")
    ap.add_argument("--ref-dir", help="folder with the reference interviews (default: <audio-dir>/reference)")
    ap.add_argument("--luke-ref", default="agent_luke_interview.mp3")
    ap.add_argument("--chris-ref", default="chris_nemesis_interview.mp3")
    ap.add_argument("--luke-segments", default=DEFAULT_LUKE_SEGMENTS,
                    help="start-end seconds of Luke-only speech in the reference, comma separated")
    ap.add_argument("--chris-segments", default=DEFAULT_CHRIS_SEGMENTS)
    ap.add_argument("--mode", choices=["per-criterion", "joint"], default="per-criterion",
                    help="per-criterion: 4 prompts per file (more reliable); joint: 1 prompt per file")
    ap.add_argument("--files", nargs="*", help="only score these (e.g. HC02 HC07)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="trim submissions to this length (the rules allowed judging only the first part "
                         "of entries much longer than 3 minutes)")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--server-url", default="http://localhost:8000/v1",
                    help="vllm-server only: OpenAI-compatible endpoint")
    ap.add_argument("--server-single-audio", action="store_true",
                    help="vllm-server only: splice references + submission into one audio (if the server "
                         "allows only one audio per prompt)")
    ap.add_argument("--server-wait", type=int, default=600, help="vllm-server only: seconds to wait for the server")
    ap.add_argument("--thinking", choices=["default", "on", "off"], default="default",
                    help="vllm-server only: switch the model's reasoning on/off via chat_template_kwargs, "
                         "if its chat template supports it")
    ap.add_argument("--clip-seconds", type=float, default=30,
                    help="gemma-4 only: split audio into clips of this length (0 = no splitting; "
                         "the E2B/E4B models truncate anything longer than 30 s)")
    ap.add_argument("--out-dir", default="hackacon_scores")
    ap.add_argument("--tag", default="", help="suffix for output file names, e.g. to compare prompt variants")
    args = ap.parse_args()

    ref_dir = Path(args.ref_dir or Path(args.audio_dir) / "reference")
    out_dir = Path(args.out_dir)
    cache = out_dir / "audio_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    label = (args.model_id or args.model).split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    if args.mode == "joint":
        label += "-joint"
    jsonl_path = out_dir / f"{label}.jsonl"
    csv_path = out_dir / f"{label}.csv"

    files = find_submissions(args.audio_dir, ref_dir, set(args.files or []))
    if not files:
        sys.exit(f"No audio files found in {args.audio_dir}")
    print(f"{len(files)} submissions; results -> {csv_path}")

    # References: Luke-only and Chris-only excerpts
    luke = cut_segments(load_16k(ref_dir / args.luke_ref), parse_segments(args.luke_segments))
    chris = cut_segments(load_16k(ref_dir / args.chris_ref), parse_segments(args.chris_segments))
    luke_path = write_wav(cache / "ref_luke.wav", luke)
    chris_path = write_wav(cache / "ref_chris.wav", chris)

    # Resume
    done, records = set(), []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                vals = [v for k, v in r.get("parsed", {}).items() if k != "reason"]
                unusable = bool(vals) and all(v is None for v in vals)
                if not r.get("error") and not unusable:      # errors and unparseable replies are retried
                    done.add((r["file"], r["criterion"]))
                    records.append(r)
        print(f"Resuming: {len(done)} prompts already answered")

    tasks = [("joint", JOINT)] if args.mode == "joint" else list(CRITERIA.items())
    todo = [(f, c, s) for f in files for c, s in tasks if (f.name, c) not in done]

    durations = {}
    backend = build_backend(args.model, args.model_id, args.clip_seconds, args) if todo else None

    for f in files:
        sub = load_16k(f)
        durations[f.name] = len(sub) / SR
        if args.max_seconds:
            sub = sub[:int(args.max_seconds * SR)]
        sub_path = write_wav(cache / "submissions" / f"{f.stem}.wav", sub)

        for crit, spec in tasks:
            if (f.name, crit) in done:
                continue
            parts = [("text", SCENARIO)]
            if spec["needs_refs"]:
                parts += [("text", "Reference recording of Agent Luke:"),
                          ("audio", (luke, luke_path, "reference recording of Agent Luke")),
                          ("text", "Reference recording of Chris Nemesis:"),
                          ("audio", (chris, chris_path, "reference recording of Chris Nemesis"))]
            parts += [("text", "Submission to judge:"), ("audio", (sub, sub_path, "the submission to judge")),
                      ("text", spec["instruction"])]
            if not backend.multi_audio:
                parts = splice_parts(parts, cache, f"{f.stem}_{crit}")

            print(f"[{label}] {f.name} / {crit}")
            t0 = time.time()
            rec = {"file": f.name, "criterion": crit, "model": label}
            try:
                reply = backend.generate(parts, args.max_new_tokens)
                parsed, missing = parse_reply(reply, spec)
                rec.update(raw=reply, parsed=parsed, missing=missing, note=getattr(backend, "note", ""))
                print(f"   -> {json.dumps({k: v for k, v in parsed.items() if k != 'reason'})}"
                      + (f"  (could not parse: {missing})" if missing and args.model != "dry-run" else "")
                      + (f"  [{rec['note']}]" if rec.get("note") else ""))
            except Exception as e:  # keep going: OOM on one long file should not kill the run
                rec.update(raw="", parsed={}, missing=[], error=f"{type(e).__name__}: {e}")
                print(f"   !! {rec['error']}", file=sys.stderr)
                try:
                    import torch
                    gc.collect()
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            rec["seconds"] = round(time.time() - t0, 1)
            with open(jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            records.append(rec)

    write_csv(records, files, durations, csv_path, label)
    print(f"\nDone. Scores: {csv_path}\nRaw replies: {jsonl_path}")


if __name__ == "__main__":
    main()
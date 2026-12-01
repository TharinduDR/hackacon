#!/bin/bash
#SBATCH --job-name=hackacon-judge
#SBATCH --partition=a5000-48h
#SBATCH --gres=gpu:nvidia_rtx_a5000:3
#SBATCH --mem=80G
#SBATCH --time=12:00:00
#SBATCH --mail-type=END,FAIL

# Scores all HackaCon submissions with each model in turn; one CSV per model in ./hackacon_scores.
# A model that fails (e.g. out of memory) does not stop the others; rerunning resumes where it stopped.

export HF_HOME=/mnt/nfs/homes/ranasint/hf_home     # adjust per cluster
AUDIO_DIR=03_judging_audio

pip install -q "transformers>=5.0" accelerate librosa soundfile "mistral-common[audio]"

for MODEL in qwen2-audio qwen2.5-omni audio-flamingo-3 voxtral qwen3-omni; do
    echo "=================== $MODEL"
    python hackacon_llm_judge.py --model "$MODEL" --audio-dir "$AUDIO_DIR" || echo "$MODEL failed, continuing"
done

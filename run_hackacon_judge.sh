#!/bin/bash
#SBATCH -p gpu-medium
#SBATCH --gres=gpu:nvidia_h200_nvl:1
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --job-name=hackacon-judge
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=t.ranasinghe@lancaster.ac.uk

# Usage:
#   sbatch run_hackacon_judge.sh qwen3-omni
#   sbatch run_hackacon_judge.sh audio-flamingo-3
#   sbatch run_hackacon_judge.sh voxtral mistralai/Voxtral-Small-24B-2507   # optional 2nd arg: HF model id
#
# Models: qwen3-omni | audio-flamingo-3 | qwen2.5-omni | voxtral | qwen2-audio | midashenglm
# Output: ./hackacon_scores/<model>.csv  (rerunning the same model resumes where it stopped)

MODEL=$1
MODEL_ID=$2

if [ -z "$MODEL" ]; then
    echo "Usage: sbatch run_hackacon_judge.sh <model> [hf-model-id]"
    exit 1
fi

source /etc/profile
module add anaconda3/2023.09
module add cuda/12.0

source activate /storage/hpc/37/ranasint/conda_envs/llm_exp
export HF_HOME=/scratch/hpc/37/ranasint/hf_cache
export HF_TOKEN=

AUDIO_DIR=03_judging_audio

python hackacon_llm_judge.py \
    --model "$MODEL" \
    ${MODEL_ID:+--model-id "$MODEL_ID"} \
    --audio-dir "$AUDIO_DIR" \
    --max-new-tokens 300
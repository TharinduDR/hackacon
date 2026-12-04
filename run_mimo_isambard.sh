#!/bin/bash
#SBATCH --job-name=hackacon-mimo
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/hackacon-mimo-%j.out
#SBATCH --error=logs/hackacon-mimo-%j.err
set -euo pipefail

# Scores the HackaCon submissions with MiMo-V2.6-Flash-RL (309B MoE, FP8) on ONE Isambard-AI node (4 x GH200):
#   1) starts a vLLM server inside the ARM container, 2) waits until the model is loaded,
#   3) runs hackacon_llm_judge.py against it (from your conda env), 4) stops the server.
# Output: hackacon_scores/MiMo-V2.6-Flash-RL.csv
#
# ONE-OFF SETUP (login node, before the first sbatch):
#   mkdir -p logs "$SCRATCHDIR/containers"
#   # build the image on a compute node (srun ... --gpus=1 --pty bash); the login node kills the packing step:
#   export APPTAINER_CACHEDIR="$SCRATCHDIR/apptainer_cache" APPTAINER_TMPDIR="$SCRATCHDIR/apptainer_tmp"
#   apptainer build --mksquashfs-args="-processors 8 -mem 8G" \
#       "$SCRATCHDIR/containers/vllm-0.30-arm64.sif" docker://vllm/vllm-openai:v0.30.0-cu129
#   HF_HOME="$SCRATCHDIR/hf_cache" hf download XiaomiMiMo/MiMo-V2.6-Flash-RL     # ~315 GB
#   # audio libraries the vLLM image leaves out, installed into their own folder (login node is fine):
#   apptainer exec --bind "$SCRATCHDIR" --env PYTHONUSERBASE="$SCRATCHDIR/vllm030_audio_pkgs" \
#       "$SCRATCHDIR/containers/vllm-0.30-arm64.sif" \
#       python3 -m pip install --user --break-system-packages soundfile av librosa
#
# Usage: sbatch run_mimo_isambard.sh

# Requeue ~10 min before walltime. The scorer resumes from hackacon_scores/<model>.jsonl,
# so a requeued job only redoes the prompt that was in flight.
requeue_for_walltime() {
  trap - USR1
  echo "[$(date -Is)] Approaching walltime: requeueing $SLURM_JOB_ID (restart=${SLURM_RESTART_COUNT:-0})"
  kill "${SERVER_PID:-}" 2>/dev/null || true
  scontrol requeue "$SLURM_JOB_ID" || { echo "ERROR: requeue failed; partial results are on disk" >&2; exit 1; }
  exit 0
}
trap requeue_for_walltime USR1
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

MODEL_ID=XiaomiMiMo/MiMo-V2.6-Flash-RL
# vLLM 0.30 supports MiMo-V2.6 natively (including its MXFP4 weight storage). The older mimov25 image
# loaded the weights but produced only "!!!!" - it misreads the V2.6 checkpoint format.
IMAGE="$SCRATCHDIR/containers/vllm-0.30-arm64.sif"
AUDIO_PKGS="$SCRATCHDIR/vllm030_audio_pkgs"  # audio libraries for this image (see setup above)
AUDIO_DIR=03_judging_audio
PORT=8000
MAX_LEN=32768        # audio is ~6 tokens/s, so even HC10 + references is a few thousand tokens
THINKING=default     # default | on | off  (off = faster, scores without visible reasoning)

# How the model is split over the 4 GPUs.
# --tensor-parallel-size 4 fails in vLLM 0.30 for this checkpoint: some layers have 4 KV heads of 192 dims,
# and slicing those 4 ways cuts through the 128-wide FP8 scale blocks ("size of tensor a (1856) must match
# ... (1792)" in _shard_fp8_qkv_proj). Instead keep attention whole on every GPU (data parallel) and spread
# only the experts over the 4 GPUs (expert parallel), ~50 GB per GPU.
PARALLEL=(--data-parallel-size 4 --enable-expert-parallel)
# Fallback if the above fails: attention split 2 ways (192-dim heads stay whole), experts over all 4 GPUs
# PARALLEL=(--tensor-parallel-size 2 --data-parallel-size 2 --enable-expert-parallel)

# Same Conda env as your other Isambard-AI jobs (used for the scoring client only)
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate "$SCRATCHDIR/conda-envs/llm_exp"

# Hugging Face cache: persistent scratch storage (same as the working jobs)
export HF_HOME="$SCRATCHDIR/hf_cache"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_HUB_OFFLINE=1          # weights must already be downloaded (see setup above)
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$HF_DATASETS_CACHE"

# Runtime settings
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

nvidia-smi    # the container needs a driver that supports CUDA >= 12.9 (top right of this output)

# The client needs these three; they are small and safe to add to the env if missing
python -c "import librosa, soundfile, requests" 2>/dev/null || pip install -q librosa soundfile requests

CTR=$(command -v apptainer || command -v singularity)

# A temp folder the container can write to. vLLM compiles GPU kernels (DeepGEMM/nvcc) at start-up and
# writes temp files to $TMPDIR. Isambard sets TMPDIR to /local/user/<uid>, which is read-only inside the
# container, so nvcc fails with "Could not open output file". Use a job folder on scratch instead,
# bind exactly that folder into the container as /vllm_tmp, and point every temp variable at it.
JOBTMP="$SCRATCHDIR/tmp/vllm-$SLURM_JOB_ID"
mkdir -p "$JOBTMP"
# --cleanenv: do NOT pass the host environment (conda env, LD_LIBRARY_PATH, PYTHONPATH ...) into the
# container - it makes the container load the wrong libraries ("operator torchvision::nms does not exist").
# Only the variables set explicitly below go in.
CTR_ARGS=(--nv --cleanenv
    --bind "$SLURM_SUBMIT_DIR,$SCRATCHDIR,$JOBTMP:/vllm_tmp"
    --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3},OMP_NUM_THREADS=${OMP_NUM_THREADS:-8},PYTHONUNBUFFERED=1"
    --env "HF_HOME=$HF_HOME,HF_HUB_CACHE=$HF_HUB_CACHE,HF_HUB_OFFLINE=1,HF_HUB_DISABLE_TELEMETRY=1"
    --env "TMPDIR=/vllm_tmp,TMP=/vllm_tmp,TEMP=/vllm_tmp,TEMPDIR=/vllm_tmp"
    --env "PYTHONUSERBASE=$AUDIO_PKGS")

# The vLLM image ships without its optional audio libraries (vllm[audio]: soundfile, PyAV, librosa), so the
# server rejects every audio request with 400 "Please install vllm[audio]". They are installed once into
# $AUDIO_PKGS (see setup at the top) and picked up via PYTHONUSERBASE. Fail fast if they are missing.
"$CTR" exec "${CTR_ARGS[@]}" "$IMAGE" python3 -c \
    "import soundfile, av, librosa; print('Audio libraries OK inside container: soundfile', soundfile.__version__, '| av', av.__version__, '| librosa', librosa.__version__)" \
    || { echo "ERROR: audio libraries missing in the container - run the one-off install in the setup notes" >&2; exit 1; }

# Fail fast (seconds, not after loading 300 GB) if the container still cannot write temp files
"$CTR" exec "${CTR_ARGS[@]}" "$IMAGE" sh -c \
    'touch "$TMPDIR/write_test" && rm "$TMPDIR/write_test" && echo "Temp folder OK inside container: $TMPDIR"' \
    || { echo "ERROR: container cannot write to its temp folder ($JOBTMP)" >&2; exit 1; }

echo "[$(date -Is)] Starting vLLM server"
"$CTR" exec "${CTR_ARGS[@]}" \
    "$IMAGE" \
    vllm serve "$MODEL_ID" \
        "${PARALLEL[@]}" \
        --trust-remote-code \
        --gpu-memory-utilization 0.95 \
        --max-model-len "$MAX_LEN" \
        --reasoning-parser mimo \
        --limit-mm-per-prompt '{"audio": 8}' \
        --host 127.0.0.1 --port "$PORT" \
    > "logs/vllm-server-$SLURM_JOB_ID.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; rm -rf "$JOBTMP"' EXIT

# Wait for the model to load (reading ~315 GB can take 15-30 min)
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM server died during start-up; last lines of its log:" >&2
        tail -40 "logs/vllm-server-$SLURM_JOB_ID.log" >&2
        exit 1
    fi
    sleep 30 & wait $!     # backgrounded sleep so the USR1 trap fires straight away
done
echo "[$(date -Is)] Server ready"

python -u hackacon_llm_judge.py \
    --model vllm-server \
    --model-id "$MODEL_ID" \
    --server-url "http://127.0.0.1:$PORT/v1" \
    --audio-dir "$AUDIO_DIR" \
    --max-new-tokens 4096 \
    --thinking "$THINKING" &
step_pid=$!
wait "$step_pid"     # waiting on a background step lets the USR1 trap fire immediately

echo "[$(date -Is)] Done"
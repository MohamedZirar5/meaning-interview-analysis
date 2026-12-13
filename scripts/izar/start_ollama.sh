# Sourced by the Izar job scripts: environment, then an Ollama server on this GPU node,
# stopped when the job ends. Expects the setup of scripts/izar/README.md (venv, Ollama, models).
export PYTHONUNBUFFERED=1  # progress lines appear in the log as they are printed
module load gcc python
source "$HOME/venvs/interview/bin/activate"
export PATH="$HOME/ollama/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/ollama/lib/ollama:${LD_LIBRARY_PATH:-}"
export OLLAMA_MODELS="$HOME/ollama-models"  # same folder as for `ollama pull`
# own port: other jobs on the same node may already run Ollama on the default 11434
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 10000))"

ollama serve > "ollama_${SLURM_JOB_ID}.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null' EXIT
for _ in $(seq 1 60); do
    if ollama list > /dev/null 2>&1; then break; fi
    sleep 2
done
if ! ollama list > /dev/null 2>&1; then
    echo "Ollama did not start; last lines of its log:"
    tail -20 "ollama_${SLURM_JOB_ID}.log"
    exit 1
fi
ollama list
nvidia-smi --query-gpu=name,memory.used --format=csv

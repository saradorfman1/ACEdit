# Environment setup

Two environments: `requirements.txt` for FLUX.2 (training, inference, evaluation, tests) and `requirements-fibo.txt`
for FIBO 2.0, whose pipeline needs a newer diffusers. Both are the environments of the paper's runs, on Python 3.12.
The EdiVal-10 metrics have their own short list (`edival10/README.md`, "Evaluation").

## 1. Get a working Python + `uv`

`uv` is a self-contained, user-local package/environment manager: it doesn't
need root, and it doesn't need a working `pip`/`ensurepip` in your system
Python.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# installs to ~/.local/bin/uv; open a new shell (or `source ~/.bashrc`) after
```

## 2. Create the project-local environment

From the repo root:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

Python 3.12 was chosen for broad wheel availability across the dependencies.

## 3. Install PyTorch (CUDA build) -- separately, first

```bash
uv pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# FIBO environment: torch==2.9.1 torchvision==0.24.1, same index
```

Use `--index-url` (which *replaces* the default index for this command only),
not `--extra-index-url` (which *adds* to it) -- this is PyTorch's own
documented install pattern, and it avoids resolving other packages'
dependencies against two indices in the same solve, which is the usual
failure mode `--extra-index-url` invites. Kept as its own command, separate
from `requirements.txt`, so it's never pulled into a multi-index solve.

**`cu128` (CUDA 12.8) is not guaranteed to match every GPU driver.** Before
installing, check on the machine with the GPU:

```bash
nvidia-smi   # check the "CUDA Version" reported here
```

If the driver doesn't support CUDA 12.8, use an earlier tag from the same
`https://download.pytorch.org/whl/<tag>/` pattern (e.g. `cu121`, `cu124`) and
repin `torch` to whatever version that tag publishes.

## 4. Install the rest

```bash
uv pip install -r env/requirements.txt        # or env/requirements-fibo.txt in the FIBO environment
```

`transformers` must include `Qwen3ForCausalLM` (the text encoder of `Flux2KleinPipeline`):

```bash
python -c "from transformers import Qwen3ForCausalLM"
```

## 5. Hugging Face authentication

The FLUX.2 [klein] checkpoints are gated: accept their licenses on huggingface.co, then log in. They download on
first use.

```bash
hf auth login
```

Prompts interactively for a token and stores it under `$HF_HOME/token`
(`$HF_HOME` defaults to `~/.cache/huggingface` if unset -- set it explicitly
first if you want the cache somewhere else, and make sure every process that
runs the scripts sees the *same* `HF_HOME`, or it won't find the stored token).

Once logged in, `Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-9B", ...)`
downloads it automatically on first use into `$HF_HOME/hub/`.

## 6. Verify the install

```bash
python -c "
import sys, torch, diffusers, transformers
print('python', sys.version)
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
print('diffusers', diffusers.__version__)
print('transformers', transformers.__version__)
"
```

## 7. Evaluate saved edits with a VLM

`scripts/evaluate_vlm.py` compares a saved candidate run against a baseline
through a hosted or local OpenAI-compatible VLM endpoint. It needs only
Pillow and the Python standard library, and can run on CPU independently of
the training environment. See [VLM evaluation usage](../docs/vlm_evaluation.md)
for preflight commands, scoring, and report formats.

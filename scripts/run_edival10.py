"""Run an editor over the EdiVal-10 benchmark and save its turns in the layout `edival10/evaluate.py` reads:

    <pred-dir>/<id>/turn_01.png ... turn_10.png

Each chain starts from `<images>/<id>.png` and applies its 10 instructions cumulatively (turn k edits turn k-1),
with the paper's 4-step rollout: latents carried between turns without a VAE round trip
(`editing_dmd.klein_editor.run_multi_edit_rollout`). The seed of each chain is the one the paper's run used
(`edival10/paper_seeds.json`; `--seed-offset` shifts them all).

Models (`--model`):
  flux2  FLUX.2 [klein] 9B (`black-forest-labs/FLUX.2-klein-9B`), prompted with the plain instructions.
  fibo   FIBO 2.0 edit turbo (`briaai/Fibo-2.0-edit-turbo`), prompted the way it was trained: a VGL structured
         caption of the expected result plus the instruction per turn (`edival10/fibo_vgl_prompts.jsonl.gz`, written
         by `scripts/fibo/build_vgl_chain_manifest.py`). Needs the FIBO environment (`env/requirements-fibo.txt`).

`--checkpoint` is a generator checkpoint (`generator_update_NNNN.pt` from Hugging Face `ACEdit/ACEdit` or from your own
run); without it the base model runs. Two ablation checkpoints are rolled out the way they were trained:
`--student-refs anchor` for "student sees source image" (the generator gets [I_0, I_(e-1)] and a prompt that names them,
`editing_dmd/multiref.py`), and `--vae-roundtrip` to decode and re-encode every turn (the VAE-pass study). Finished chains are skipped, so an interrupted run resumes;
`--shard i/n` splits the chains over n processes.

    python scripts/run_edival10.py --model flux2 --checkpoint flux2-klein-9b/generator_update_0340.pt \\
        --images edival10/images --pred-dir outputs/edival10/acedit_flux2
    python edival10/evaluate.py --pred outputs/edival10/acedit_flux2 --out outputs/edival10/acedit_flux2_scores \\
        --metrics local,hps
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "edival10"
MODELS = {"flux2": "black-forest-labs/FLUX.2-klein-9B", "fibo": "briaai/Fibo-2.0-edit-turbo"}
NUM_TURNS = 10


def read_jsonl(path: Path) -> list[dict]:
    with (gzip.open(path, "rt") if path.suffix == ".gz" else open(path)) as f:
        return [json.loads(line) for line in f if line.strip()]


def chain_prompts(model: str) -> dict[str, list[str]]:
    """id -> the 10 prompts the model is given: the instructions (flux2) or the VGL prompts (fibo)."""
    rows = read_jsonl(BENCH / "edival10.jsonl")
    if model == "flux2":
        return {r["id"]: r["instructions"] for r in rows}
    vgl = {r["id"]: r["instructions"] for r in read_jsonl(BENCH / "fibo_vgl_prompts.jsonl.gz")}
    missing = [r["id"] for r in rows if r["id"] not in vgl]
    if missing:
        raise SystemExit(f"fibo_vgl_prompts.jsonl.gz has no prompts for chains {missing[:5]}")
    return {r["id"]: vgl[r["id"]] for r in rows}


def chain_done(pred_dir: Path, chain_id: str) -> bool:
    return all((pred_dir / chain_id / f"turn_{k:02d}.png").exists() for k in range(1, NUM_TURNS + 1))


def select(ids: list[str], chains: list[str] | None, shard: str | None) -> list[str]:
    if chains:
        unknown = sorted(set(chains) - set(ids))
        if unknown:
            raise SystemExit(f"unknown chain ids {unknown[:5]} (ids are in edival10/edival10.jsonl)")
        ids = [i for i in ids if i in set(chains)]
    if shard:
        i, n = (int(x) for x in shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {shard}: need 0 <= i < n")
        ids = ids[i::n]
    return ids


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS) + ["klein"], required=True, help="klein = flux2")
    ap.add_argument("--checkpoint", help="generator checkpoint (.pt); omit to run the base model")
    ap.add_argument("--images", type=Path, default=BENCH / "images",
                    help="the benchmark photos, <id>.png (edival10/README.md, 'Images')")
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--generator-model", help="default: the model's Hugging Face id")
    ap.add_argument("--chains", nargs="*", help="chain ids (default: all 250)")
    ap.add_argument("--shard", help="i/n: run every n-th chain starting at i")
    ap.add_argument("--seed-offset", type=int, default=0, help="added to every chain's paper seed")
    ap.add_argument("--student-refs", choices=("prev", "anchor"), default="prev",
                    help="flux2 only: anchor = the 'student sees source image' ablation's rollout")
    ap.add_argument("--vae-roundtrip", action="store_true", help="decode and re-encode the image between turns")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--max-sequence-length", type=int, default=8192,
                    help="fibo only: the text encoder's window (the pipeline's default 4096 truncates long VGL prompts)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.model == "klein":
        args.model = "flux2"
    if args.model == "fibo" and args.student_refs != "prev":
        raise SystemExit("--student-refs anchor is a FLUX.2 ablation")
    if args.student_refs == "anchor" and args.vae_roundtrip:
        raise SystemExit("--student-refs anchor has no --vae-roundtrip variant")
    prompts = chain_prompts(args.model)
    seeds = json.loads((BENCH / "paper_seeds.json").read_text())[args.model]
    ids = select(list(prompts), args.chains, args.shard)
    todo = [i for i in ids if not chain_done(args.pred_dir, i)]
    print(f"{len(ids)} chains, {len(ids) - len(todo)} already done", flush=True)
    if not todo:
        return 0
    missing = [i for i in todo if not (args.images / f"{i}.png").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} source photos missing under {args.images} (e.g. {missing[0]}.png); "
                         "see edival10/README.md, 'Images'")
    if args.checkpoint and not Path(args.checkpoint).is_file():
        raise SystemExit(f"no checkpoint {args.checkpoint}")

    import PIL.Image
    import torch

    sys.path.insert(0, str(ROOT))
    from editing_dmd.checkpointing import load_lora_state_dict
    from editing_dmd.klein_editor import run_multi_edit_rollout
    from editing_dmd.lora_setup import LoraSettings, attach_lora

    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")
    model_id = args.generator_model or MODELS[args.model]
    if args.model == "fibo":
        from diffusers import BriaFibo2Pipeline as Pipeline
    else:
        from diffusers.pipelines.flux2.pipeline_flux2_klein import Flux2KleinPipeline as Pipeline
    pipe = Pipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16).to("cuda")
    if args.model == "fibo":
        pipe.tokenizer_max_length = args.max_sequence_length
    if args.checkpoint:
        attach_lora(pipe.transformer, LoraSettings(rank=args.lora_rank, alpha=args.lora_alpha, dropout=0.0))
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        load_lora_state_dict(pipe.transformer, state["generator_lora_state_dict"], name="generator")
        print(f"loaded {args.checkpoint} (step {state.get('step')})", flush=True)
        del state
    pipe.transformer.eval()
    if args.student_refs == "anchor":
        from editing_dmd.multiref import rollout_fn_for
        rollout = rollout_fn_for("anchor")
    else:
        def rollout(*a, **kw):
            return run_multi_edit_rollout(*a, vae_roundtrip=args.vae_roundtrip, **kw)

    for n, chain_id in enumerate(todo, 1):
        image = PIL.Image.open(args.images / f"{chain_id}.png").convert("RGB")
        generator = torch.Generator(device="cuda").manual_seed(seeds[chain_id] + args.seed_offset)
        with torch.no_grad():
            results = rollout(pipe, image, prompts[chain_id], num_inference_steps=4, generator=generator,
                              decode_all=True)
        out = args.pred_dir / chain_id
        out.mkdir(parents=True, exist_ok=True)
        for k, result in enumerate(results, 1):
            tmp = out / f".turn_{k:02d}.{os.getpid()}.png"
            result.image.save(tmp)
            os.replace(tmp, out / f"turn_{k:02d}.png")  # a turn file is always complete
        print(f"[{n}/{len(todo)}] {chain_id}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

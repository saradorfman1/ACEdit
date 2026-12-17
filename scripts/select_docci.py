"""Select a balanced ~1000-image training subset of DOCCI from metadata only.

DOCCI (google/docci, CC BY 4.0) ships two JSON-lines files next to its image
tarball: per-image descriptions and per-image metadata (dimensions, a topical
`cluster_id`, recurring-subject `entity_tags`, Cloud Vision labels/objects).
This script works from those two files alone -- no images are downloaded --
and writes a selection manifest to review before fetching anything.

Pipeline:

1. Candidates: chosen splits (default `train`), short side >= 768, aspect
   ratio within 1% of 4:3 (every target is resized to 1152x864 / 864x1152,
   ~1 MP like the existing 1024x1024 set, with no crop, so the caption still
   describes the whole frame).
2. Classification of each caption into a content bucket plus three flags
   (`text_dominant`, `vehicle_focus`, `person_prominent`). `--classifier
   claude` asks Claude (text only, many captions per request, cached to
   jsonl so reruns and interruptions are free); `--classifier file` reads
   labels produced elsewhere in that same jsonl format; `--classifier
   heuristic` uses Cloud Vision labels and caption keywords and needs no API
   (noticeably noisier -- a spot check found roughly a third misbucketed).
3. Stratified sampling per bucket: round-robin over shuffled clusters, with
   caps per cluster, per recurring entity (the authors' pets, one car, ...),
   on vehicle-focused and text-dominant images, and a caption-similarity
   check against already-selected images of the same cluster. Real
   near-duplicates (DOCCI's deliberate "contrasting" photo sets) are only
   fully caught by an image-hash pass after download; this is the cheap
   first filter.
4. A reserve (default 10% per bucket) is selected the same way and marked
   `reserve: true`, to replace images dropped later (synthetic-fidelity or
   GEdit-Bench overlap checks) without re-running selection.

Usage:

    # the checked-in selection: labels from Claude subagents, kept in manifests/docci/labels.jsonl
    python scripts/select_docci.py --classifier file --classification-file manifests/docci/labels.jsonl
    python scripts/select_docci.py --classifier claude   # needs Anthropic credentials
    python scripts/select_docci.py --classifier heuristic

Outputs `manifests/docci/selection.jsonl` and `manifests/docci/selection_summary.json`.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from data_paths import repo_relative  # noqa: E402
DOCCI_URLS = {
    "descriptions": "https://storage.googleapis.com/docci/data/docci_descriptions.jsonlines",
    "metadata": "https://storage.googleapis.com/docci/data/docci_metadata.jsonlines",
}
BUCKETS = ("nature", "urban", "indoor", "animals", "food", "other")
# Food is capped by supply: DOCCI's ~200 food candidates sit in a few clusters,
# and the per-cluster and near-duplicate limits stop at ~86; the remainder goes to indoor.
DEFAULT_TARGETS = {"nature": 230, "urban": 230, "indoor": 244, "animals": 210, "food": 86}
TARGET_LONG, TARGET_SHORT = 1152, 864

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def ensure_docci_files(docci_dir: Path) -> tuple[Path, Path]:
    """Download the two DOCCI metadata files (~175 MB total, no images) if absent."""
    docci_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, url in DOCCI_URLS.items():
        path = docci_dir / Path(url).name
        if not path.exists():
            print(f"Downloading {url} -> {path}", file=sys.stderr)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
        paths[name] = path
    return paths["descriptions"], paths["metadata"]


def load_candidates(desc_path: Path, meta_path: Path, splits: set[str], min_short_side: int) -> list[dict]:
    """Join descriptions and metadata, keeping only usable 4:3 images."""
    desc = {}
    for line in desc_path.open():
        row = json.loads(line)
        desc[row["example_id"]] = row
    candidates = []
    for line in meta_path.open():
        meta = json.loads(line)
        d = desc.get(meta["example_id"])
        if d is None or d["split"] not in splits:
            continue
        w, h = meta["image_width"], meta["image_height"]
        if min(w, h) < min_short_side or abs(max(w, h) / min(w, h) - 4 / 3) > 0.0134:
            continue
        cv = meta.get("cloud_vision_api_responses") or {}
        candidates.append({
            "example_id": meta["example_id"],
            "split": d["split"],
            "image_file": d["image_file"],
            "description": d["description"],
            "width": w,
            "height": h,
            "cluster_id": meta["cluster_id"],
            "entity_tags": meta.get("entity_tags") or [],
            "labels": {a["description"].lower() for a in cv.get("labelAnnotations") or [] if a["score"] > 0.7},
            "objects": {a["name"].lower() for a in cv.get("localizedObjectAnnotations") or [] if a["score"] > 0.6},
            "person_area": _max_person_area(cv),
        })
    return candidates


def _max_person_area(cv: dict) -> float:
    best = 0.0
    for a in cv.get("localizedObjectAnnotations") or []:
        if a["name"] in ("Person", "Man", "Woman", "Boy", "Girl") and a["score"] > 0.6:
            v = a["boundingPoly"]["normalizedVertices"]
            xs = [p.get("x", 0.0) for p in v]
            ys = [p.get("y", 0.0) for p in v]
            best = max(best, (max(xs) - min(xs)) * (max(ys) - min(ys)))
    return best


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------

ANIMAL_LABELS = {"cat", "dog", "bird", "carnivore", "felidae", "insect", "horse", "fish", "squirrel",
                 "lizard", "butterfly", "terrestrial animal", "mammal", "reptile", "duck", "arthropod"}
NOT_LIVE_ANIMAL = {"toy", "stuffed toy", "sculpture", "statue", "figurine", "plush"}
FOOD_LABELS = {"food", "recipe", "ingredient", "cuisine", "fruit", "produce", "baked goods", "dish",
               "vegetable", "staple food", "natural foods", "fast food", "dessert"}
URBAN_LABELS = {"building", "road surface", "asphalt", "city", "urban design", "sidewalk", "street light",
                "skyscraper", "tower block", "facade", "road", "car", "motor vehicle", "vehicle",
                "neighbourhood", "metropolitan area", "street", "traffic sign"}
NATURE_LABELS = {"natural landscape", "landscape", "tree", "grass", "water", "lake", "sky", "cloud",
                 "groundcover", "terrestrial plant", "bedrock", "shrub", "flower", "mountain", "beach",
                 "plant", "branch", "twig"}
VEHICLE_LABELS = {"car", "motor vehicle", "vehicle", "automotive tire", "truck", "automotive design"}
TEXT_RE = re.compile(r"\b(text|reads|written|letters|lettering|graffiti|sign that says|font)\b", re.I)


def classify_heuristic(c: dict) -> dict:
    """Label-and-keyword bucket assignment; no API. Approximate (~a few % off)."""
    first = c["description"].split(".")[0].lower()
    labels, objects = c["labels"], c["objects"]
    live_animal = bool(labels & ANIMAL_LABELS or {"cat", "dog", "bird", "animal", "insect", "horse", "fish"} & objects)
    if live_animal and not labels & NOT_LIVE_ANIMAL:
        bucket = "animals"
    elif len(labels & FOOD_LABELS) >= 2 or "food" in objects:
        bucket = "food"
    elif "indoor" in first or "inside" in first:
        bucket = "indoor"
    else:
        n_urban, n_nature = len(labels & URBAN_LABELS), len(labels & NATURE_LABELS)
        if n_urban >= 2 and n_urban >= n_nature - 1:
            bucket = "urban"
        elif "outdoor" in first or n_nature >= 2:
            bucket = "nature"
        else:
            bucket = "indoor"
    return {
        "bucket": bucket,
        "text_dominant": bool(TEXT_RE.search(first)) or "font" in labels and "handwriting" in labels,
        "vehicle_focus": len(labels & VEHICLE_LABELS) >= 3,
        "person_prominent": c["person_area"] > 0.10,
    }


CLAUDE_SYSTEM = """You sort photo descriptions into content buckets for a dataset of real photographs.

Buckets (pick the one that best describes the image's main subject and setting):
- nature: outdoor natural scenes -- plants, flowers, trees, sky, water, rocks, landscapes, parks.
- urban: built outdoor environments -- buildings, streets, roads, sidewalks, signs, vehicles, infrastructure.
- indoor: indoor scenes and man-made objects/household items, furniture, toys, decor (including objects photographed outdoors when the object itself is the subject).
- animals: a live animal (pet, wild animal, bird, fish, insect) is the main subject. Toys, statues and drawings of animals are NOT animals.
- food: food or drink is the main subject.
- other: none of the above fits.

Flags:
- text_dominant: the main subject is text, a sign, a label, or graffiti lettering.
- vehicle_focus: a car, truck, bus, motorcycle, plane, train or boat is the main subject.
- person_prominent: a real person (not a statue/drawing) is clearly visible and a major part of the image.

Return one result per description, using its id exactly as given."""

CLAUDE_SCHEMA = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "bucket": {"type": "string", "enum": list(BUCKETS)},
                    "text_dominant": {"type": "boolean"},
                    "vehicle_focus": {"type": "boolean"},
                    "person_prominent": {"type": "boolean"},
                },
                "required": ["id", "bucket", "text_dominant", "vehicle_focus", "person_prominent"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["results"],
    "additionalProperties": False,
}


def classify_claude(candidates: list[dict], cache_path: Path, model: str, chunk_size: int, workers: int) -> dict[str, dict]:
    """Classify captions with Claude, `chunk_size` per request, caching each result line."""
    import anthropic

    cached = {}
    if cache_path.exists():
        for line in cache_path.open():
            row = json.loads(line)
            cached[row["example_id"]] = row
    todo = [c for c in candidates if c["example_id"] not in cached]
    print(f"Claude classification: {len(cached)} cached, {len(todo)} to do", file=sys.stderr)
    if not todo:
        return cached

    client = anthropic.Anthropic(max_retries=5)
    chunks = [todo[i:i + chunk_size] for i in range(0, len(todo), chunk_size)]

    def run(chunk: list[dict]) -> list[dict]:
        body = "\n\n".join(f"<description id=\"{c['example_id']}\">\n{c['description']}\n</description>" for c in chunk)
        response = client.messages.create(
            model=model,
            max_tokens=16000,
            system=CLAUDE_SYSTEM,
            messages=[{"role": "user", "content": body}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": CLAUDE_SCHEMA}},
        )
        if response.stop_reason != "end_turn":
            raise RuntimeError(f"unexpected stop_reason {response.stop_reason!r} for chunk starting {chunk[0]['example_id']}")
        text = next(b.text for b in response.content if b.type == "text")
        wanted = {c["example_id"] for c in chunk}
        rows = [r for r in json.loads(text)["results"] if r["id"] in wanted]
        return [{"example_id": r.pop("id"), **r, "classifier": model} for r in rows]

    failures = 0
    with cache_path.open("a") as f, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, chunk) for chunk in chunks]
        for i, future in enumerate(as_completed(futures), start=1):
            try:
                rows = future.result()
            except (anthropic.APIError, RuntimeError, json.JSONDecodeError) as e:
                failures += 1
                print(f"  chunk failed ({e}); rerun to retry it", file=sys.stderr)
                continue
            for row in rows:
                cached[row["example_id"]] = row
                f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(chunks)} chunks", file=sys.stderr)
    missing = len(candidates) - sum(c["example_id"] in cached for c in candidates)
    if missing:
        print(f"WARNING: {missing} captions still unclassified ({failures} failed chunks); rerun to fill them", file=sys.stderr)
    return cached


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _tfidf_by_cluster(candidates: list[dict]) -> dict[str, np.ndarray]:
    """L2-normalized TF-IDF caption vectors, fitted per cluster (vectors only compared within a cluster)."""
    vectors = {}
    by_cluster = collections.defaultdict(list)
    for c in candidates:
        by_cluster[c["cluster_id"]].append(c)
    for members in by_cluster.values():
        docs = [collections.Counter(re.findall(r"[a-z]+", c["description"].lower())) for c in members]
        vocab = {w: i for i, w in enumerate(sorted(set().union(*docs)))}
        df = np.zeros(len(vocab))
        for d in docs:
            for w in d:
                df[vocab[w]] += 1
        idf = np.log((1 + len(docs)) / (1 + df)) + 1
        for c, d in zip(members, docs):
            v = np.zeros(len(vocab))
            for w, n in d.items():
                v[vocab[w]] = (1 + math.log(n)) * idf[vocab[w]]
            vectors[c["example_id"]] = v / np.linalg.norm(v)
    return vectors


def stratified_sample(candidates: list[dict], targets: dict[str, int], args: argparse.Namespace) -> list[dict]:
    """Fill each bucket by round-robin over shuffled clusters, under the global caps."""
    rng = random.Random(args.seed)
    vectors = _tfidf_by_cluster(candidates)
    per_cluster = collections.Counter()
    per_entity = collections.Counter()
    flag_counts = collections.Counter()
    chosen_by_cluster = collections.defaultdict(list)
    selected = []

    def admissible(c: dict) -> bool:
        if per_cluster[c["cluster_id"]] >= args.max_per_cluster:
            return False
        if any(per_entity[t] >= args.max_per_entity for t in c["entity_tags"]):
            return False
        if c["vehicle_focus"] and flag_counts["vehicle_focus"] >= args.max_vehicle:
            return False
        if c["text_dominant"] and flag_counts["text_dominant"] >= args.max_text_dominant:
            return False
        v = vectors[c["example_id"]]
        return all(float(v @ vectors[o]) < args.max_caption_similarity for o in chosen_by_cluster[c["cluster_id"]])

    def take(c: dict, bucket: str, reserve: bool) -> None:
        per_cluster[c["cluster_id"]] += 1
        for t in c["entity_tags"]:
            per_entity[t] += 1
        for flag in ("vehicle_focus", "text_dominant"):
            flag_counts[flag] += c[flag]
        chosen_by_cluster[c["cluster_id"]].append(c["example_id"])
        selected.append({**c, "bucket": bucket, "reserve": reserve})

    pools = {}
    for bucket in targets:
        by_cluster = collections.defaultdict(list)
        for c in candidates:
            if c["bucket"] == bucket:
                by_cluster[c["cluster_id"]].append(c)
        for members in by_cluster.values():
            rng.shuffle(members)
        pools[bucket] = by_cluster

    # Main picks for every bucket first, then reserves, so the reserve never
    # eats cap headroom (cluster/entity/vehicle/text) that a main pick needed.
    for reserve in (False, True):
        # Smallest buckets first: they have the fewest options, so they get first claim on shared caps.
        for bucket in sorted(targets, key=lambda b: sum(map(len, pools[b].values()))):
            want = math.ceil(targets[bucket] * args.reserve_frac) if reserve else targets[bucket]
            got = 0
            clusters = list(pools[bucket])
            rng.shuffle(clusters)
            while got < want and clusters:
                next_round = []
                for cl in clusters:
                    members = pools[bucket][cl]
                    while members:
                        c = members.pop()
                        if admissible(c):
                            take(c, bucket, reserve)
                            got += 1
                            break
                    if members:
                        next_round.append(cl)
                    if got >= want:
                        break
                clusters = next_round
            if got < want:
                print(f"WARNING: bucket {bucket!r} ({'reserve' if reserve else 'main'}) filled {got}/{want}", file=sys.stderr)
    return selected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_targets(spec: str | None) -> dict[str, int]:
    if not spec:
        return dict(DEFAULT_TARGETS)
    targets = {}
    for part in spec.split(","):
        name, n = part.split("=")
        if name not in BUCKETS:
            raise SystemExit(f"unknown bucket {name!r}; choose from {BUCKETS}")
        targets[name] = int(n)
    return targets


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--docci-dir", type=Path, default=ROOT / ".cache" / "docci", help="Where the DOCCI metadata files live / are downloaded to.")
    p.add_argument("--output-dir", type=Path, default=ROOT / "manifests" / "docci")
    p.add_argument("--splits", default="train", help="Comma-separated DOCCI splits to draw from.")
    p.add_argument("--min-short-side", type=int, default=768)
    p.add_argument("--classifier", choices=("heuristic", "claude", "file"), default="heuristic")
    p.add_argument("--classification-file", type=Path, default=None,
                   help="With --classifier file: jsonl of {example_id, bucket, text_dominant, vehicle_focus, person_prominent} "
                        "(same format as the Claude cache), e.g. labels produced offline.")
    p.add_argument("--claude-model", default="claude-haiku-5-5")
    p.add_argument("--claude-chunk-size", type=int, default=40, help="Captions per Claude request.")
    p.add_argument("--claude-workers", type=int, default=4)
    p.add_argument("--targets", default=None, help="e.g. 'nature=230,urban=230,indoor=244,animals=210,food=86'.")
    p.add_argument("--reserve-frac", type=float, default=0.10)
    p.add_argument("--max-per-cluster", type=int, default=8)
    p.add_argument("--max-per-entity", type=int, default=10)
    p.add_argument("--max-vehicle", type=int, default=60)
    p.add_argument("--max-text-dominant", type=int, default=60)
    p.add_argument("--max-caption-similarity", type=float, default=0.45, help="Within-cluster TF-IDF cosine above which a candidate counts as a near-duplicate.")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    desc_path, meta_path = ensure_docci_files(args.docci_dir)
    candidates = load_candidates(desc_path, meta_path, set(args.splits.split(",")), args.min_short_side)
    print(f"{len(candidates)} candidates (splits={args.splits}, short side >= {args.min_short_side}, 4:3)", file=sys.stderr)

    if args.classifier in ("claude", "file"):
        if args.classifier == "claude":
            cache = args.docci_dir / f"classification_{args.claude_model}.jsonl"
            labels = classify_claude(candidates, cache, args.claude_model, args.claude_chunk_size, args.claude_workers)
        else:
            if args.classification_file is None:
                raise SystemExit("--classifier file requires --classification-file")
            labels = {}
            for line in args.classification_file.open():
                row = json.loads(line)
                labels[row["example_id"]] = row
        unlabeled = sum(c["example_id"] not in labels for c in candidates)
        if unlabeled:
            print(f"WARNING: {unlabeled} candidates have no label and are excluded", file=sys.stderr)
        candidates = [c for c in candidates if c["example_id"] in labels]
        for c in candidates:
            lab = labels[c["example_id"]]
            c.update(bucket=lab["bucket"], text_dominant=lab["text_dominant"], vehicle_focus=lab["vehicle_focus"], person_prominent=lab["person_prominent"])
    else:
        for c in candidates:
            c.update(classify_heuristic(c))

    targets = parse_targets(args.targets)
    selected = stratified_sample(candidates, targets, args)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = args.output_dir / "selection.jsonl"
    with out.open("w") as f:
        for c in sorted(selected, key=lambda c: (c["reserve"], c["bucket"], c["example_id"])):
            landscape = c["width"] >= c["height"]
            f.write(json.dumps({
                "example_id": c["example_id"],
                "image_file": c["image_file"],
                "split": c["split"],
                "bucket": c["bucket"],
                "reserve": c["reserve"],
                "cluster_id": c["cluster_id"],
                "entity_tags": c["entity_tags"],
                "text_dominant": c["text_dominant"],
                "vehicle_focus": c["vehicle_focus"],
                "person_prominent": c["person_prominent"],
                "source_width": c["width"],
                "source_height": c["height"],
                "target_width": TARGET_LONG if landscape else TARGET_SHORT,
                "target_height": TARGET_SHORT if landscape else TARGET_LONG,
                "caption": c["description"],
            }, ensure_ascii=False) + "\n")

    main_sel = [c for c in selected if not c["reserve"]]
    summary = {
        "args": {k: repo_relative(v) for k, v in vars(args).items()},
        "candidates": len(candidates),
        "candidates_per_bucket": collections.Counter(c["bucket"] for c in candidates),
        "selected_main": len(main_sel),
        "selected_reserve": len(selected) - len(main_sel),
        "main_per_bucket": collections.Counter(c["bucket"] for c in main_sel),
        "main_clusters_used": len({c["cluster_id"] for c in main_sel}),
        "main_flags": {f: sum(c[f] for c in main_sel) for f in ("text_dominant", "vehicle_focus", "person_prominent")},
        "main_orientation": collections.Counter("landscape" if c["width"] >= c["height"] else "portrait" for c in main_sel),
        "main_entity_tagged": collections.Counter(t for c in main_sel for t in c["entity_tags"]),
        "main_caption_words_median": float(np.median([len(c["description"].split()) for c in main_sel])) if main_sel else 0,
    }
    (args.output_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=2))
    print(f"Wrote {out}", file=sys.stderr)


if __name__ == "__main__":
    main()

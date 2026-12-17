"""Per-bucket view of the instruction-stage drops so far: final-1000 slots lost vs reserve still usable."""
import collections
import json
from pathlib import Path

M = Path("manifests/commoncatalog")
W = Path(".cache/cc_instr")
final = {r["example_id"]: r for r in map(json.loads, (M / "real_1000.jsonl").open())}
sel = {r["example_id"]: r for r in map(json.loads, (M / "selection.jsonl").open())}
earlier = {r["example_id"] for r in map(json.loads, (M / "drops.jsonl").open())}
ins = {r["example_id"]: r for r in map(json.loads, (W / "instructions_round1.jsonl").open())}
sideways = set(json.loads((W / "manual_flags.json").read_text())["sideways"])
dropped = {e for e, r in ins.items() if r.get("drop")} | sideways
reserve = [e for e in ins if e not in final and sel[e]["reserve"] and e not in earlier]
targets = collections.Counter(r["bucket"] for r in final.values())
lost = collections.Counter(final[e]["bucket"] for e in dropped if e in final)
spare = collections.Counter(sel[e]["bucket"] for e in reserve if e not in dropped)
print(f"{'bucket':15s} {'final now':>9s} {'dropped':>8s} {'reserve ok':>10s} {'short':>6s}")
for b in sorted(targets):
    short = max(0, lost[b] - spare[b])
    print(f"{b:15s} {targets[b]:9d} {lost[b]:8d} {spare[b]:10d} {short:6d}")
print("total dropped from final:", sum(lost.values()), " reserve usable:", sum(spare.values()),
      " short:", sum(max(0, lost[b] - spare[b]) for b in targets))

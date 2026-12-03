"""Give each rolling run a group that includes its label delay."""
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "outputs" / "results"

for f in R.glob("rolling*.json"):
    r = json.load(open(f))
    m = re.match(r"rolling_d(\d+)__(\w+?)__s\d+$", r["name"])
    if m:
        group = f"rolling_d{m.group(1)}__{m.group(2)}"
    else:
        m = re.match(r"rolling__(\w+?)__s\d+$", r["name"])
        if not m:
            continue
        group = f"rolling_d1__{m.group(1)}"  # original runs used delay 1
    r["group"] = group
    json.dump(r, open(f, "w"), indent=2)
    print(f.name, "->", group)
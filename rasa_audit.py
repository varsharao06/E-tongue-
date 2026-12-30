"""Compare literal taste mappings without running the app or the notebook."""

import ast
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def extract(sources, name):
    values = []
    for source in sources:
        if name not in source:
            continue
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                values.append(ast.literal_eval(node.value))
    if len(values) != 1:
        raise ValueError(f"Expected exactly one literal assignment to {name}")
    return values[0]


def normalize(mapping, axes):
    result = {}
    for herb, labels in mapping.items():
        if not isinstance(labels, list) or any(
            label != "" and label not in axes for label in labels
        ):
            raise ValueError("Unexpected taste label")
        result[herb] = frozenset(label for label in labels if label != "")
    return result


def load():
    app = [(ROOT / "app.py").read_text(encoding="utf-8")]
    notebook = json.loads((ROOT / "BioVistaNB.ipynb").read_text(encoding="utf-8"))
    cells = [
        "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"
    ]
    axes = extract(app, "taste_types")
    if not axes or len(axes) != len(set(axes)) or "" in axes:
        raise ValueError("Invalid chart axes")
    chart = normalize(extract(app, "herb_to_rasa"), axes)
    for name in ("herbs", "herb_to_rasa"):
        if normalize(extract(cells, name), axes) != chart:
            raise ValueError(f"Notebook mapping {name} differs from the dashboard")
    return axes, chart


def audit(axes, chart):
    profiles = set(chart.values())
    if not profiles:
        raise ValueError("No profiles")
    counts = []
    smallest = []
    for size in range(len(axes) + 1):
        valid = [
            subset
            for subset in combinations(axes, size)
            if len({profile.intersection(subset) for profile in profiles})
            == len(profiles)
        ]
        counts.append(len(valid))
        if valid and not smallest:
            smallest = valid
    return {
        "herbs": len(chart),
        "distinct_profiles": len(profiles),
        "identical_pairs": [
            (a, b) for a, b in combinations(sorted(chart), 2) if chart[a] == chart[b]
        ],
        "unused_axes": [a for a in axes if all(a not in p for p in profiles)],
        "preserving_subsets_by_size": counts,
        "smallest_preserving_subsets": smallest,
    }


if __name__ == "__main__":
    print(json.dumps(audit(*load()), indent=2))

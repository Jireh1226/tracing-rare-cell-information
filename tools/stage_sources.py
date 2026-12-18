"""Lay out archived research scripts in a fresh workspace. Does not execute them or copy outputs."""
from pathlib import Path
import argparse
import sys
import json

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
import reproduce

aliases = {
    "rare_cells_execution_2026-11-14": "",
    "rare_cells_reproduction_2026-11-18": "reproduction_20261118",
    "claude_review_2026-11-18": "claude_review_20261118",
    "neuron_sharing_2026-12-15/tests": "neuron_sharing_20261215",
    "unit_audit_2026-12-15": "unit_audit_20261215",
    "open_questions_2026-12-15/server": "open_questions_20261215",
    "superposition_test_2026-12-15/server": "superposition_test_20261215",
    "sharing_mechanism_2026-12-16/server": "sharing_mechanism_20261216"
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    out = p.parse_args().workspace.expanduser().resolve()
    if set(str(out)) & set("'\"\\\n\r") or root/"studies" in out.parents:
        p.error("Use a new folder outside studies, with a plain POSIX path.")
    reproduce.verify()
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    paths = {}
    for file in sorted((root/"studies").rglob("*.py")):
        source = file.relative_to(root/"studies")
        target = source
        for prefix, folder in aliases.items():
            if source.is_relative_to(prefix):
                target = Path(folder)/source.relative_to(prefix)
                break
        text = file.read_text().replace("/work/rare-cell-study",str(out)).replace("/work/rare-cell-project",str(out))
        compile(text,str(target),"exec")
        dest = out/target
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open("x",encoding="utf-8") as f:
            f.write(text)
        paths[source.as_posix()] = target.as_posix()
    (out/"paths.json").write_text(json.dumps(paths,indent=2)+"\n")
    print(f"Staged {len(paths)} scripts in {out}. See docs/REPRODUCTION.md for data and checkpoint dependencies.")


if __name__=="__main__":
    main()

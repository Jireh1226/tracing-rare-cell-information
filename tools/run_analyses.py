"""Rerun selected original statistical analyses from the saved records, grouped by study."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import reproduce

GROUPS = {"programs":"neuron_sharing_review", "sensitivity":"open_questions",
          "geometry":"sharing_mechanism", "superposition":"superposition_test"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group",choices=["all",*GROUPS],default="all",nargs="?")
    p.add_argument("--list",action="store_true")
    a = p.parse_args()
    inputs = (ROOT/"docs/analysis_scripts.txt").read_text().splitlines()
    jobs = [ROOT/n for n in inputs if a.group=="all" or n.startswith("studies/"+GROUPS[a.group]+"_")]
    if a.list:
        print("\n".join(str(j.relative_to(ROOT)) for j in jobs))
        return
    reproduce.verify()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    for i, script in enumerate(jobs,1):
        key = script.parents[1].name
        out = ROOT/"build"/"analyses"/key/(script.stem+".txt")
        assert script.resolve().is_relative_to(ROOT/"studies") and script.parent.name=="analysis"
        out.parent.mkdir(parents=True,exist_ok=True)
        print(f"[{i}/{len(jobs)}] {key}/{script.name}",flush=True)
        with out.open("w") as log:
            subprocess.run([sys.executable,str(script)],cwd=script.parent,env=env,stdout=log,check=True)
    reproduce.verify()
    print(f"Completed {len(jobs)} analyses. See build/analyses/.")


if __name__=="__main__":
    main()

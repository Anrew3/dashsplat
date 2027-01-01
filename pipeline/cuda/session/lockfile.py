"""Read lock.json from shell scripts (pod/bootstrap.sh) without jq.

    python3 -m pipeline.cuda.session.lockfile pip student        # one requirement per line
    python3 -m pipeline.cuda.session.lockfile model m2f_vistas   # "<repo> <revision>"
    python3 -m pipeline.cuda.session.lockfile git moge           # "<url> <commit>"
    python3 -m pipeline.cuda.session.lockfile dataset            # "<repo> <revision>"
    python3 -m pipeline.cuda.session.lockfile needs plan.json    # envs and models the planned jobs need
"""
import json
import sys
from pathlib import Path

LOCK_PATH = Path(__file__).with_name("lock.json")


def load():
    return json.loads(LOCK_PATH.read_text())


def needs(plan):
    envs, models = [], []
    for j in plan["jobs"]:
        envs += [e for e in j["envs"] if e not in envs]
        models += [m for m in j["models"] if m not in models]
    return envs, models


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    L = load()
    if a[0] == "pip":
        print("\n".join(L["pip"][a[1]]))
    elif a[0] == "model":
        m = L["models"][a[1]]
        print(m["repo"], m["revision"])
    elif a[0] == "git":
        g = L["git"][a[1]]
        print(g["url"], g["commit"])
    elif a[0] == "dataset":
        print(L["dataset"]["repo"], L["dataset"]["revision"])
    elif a[0] == "needs":
        envs, models = needs(json.loads(Path(a[1]).read_text()))
        print("envs", *envs)
        print("models", *models)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
# Reassemble the OpenI 37.2 PPO-league upload package from repo sources.
# Idempotent: safe to re-run before every upload.
set -euo pipefail
cd "$(dirname "$0")"

AUTO=/Users/jusbinzhong/python_project/project/AutoTavern
FORK=/Users/jusbinzhong/python_project/project/taverngym-37.2

mkdir -p warmstart data
# trainer + deps (single source of truth: AutoTavern repo)
cp "$AUTO/ppo_league.py" "$AUTO/league_guide.py" "$AUTO/action_limits.py" \
   "$AUTO/tavern_bc_runtime.py" "$AUTO/real_library.py" \
   "$AUTO/entity_policy.py" "$AUTO/action_identity.py" .
# guide snapshot consumed by league_guide.py
cp "$AUTO/data/recommendation-20261030.json" data/
# warm start
cp ../models/tavern_ppo_final.pt warmstart/
# opponent library + card-id map
cp ../firestone_372_library.jsonl ../bg37_id_map.json data/
# 37.2 engine fork source (no target/, no .git) for maturin build on the DCU
rm -rf taverngym_372_src
mkdir taverngym_372_src
tar -C "$FORK" --exclude target --exclude .git -cf - . | tar -C taverngym_372_src -xf -

echo "package ready: $(du -sh . | cut -f1)"

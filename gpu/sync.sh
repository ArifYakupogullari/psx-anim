#!/usr/bin/env bash
# Move files between this folder and where the GPU steps run (run it here, from the project root).
#
#   gpu/sync.sh push            copy gpu/ (scripts, prompts, lines, site.sh) to $STORE/gpu/ on the cluster
#   gpu/sync.sh pull [RUN]      copy $STORE/out/RUN (default: the latest run) to motions/raw/RUN/
#   gpu/sync.sh voices [RUN]    copy $STORE/out/tts/RUN (default: the latest voice run) to audio/voices/raw/RUN/
#   gpu/sync.sh runs            list motion and voice runs
#
# Single machine (no GPU_HOST in gpu/site.sh): the jobs ran from this folder, so push does nothing and
# pull/voices copy from the local $STORE.
# Cluster: reuses the SSH connection $GPU_SOCK if it is open; otherwise opens one that lives 10 minutes,
# so you log in once per session, not per command.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source gpu/config.sh

if [[ -n "$GPU_HOST" ]]; then
  REMOTE="$GPU_USER@$GPU_HOST"
  # BatchMode: a stale socket must not fall through to a password login (ssh does that when the master is
  # half dead: "master hello exchange failed"); then the else branch opens a fresh connection instead.
  if [[ -S "$GPU_SOCK" ]] && ssh -o BatchMode=yes -o ConnectTimeout=8 -S "$GPU_SOCK" -O check "$REMOTE" 2>/dev/null; then
    SSH="ssh -o BatchMode=yes -S $GPU_SOCK"   # reuse the connection you opened (no password)
  else
    mkdir -p "$HOME/.ssh/cm"
    SSH="ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm/%r@%h:%p -o ControlPersist=10m"
  fi
  there() { $SSH "$REMOTE" "$1"; }
  copy() { rsync -avz -e "$SSH" "$REMOTE:$1" "$2"; }
else
  there() { bash -c "$1"; }
  copy() { rsync -a "$1" "$2"; }
fi

case "${1:-}" in
  push)
    if [[ -z "$GPU_HOST" ]]; then echo "single machine (no GPU_HOST in gpu/site.sh): nothing to push"; exit 0; fi
    there "mkdir -p '$STORE/gpu' '$STORE/logs'"
    rsync -avz --exclude '.env' --exclude '*.sif' --exclude '__pycache__' -e "$SSH" \
      gpu/ "$REMOTE:$STORE/gpu/"
    echo "pushed gpu/ -> $REMOTE:$STORE/gpu/"
    ;;
  pull)
    RUN="${2:-$(there "cat '$STORE/out/LATEST'")}"
    mkdir -p "motions/raw/$RUN"
    copy "$STORE/out/$RUN/" "motions/raw/$RUN/"
    echo "copied run $RUN -> motions/raw/$RUN/"
    ;;
  voices)
    RUN="${2:-$(there "cat '$STORE/out/tts/LATEST'")}"
    mkdir -p "audio/voices/raw/$RUN"
    copy "$STORE/out/tts/$RUN/" "audio/voices/raw/$RUN/"
    echo "copied voice run $RUN -> audio/voices/raw/$RUN/"
    ;;
  runs)
    there "cd '$STORE/out' 2>/dev/null && { ls -1t | grep -v -x -e LATEST -e tts; echo \"latest motions: \$(cat LATEST 2>/dev/null)\"; echo voices:; ls -1t tts 2>/dev/null | grep -v -x LATEST; echo \"latest voices: \$(cat tts/LATEST 2>/dev/null)\"; } || echo 'no runs yet'"
    ;;
  *)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1;;
esac

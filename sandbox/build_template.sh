#!/usr/bin/env bash
# Build the sandbox image for task runs: ./sandbox/build_template.sh [TAG]
# It adds pytest and inotify-tools to sbx's `shell` image and removes the model user's sudo and
# docker access. sbx has no Dockerfile build, so this saves a configured sandbox as a template.
set -euo pipefail

TAG="${1:-compting-task:v1}"
SBX="$(command -v sbx || echo /opt/homebrew/bin/sbx)"
NAME="compting-template-build"

cleanup() { "$SBX" rm --force "$NAME" >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

# apt needs the Debian mirrors; this allows them for the build sandbox only.
"$SBX" create --no-input --no-progress --name "$NAME" shell
"$SBX" policy allow network --sandbox "$NAME" deb.debian.org
"$SBX" policy allow network --sandbox "$NAME" security.debian.org

"$SBX" exec -u root "$NAME" sh -euc '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends python3-pytest inotify-tools procps
  apt-get clean
  rm -rf /var/lib/apt/lists/*

  # Strip sudo from the model user.
  for f in /etc/sudoers /etc/sudoers.d/*; do
    [ -f "$f" ] || continue
    grep -q "agent" "$f" && sed -i "/agent/d" "$f"
  done
  for g in sudo wheel admin docker; do gpasswd -d agent "$g" >/dev/null 2>&1 || true; done
  install -d -m 700 -o root -g root /var/tmp/.harness
'

# Check before saving.
"$SBX" exec -u 1000:1000 "$NAME" sh -c 'python3 -m pytest --version && command -v inotifywait'
if "$SBX" exec -u 1000:1000 "$NAME" sudo -n true 2>/dev/null; then
  echo "ERROR: agent still has sudo" >&2; exit 1
fi
if "$SBX" exec -u 1000:1000 "$NAME" id -nG | grep -qw docker; then
  echo "ERROR: agent is still in the docker group" >&2; exit 1
fi

"$SBX" stop "$NAME"
"$SBX" template save "$NAME" "$TAG"
echo "Saved template $TAG"

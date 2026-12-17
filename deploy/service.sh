#!/usr/bin/env bash
set -euo pipefail
usage() { echo 'Usage: deploy/service.sh {start|stop|status|logs} [web]' >&2; }
[[ $# -ge 1 && $# -le 2 ]] || { usage; exit 2; }
case "$1" in start|stop|status|logs) ;; *) usage; exit 2 ;; esac
[[ "${2:-web}" == web || "${2:-web}" == all ]] || { usage; exit 2; }
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$root"
export TIANJI_AGENT_INSTANCE="${TIANJI_AGENT_INSTANCE:-$(id -un)}"
export LUNA_UID="$(id -u)" LUNA_GID="$(id -g)"
if [[ "$1" == start ]]; then
  [[ -f .env ]] || cp .env.example .env
  mkdir -p data/experiments data/state data/settings web/node_modules
  # Compose compares this label even when the bind mount paths stay the same.
  web_revision=$({
    sha256sum deploy/run-agent.sh web/index.html web/vite.config.js
    find web/src -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
  } | sha256sum)
  export TIANJI_AGENT_WEB_REVISION="${web_revision%% *}"
fi
container="tianji-agent-web-$TIANJI_AGENT_INSTANCE"
compose=(docker compose --env-file "$root/.env" -f "$root/deploy/compose.yaml")
# Compose labels are immutable. Adopt an existing installation after its live container was renamed.
owner=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project"}}' "$container" 2>/dev/null || true)
if [[ -n "$owner" ]]; then
  case "$owner" in
    "tianji-agent-$TIANJI_AGENT_INSTANCE"|"tianji-luna-mujoco-$TIANJI_AGENT_INSTANCE") compose+=(-p "$owner") ;;
    *) echo "Unexpected Compose owner of $container: $owner" >&2; exit 1 ;;
  esac
fi
case "$1" in
  start)
    # The idle web process can reconnect while independent replay encoders retain their container.
    target_file="$root/data/settings/base.json"
    publish_web_target() {
      "${compose[@]}" config --format json | python3 "$root/src/tianji_agent/console_api/target.py" "$target_file"
    }
    if [[ -n "$owner" && "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
      current_hash=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.config-hash"}}' "$container")
      target_hash=$("${compose[@]}" config --hash web | awk '{print $NF}')
      if [[ "$current_hash" != "$target_hash" ]]; then
        current_urls=$(docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$container" |
          sed -n '/^LUNA_BASE_\(PUBLIC_\)\?URL=/p' | sort)
        target_urls=$("${compose[@]}" config --format json | python3 -c '
import json,sys
env=json.load(sys.stdin)["services"]["web"]["environment"]
for key in ("LUNA_BASE_PUBLIC_URL","LUNA_BASE_URL"): print(f"{key}={env[key]}")')
        # Leave the live endpoint serving until its task and recordings finish.
        # An already scheduled publisher holds this lock through its live verification.
        if [[ "$current_urls" != "$target_urls" && -f data/state/release.lock ]]; then
          flock -s -n data/state/release.lock true || {
            echo '等待已安排的后台版本发布完成，再切换 Base。'
            flock -s data/state/release.lock true
          }
        fi
        publish_web_target
        # A change limited to endpoints needs an idle backend reload. All other
        # Compose changes still use the normal replacement and archive guard below.
        old_setting() {
          docker inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$container" | sed -n "s/^$1=//p"
        }
        existing_env_hash=$(LUNA_BASE_URL="$(old_setting LUNA_BASE_URL)" \
          LUNA_BASE_PUBLIC_URL="$(old_setting LUNA_BASE_PUBLIC_URL)" \
          "${compose[@]}" config --hash web | awk '{print $NF}')
        if [[ "$current_hash" == "$existing_env_hash" ]]; then
          echo '已选择 Agent 的 Base 连接。工作台会在当前任务和本进程的归档结束后重载。'
          exit 0
        fi
        exec 9>>data/experiments/.foreground.lock
        waited=false
        while :; do
          if flock -n 9; then
            processes=$(docker top "$container" -eo pid,args)
            pending=$(PYTHONPATH=src python3 -c '
import json
from pathlib import Path
from tianji_agent.lab.layout import archive_directories
def unfinished(path):
    manifest = json.loads(path.read_bytes())
    return not manifest.get("finalized") and (
        manifest.get("status") == "running" or
        manifest.get("video_status") in {"recording", "encoding", "pending", "queued"})
print(any(unfinished(p / "manifest.json") for p in archive_directories(Path("data/experiments"))
          if (p / "manifest.json").is_file()))')
            if [[ "$pending" == False ]] && ! grep -Eq 'tianji_agent\.(lab\.video|experiment_video) --encode' <<<"$processes"; then
              break
            fi
            flock -u 9
          fi
          if [[ "$waited" == false ]]; then
            echo '当前任务和录像归档完成后，将自动应用 Agent 配置。'
            waited=true
          fi
          sleep 5
        done
      fi
    fi
    publish_web_target
    "${compose[@]}" up -d --no-build --wait --wait-timeout 300 web
    echo 'Tianji Agent（Windows 经 SSH 转发）  http://127.0.0.1:8350/'
    ;;
  # Existing containers keep their creation-time timeout until the next compose up.
  stop) "${compose[@]}" stop --timeout 900 web ;;
  status) "${compose[@]}" ps web ;;
  logs) "${compose[@]}" logs --tail 80 --follow web ;;
esac

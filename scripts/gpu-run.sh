#!/usr/bin/env bash
# Run this repository's training and benchmarks on a Vast.ai rental.
set -euo pipefail

die() { printf 'gpu-run: %s\n' "$*" >&2; exit 1; }

usage() {
  cat <<'HELP'
Usage: scripts/gpu-run.sh COMMAND [OPTIONS]

  search                         List matching GPU offers
  up [OFFER]                     Rent an offer and wait for SSH
  setup [--torch-index URL]      Install tools and dependencies, then sync inputs
  sync                           Upload project source and local raw datasets
  run [JOB OPTIONS]              Start a detached job on the rental
  go  [JOB OPTIONS]              Rent, set up, and run
  status                         Show the remote job log and tmux status
  pull                           Download the selected job's results and predictions
  check                          Verify the completed job and the downloaded files
  extend [HOURS]                 Extend the local rental lease
  down                           Confirm and destroy the rental
  reap                           Destroy expired gpu-run rentals (for local scheduling)

Job options (run and go):
  --train VERSION                Train and evaluate a version; repeat as needed
  --evaluate VERSION             Evaluate a version; repeat as needed
  --benchmark NAME               Benchmark (default benchmark_v7)
  --jobs N                       Parallel jobs per stage (default 1)
  --workers N                    Batch simulation workers per training job (default 0)

Rental settings are optional environment variables: GPU_QUERY, GPU_OFFER,
GPU_IMAGE, GPU_DISK, GPU_LEASE_HOURS, GPU_MAX_RTT_MS, and GPU_STATE_ROOT.
Set GPU_TORCH_INDEX to use a different PyTorch wheel index for setup/go.
Authenticate vastai and configure SSH locally. Schedule reap on the machine
to enforce leases when the terminal is closed.
HELP
}

# The same checked-in file runs on the rental. Each stage completes before the
# next starts so dependent evaluations see the new checkpoints.
run_stage() {
  local stage="$1" jobs="$2" gpu_count="$3" benchmark="$4" workers="$5"
  shift 5
  local -a pids=() options
  local version pid slot=0 failed=0
  for version in "$@"; do
    options=()
    case "$stage" in
      train) options=(--workers "$workers") ;;
      evaluate) options=(--benchmark "$benchmark") ;;
    esac
    mkdir -p "results/$version"
    CUDA_VISIBLE_DEVICES=$((slot % gpu_count)) uv run --no-sync main.py \
      "$stage" "$version" "${options[@]}" > "results/$version/$stage.log" 2>&1 &
    pids+=("$!")
    slot=$((slot + 1))
    if (("${#pids[@]}" == jobs)); then
      for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
      pids=()
      ((failed == 0)) || die "$stage failed; see the per-version logs"
    fi
  done
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0)) || die "$stage failed; see the per-version logs"
}

remote_job() {
  local plan="$1" benchmark="$2" jobs="$3" workers="$4"
  local -a prepare=() train=() evaluate=()
  local version needs_prepare needs_train checkpoint
  while IFS=$'\t' read -r version needs_prepare needs_train checkpoint; do
    if [[ "$needs_prepare" == yes ]]; then prepare+=("$version"); fi
    if [[ "$needs_train" == yes ]]; then train+=("$version"); fi
    evaluate+=("$version")
  done < "$plan"

  local gpu_list gpu_count
  gpu_list="$(nvidia-smi -L)"
  gpu_count="$(grep -c '^GPU ' <<< "$gpu_list")"
  export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  uv run --no-sync python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

  # The first preparation and evaluation build their shared caches.
  if (("${#prepare[@]}")); then
    run_stage prepare 1 "$gpu_count" "$benchmark" "$workers" "${prepare[0]}"
    run_stage prepare "$jobs" "$gpu_count" "$benchmark" "$workers" "${prepare[@]:1}"
  fi
  run_stage train "$jobs" "$gpu_count" "$benchmark" "$workers" "${train[@]}"
  run_stage evaluate 1 "$gpu_count" "$benchmark" "$workers" "${evaluate[0]}"
  run_stage evaluate "$jobs" "$gpu_count" "$benchmark" "$workers" "${evaluate[@]:1}"
}

STATE_ROOT="${GPU_STATE_ROOT:-$HOME/.local/state/gpu-run}"

# Vast.ai instance labels are "gpu-run:<key>" so reap can find rentals even
# if their ID was never saved locally.
destroy_verified() {
  local id="$1"
  vastai destroy instance "$id" -y >/dev/null 2>&1 || true
  # Trust the instance list, not the CLI exit code.
  vastai show instances --raw | python3 -c '
import json, sys
gone = all(str(r["id"]) != sys.argv[1] for r in json.load(sys.stdin))
sys.exit(0 if gone else 1)' "$id"
}

clear_state() {
  rm -f "$1/instance_id" "$1/ssh_host" "$1/ssh_port" "$1/expires_at" "$1/rate" \
    "$1/started_at" "$1/benchmark" "$1/job_started_at" "$1/gpu-plan.tsv" "$1/job.log" "$1/known_hosts"
}

# reap works across all repos, so it runs before the repo config is read.
reap() {
  mkdir -p "$STATE_ROOT"
  local now listing dir key fd ids id failed
  now="$(date +%s)"
  listing="$(vastai show instances --raw)" || { echo "$(date -Is) reap: cannot list instances; nothing done" >&2; exit 1; }
  for dir in "$STATE_ROOT"/*/; do
    [[ -f "$dir/expires_at" ]] || continue
    key="$(basename "$dir")"
    exec {fd}>"$dir/lock"
    if ! flock -n "$fd"; then
      exec {fd}>&-
      continue
    fi
    if (( now >= $(cat "$dir/expires_at") )); then
      ids="$(python3 -c '
import json, sys
label = sys.argv[1]
print(" ".join(str(r["id"]) for r in json.load(sys.stdin) if r.get("label") == label))' "gpu-run:$key" <<<"$listing")"
      failed=0
      for id in $ids; do
        if destroy_verified "$id"; then
          echo "$(date -Is) reaped instance $id ($key), lease expired"
        else
          echo "$(date -Is) could not confirm destroy of $id ($key); will retry" >&2
          failed=1
        fi
      done
      (( failed == 0 )) && clear_state "$dir"
    fi
    exec {fd}>&-
  done
}


if [[ "${1:-}" == "remote-job" ]]; then
  shift
  remote_job "$@"
  exit
fi

if [[ "${1:-}" == "reap" ]]; then
  reap
  exit
fi

case "${1:-}" in
  ""|-h|--help|help) usage; exit ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${GPU_QUERY:=num_gpus=1 gpu_ram>=8 reliability>0.98 inet_down>200 rentable=true}"
: "${GPU_DISK:=350}"
: "${GPU_IMAGE:=vastai/pytorch}"
: "${GPU_OFFER:=}"
: "${GPU_LEASE_HOURS:=4}"

[[ "$GPU_LEASE_HOURS" =~ ^[1-9][0-9]*$ ]] || die "GPU_LEASE_HOURS must be a whole number of hours, got '$GPU_LEASE_HOURS'"

REPO="$(basename "$(pwd)")"
KEY="$REPO-$(printf '%s' "$(pwd -P)" | sha1sum | cut -c1-8)"
STATE="$STATE_ROOT/$KEY"
REMOTE_DIR="/root/work/ml-motion-artifact-removal"
mkdir -p "$STATE"

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile="$STATE/known_hosts" -o ServerAliveInterval=30)

# Serialise state changes for this repo with reap and other commands.
lock_state() {
  # go runs up and run in one process; a second flock on a new descriptor would wait on itself.
  [[ -n "${LOCK_FD:-}" ]] && return 0
  exec {LOCK_FD}>"$STATE/lock"
  flock -w 600 "$LOCK_FD" || die "another gpu-run command is holding the lock"
}

load_instance() {
  [[ -f "$STATE/instance_id" ]] || die "no instance; run 'scripts/gpu-run.sh up' first"
  INSTANCE_ID="$(cat "$STATE/instance_id")"
  SSH_HOST="$(cat "$STATE/ssh_host")"
  SSH_PORT="$(cat "$STATE/ssh_port")"
}

remote() { ssh "${SSH_OPTS[@]}" -p "$SSH_PORT" "root@$SSH_HOST" "$@"; }

# One rsync per path, 8 at a time: a single ssh stream tops out far below the link speed.
rsync_up() {
  printf '%s\0' "$@" | xargs -0 -P 8 -I{} \
    rsync -aLR --exclude .git --exclude __pycache__ -e "ssh ${SSH_OPTS[*]} -p $SSH_PORT" {} "root@$SSH_HOST:$REMOTE_DIR/"
}

# One-line lease status. Prints nothing when no lease exists.
banner() {
  [[ -f "$STATE/instance_id" && -f "$STATE/expires_at" ]] || return 0
  local now left rate spent mins warn=""
  now="$(date +%s)"
  left=$(( $(cat "$STATE/expires_at") - now ))
  rate="$(cat "$STATE/rate" 2>/dev/null || echo 0)"
  spent="$(python3 -c "print(round(($now - $(cat "$STATE/started_at" 2>/dev/null || echo "$now")) / 3600 * $rate, 2))")"
  if (( left <= 0 )); then
    echo "gpu-run: instance $(cat "$STATE/instance_id") lease EXPIRED; reap will destroy it. Run 'scripts/gpu-run.sh extend' to keep it." >&2
    return 0
  fi
  mins=$(( left / 60 ))
  (( mins < 30 )) && warn=" (under 30 min left)"
  echo "gpu-run: instance $(cat "$STATE/instance_id") ($REPO) has ${mins} min left${warn}, about \$${spent} spent at \$${rate}/hr. 'scripts/gpu-run.sh extend' adds ${GPU_LEASE_HOURS} h." >&2
}

cmd_search() {
  vastai search offers "$GPU_QUERY" --storage "$GPU_DISK" -o dph --raw | python3 -c '
import json, sys
rows = json.load(sys.stdin)[:15]
for r in rows:
    print(r["id"], r["gpu_name"], round(r["gpu_ram"]/1024, 1), "GB",
          round(r["dph_total"], 3), "$/hr", "rel", round(r["reliability"], 3),
          "down", round(r["inet_down"]), "Mbps", r.get("geolocation"))
'
}

cmd_up() {
  lock_state
  [[ -f "$STATE/instance_id" ]] && die "already have instance $(cat "$STATE/instance_id"); run 'scripts/gpu-run.sh down' first"
  local offer="${1:-$GPU_OFFER}"
  if [[ -z "$offer" ]]; then
    offer="$(vastai search offers "$GPU_QUERY" --storage "$GPU_DISK" -o dph --raw | python3 -c 'import json,sys; r=json.load(sys.stdin); print(r[0]["id"] if r else "")')"
    [[ -n "$offer" ]] || die "no offers match GPU_QUERY"
  fi
  [[ "$offer" =~ ^[0-9]+$ ]] || die "offer must be a numeric Vast.ai offer ID"
  [[ ! -f "$STATE/expires_at" ]] || die "an earlier rental attempt may still exist; inspect Vast.ai before retrying"
  # Record the lease first so reap can recover an interrupted create request.
  date +%s > "$STATE/started_at"
  echo $(( $(date +%s) + GPU_LEASE_HOURS * 3600 )) > "$STATE/expires_at"
  echo "renting offer $offer (label gpu-run:$KEY)"
  local id
  if ! id="$(vastai create instance "$offer" --image "$GPU_IMAGE" --disk "$GPU_DISK" --ssh --direct --label "gpu-run:$KEY" --raw | python3 -c 'import json,sys; print(json.load(sys.stdin)["new_contract"])')"; then
    die "rent failed; check 'vastai show instances' for a stray instance labelled gpu-run:$KEY"
  fi
  echo "$id" > "$STATE/instance_id"
  echo "instance $id created; waiting for SSH"
  for _ in $(seq 1 60); do
    local info status host port dph
    info="$(vastai show instance "$id" --raw)"
    status="$(echo "$info" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("actual_status") or "")')"
    # Prefer the direct address: the ssh relay is slower and refused connections mid-download once.
    read -r host port < <(echo "$info" | python3 -c '
import json, sys
r = json.load(sys.stdin)
direct = (r.get("ports") or {}).get("22/tcp") or []
if r.get("public_ipaddr") and direct:
    print(r["public_ipaddr"], direct[0]["HostPort"])
else:
    print(r.get("ssh_host") or "", r.get("ssh_port") or "")')
    dph="$(echo "$info" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("dph_total") or 0)')"
    if [[ "$status" == "running" && -n "$host" && -n "$port" ]]; then
      echo "$host" > "$STATE/ssh_host"
      echo "$port" > "$STATE/ssh_port"
      echo "$dph" > "$STATE/rate"
      if ssh "${SSH_OPTS[@]}" -o ConnectTimeout=5 -p "$port" "root@$host" true 2>/dev/null; then
        echo "ssh ready: root@$host:$port"
        # A distant host can bottleneck large transfers even if SSH works.
        local rtt
        rtt="$(ping -c 5 -W 3 "$host" 2>/dev/null | awk -F/ '/^rtt/ {printf "%d", $5}' || true)"
        if [[ -n "$rtt" ]] && (( rtt > ${GPU_MAX_RTT_MS:-150} )); then
          echo "round trip ${rtt} ms is over ${GPU_MAX_RTT_MS:-150} ms; destroying instance $id"
          destroy_verified "$id" && clear_state "$STATE"
          die "rented host too far away (${rtt} ms); pick another offer"
        fi
        echo "round trip ${rtt:-unknown} ms"
        return 0
      fi
    fi
    sleep 10
  done
  die "instance $id not reachable after 10 minutes; lease is kept, check 'vastai show instance $id'"
}

cmd_extend() {
  lock_state
  [[ -f "$STATE/expires_at" ]] || die "no instance to extend"
  local hours="${1:-$GPU_LEASE_HOURS}" now base
  [[ "$hours" =~ ^[1-9][0-9]*$ ]] || die "hours must be a whole number, got '$hours'"
  now="$(date +%s)"
  base="$(cat "$STATE/expires_at")"
  (( base < now )) && base="$now"
  echo $(( base + hours * 3600 )) > "$STATE/expires_at"
  echo "lease extended by ${hours} h"
}

find_raw_datasets() {
  datasets=()
  local dataset
  for dataset in ds007420 ds006377 ds005929 rest_movie_working_memory; do
    if [[ -d "data/raw/$dataset" ]]; then datasets+=("data/raw/$dataset/"); fi
  done
  (("${#datasets[@]}")) || die "put the selected datasets under data/raw before syncing"
}

cmd_sync() {
  find_raw_datasets
  load_instance
  remote "mkdir -p $REMOTE_DIR"
  rsync_up scripts/gpu-run.sh src main.py pyproject.toml uv.lock "${datasets[@]}"
}

cmd_setup() {
  load_instance
  remote "command -v tmux >/dev/null && command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux rsync)"
  remote "command -v uv >/dev/null || test -x ~/.local/bin/uv || curl -fsSL https://astral.sh/uv/install.sh | sh"
  cmd_sync
  local setup='uv sync --locked'
  if [[ -n "${GPU_TORCH_INDEX:-}" ]]; then
    local index
    printf -v index '%q' "$GPU_TORCH_INDEX"
    setup+=" && uv pip install --reinstall-package torch 'torch==2.14.1' --index-url $index"
  fi
  remote "export PATH=\$HOME/.local/bin:\$PATH; cd $REMOTE_DIR && $setup && nvidia-smi -L"
}

parse_job_options() {
  benchmark=benchmark_v7
  jobs=1
  workers=0
  train_versions=()
  eval_versions=()
  while (($#)); do
    (($# >= 2)) || die "$1 requires a value"
    case "$1" in
      --train) train_versions+=("$2") ;;
      --evaluate) eval_versions+=("$2") ;;
      --benchmark) benchmark="$2" ;;
      --jobs) jobs="$2" ;;
      --workers) workers="$2" ;;
      *) die "unknown job option: $1" ;;
    esac
    shift 2
  done
  [[ "$jobs" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be positive"
  [[ "$workers" =~ ^(0|[1-9][0-9]*)$ ]] || die "--workers must be nonnegative"
  (("${#train_versions[@]}" + "${#eval_versions[@]}" > 0)) || die "specify --train or --evaluate"
}

build_plan() {
  PYTHONPATH=src uv run --no-sync python - "$benchmark" "${train_versions[@]}" -- "${eval_versions[@]}" <<'PYTHON'
import sys

from benchmark.settings import BENCHMARKS
from methods.registry import REGISTRY

benchmark, *targets = sys.argv[1:]
if benchmark not in BENCHMARKS:
    sys.exit(f"Unknown benchmark: {benchmark}")

separator = targets.index("--")
try:
    train = {REGISTRY.lookup(name).name for name in targets[:separator]}
    resolved = (REGISTRY.lookup(name) for name in targets if name != "--")
    versions = {version.name: version for version in resolved}
except ValueError as error:
    sys.exit(str(error))

for version in versions.values():
    if version.name in train and not version.trainable:
        sys.exit(f"{version.name} does not train its own checkpoint.")
    checkpoint = version.checkpoint_version if version.uses_checkpoint else "-"
    if checkpoint != "-" and checkpoint not in train and not version.checkpoint_file.is_file():
        sys.exit(f"Missing checkpoint for {version.name}: {version.checkpoint_file}")
    print(
        version.name,
        "yes" if version.uses_checkpoint else "no",
        "yes" if version.name in train else "no",
        checkpoint,
        sep="\t",
    )
PYTHON
}

cmd_run() {
  lock_state
  load_instance
  (( $(cat "$STATE/expires_at") > $(date +%s) )) || die "lease expired; extend it first"
  if remote "tmux has-session -t job 2>/dev/null"; then
    die "a job is already running; check status first"
  fi

  local version needs_prepare needs_train checkpoint command
  local -A trained=() uploaded=()
  while IFS=$'\t' read -r version needs_prepare needs_train checkpoint; do
    if [[ "$needs_train" == yes ]]; then trained["$version"]=1; fi
  done <<< "$plan"
  while IFS=$'\t' read -r version needs_prepare needs_train checkpoint; do
    if [[ "$checkpoint" != "-" && -z "${trained[$checkpoint]:-}" &&
          -z "${uploaded[$checkpoint]:-}" ]]; then
      rsync_up "results/$checkpoint/model.pt"
      uploaded["$checkpoint"]=1
    fi
  done <<< "$plan"

  printf '%s\n' "$plan" | remote "cat > $REMOTE_DIR/gpu-plan.tsv"
  printf -v command '%q ' bash scripts/gpu-run.sh remote-job gpu-plan.tsv "$benchmark" "$jobs" "$workers"
  {
    printf '%s\n' 'export PATH="$HOME/.local/bin:$PATH"'
    printf 'cd %q || exit 1\n' "$REMOTE_DIR"
    printf '%s\n' "$command"
  } | remote "cat > $REMOTE_DIR/job.sh"

  printf '%s\n' "$plan" > "$STATE/gpu-plan.tsv"
  printf '%s\n' "$benchmark" > "$STATE/benchmark"
  date +%s > "$STATE/job_started_at"
  remote "tmux new -d -s job 'bash $REMOTE_DIR/job.sh > $REMOTE_DIR/job.log 2>&1; echo EXIT \$? >> $REMOTE_DIR/job.log'"
  echo "Job started. Use scripts/gpu-run.sh status."
}

cmd_status() {
  load_instance
  remote "tail -n 20 $REMOTE_DIR/job.log 2>/dev/null || echo 'no job.log yet'; tmux ls 2>/dev/null || true"
}

job_paths() {
  local version
  while IFS=$'\t' read -r version _; do
    printf '%s\n' "results/$version" "data/processed/$version"
  done < "$STATE/gpu-plan.tsv"
}

transfer_results() {
  local path parent
  local -a options=("$@") pids=()
  local pid failed=0
  while IFS= read -r path; do
    parent="$(dirname -- "$path")"
    mkdir -p "$parent" || return 1
    rsync -a "${options[@]}" -e "ssh ${SSH_OPTS[*]} -p $SSH_PORT" \
      "root@$SSH_HOST:$REMOTE_DIR/$path" "$(realpath "$parent")/" &
    pids+=("$!")
    if (("${#pids[@]}" == 8)); then
      for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
      pids=()
    fi
  done < <(job_paths)
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  return "$failed"
}

cmd_pull() {
  lock_state
  load_instance
  [[ -f "$STATE/gpu-plan.tsv" ]] || die "no job recorded for this rental"
  transfer_results
  rsync -a -e "ssh ${SSH_OPTS[*]} -p $SSH_PORT" \
    "root@$SSH_HOST:$REMOTE_DIR/job.log" "$STATE/job.log"
}

cmd_check() {
  lock_state
  load_instance
  [[ -f "$STATE/gpu-plan.tsv" && -f "$STATE/job.log" ]] || die "pull the job results first"
  [[ "$(tail -n 1 "$STATE/job.log")" == "EXIT 0" ]] || die "the pulled job log does not show a successful exit"
  [[ "$(stat -c %Y "$STATE/job.log")" -ge "$(cat "$STATE/job_started_at")" ]] || die "the log predates the current job"
  local pending
  pending="$(transfer_results --dry-run --itemize-changes)" || die "could not compare remote files"
  # Some providers print a login banner even for noninteractive connections.
  pending="$(sed '/^Welcome/d; /^Have fun/d; /^$/d' <<< "$pending")"
  [[ -z "$pending" ]] || die "downloaded files differ from the rental; pull again"
  uv run --no-sync python - "$STATE" <<'PYTHON'
import json
import sys
from pathlib import Path

state = Path(sys.argv[1])
benchmark = (state / "benchmark").read_text().strip()
started = int((state / "job_started_at").read_text())
for row in (state / "gpu-plan.tsv").read_text().splitlines():
    name, _, trained, _ = row.split("\t")
    result = Path("results") / name
    paths = [result / f"evaluation_{benchmark}.json"]
    if benchmark == "benchmark_v7":
        paths.extend(
            Path("data/processed") / name / f"denoised_{prefix}{benchmark}.npz"
            for prefix in ("", "motion_", "natural_motion_")
        )
    if trained == "yes":
        paths.extend(result / file for file in ("model.pt", "training.json", "train.log"))
    for path in paths:
        if not path.is_file() or int(path.stat().st_mtime) < started:
            sys.exit(f"Missing or stale output: {path}")
        if path.suffix == ".json":
            json.loads(path.read_text())
        elif path.suffix == ".pt":
            import torch

            torch.load(path, map_location="cpu", weights_only=True)
print("Pulled job outputs verified.")
PYTHON
}

cmd_down() {
  lock_state
  load_instance
  read -r -p "destroy instance $INSTANCE_ID (remote files are lost)? [y/N] " ans
  [[ "$ans" == "y" ]] || die "aborted"
  destroy_verified "$INSTANCE_ID" || die "could not confirm instance $INSTANCE_ID is gone; state kept so you can retry"
  clear_state "$STATE"
  echo "destroyed $INSTANCE_ID"
}


command="$1"
shift
[[ "$command" == search ]] || banner
case "$command" in
  search) cmd_search ;;
  up) cmd_up "${1:-}" ;;
  extend) cmd_extend "${1:-}" ;;
  setup)
    if (($#)); then
      [[ "$#" == 2 && "$1" == --torch-index ]] || die "setup accepts --torch-index URL"
      GPU_TORCH_INDEX="$2"
    fi
    cmd_setup
    ;;
  sync) cmd_sync ;;
  run|go)
    parse_job_options "$@"
    plan="$(build_plan)" || die "could not build the job plan"
    if [[ "$command" == go ]]; then
      find_raw_datasets
      cmd_up
      cmd_setup
    fi
    cmd_run
    ;;
  status) cmd_status ;;
  pull) cmd_pull ;;
  check) cmd_check ;;
  down) cmd_down ;;
  *) usage >&2; die "unknown command: $command" ;;
esac

#!/bin/bash
# Pod start command (passed in the create request as dockerStartCmd; see plan.pod_spec). Runs before anything else
# on the pod and does not depend on the Mac: if the controller, the network or the session code fails, this still
# ends the bill.
#   DS_MAX_S    hard wall clock from container start (plan max_hours)
#   DS_IDLE_S   no progress for this long -> terminate (progress = /workspace/session/heartbeat touched by the
#               runner while a job makes output or the GPU is busy)
#   DS_GRACE_S  after /workspace/session/done (plan finished or failed): time for the Mac to sync, then terminate
# Terminates through RunPod's REST API with the pod-scoped RUNPOD_API_KEY that RunPod injects into the pod (the
# owner's key never comes here); the header goes to curl on stdin (--config -), not argv. Fallback: stop PID 1.
stopself() {
  echo "selfguard: $1" >>/workspace/session/selfguard.log 2>/dev/null
  if [[ -n "${RUNPOD_API_KEY:-}" && -n "${RUNPOD_POD_ID:-}" ]]; then
    for _ in 1 2 3; do
      printf 'header = "Authorization: Bearer %s"\n' "$RUNPOD_API_KEY" |
        curl --config - --fail --silent --max-time 20 -X DELETE "https://rest.runpod.io/v1/pods/$RUNPOD_POD_ID" \
          >/dev/null && break
      sleep 5
    done
  fi
  kill -TERM 1
}
MAX=${DS_MAX_S:-14400}; IDLE=${DS_IDLE_S:-600}; GRACE=${DS_GRACE_S:-600}
mkdir -p /workspace/session
T0=$(date +%s); echo "$T0" >/workspace/session/boot_epoch
(
  while sleep 15; do
    now=$(date +%s)
    (( now - T0 >= MAX )) && { stopself "wall clock ${MAX}s"; break; }
    hb=$(stat -c %Y /workspace/session/heartbeat 2>/dev/null || echo "$T0")
    (( hb < T0 )) && hb=$T0
    if [[ -f /workspace/session/done ]]; then
      d=$(stat -c %Y /workspace/session/done)
      (( now - d >= GRACE )) && { stopself "plan finished, grace over"; break; }
    elif (( now - hb >= IDLE )); then
      stopself "idle ${IDLE}s"; break
    fi
  done
) &
set -e; umask 077; mkdir -p /root/.ssh /run/sshd
printf '%s\n' "$PUBLIC_KEY" >/root/.ssh/authorized_keys
for name in PATH LD_LIBRARY_PATH LIBRARY_PATH CPATH CUDA_HOME; do printf 'export %s=%q\n' "$name" "${!name}"; done >/root/rs-ngc-paths
if ! test -x /usr/sbin/sshd; then export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y --no-install-recommends openssh-server rsync; fi
ssh-keygen -A
exec /usr/sbin/sshd -D -e -o PermitRootLogin=prohibit-password -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no

"""The RunPod API key: read it, keep it in memory, never let it leave this process except as an HTTPS header.

Sources, in order:
  1. env var RUNPOD_API_KEY (set it for one shell only: `export RUNPOD_API_KEY=$(security find-generic-password
     -s dashsplat-runpod -w)` keeps it out of shell history; never put it in a file or a command argument)
  2. macOS Keychain, generic password with service `dashsplat-runpod`
     (`security find-generic-password -s dashsplat-runpod -w`; the key comes back on stdout, it is not an argument,
     so `ps` never shows it)

Rules this module enforces / helps enforce:
  - the key is never written to disk, logs, git or a child's argv; `Redactor` scrubs it from anything we print
  - child processes that need it get it on stdin (the controller-side guard), not argv and not a file
  - the owner's key never goes to the pod; the pod terminates itself with the pod-scoped RUNPOD_API_KEY that RunPod
    injects into every pod (pod/selfguard.sh), or by stopping its own PID 1
"""
import os
import re
import subprocess
import sys

KEYCHAIN_SERVICE = "dashsplat-runpod"
ENV_VAR = "RUNPOD_API_KEY"
_KEY_RE = re.compile(r"^[A-Za-z0-9_\-]{16,128}$")


class NoKey(RuntimeError):
    pass


def _from_keychain(service=KEYCHAIN_SERVICE, runner=subprocess.run):
    if sys.platform != "darwin":
        return None
    try:
        r = runner(["security", "find-generic-password", "-s", service, "-w"], capture_output=True, text=True,
                   timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() or None


def get_api_key(env=None, runner=subprocess.run):
    """-> (key, source). Raises NoKey (with instructions, never the key) when absent or malformed."""
    env = os.environ if env is None else env
    key, src = env.get(ENV_VAR), "env"
    if not key:
        key, src = _from_keychain(runner=runner), "keychain"
    if not key:
        raise NoKey(f"no RunPod API key: set {ENV_VAR} for this shell or store it in the Keychain "
                    f"(pipeline/cuda/session/README.md, service '{KEYCHAIN_SERVICE}')")
    key = key.strip()
    if not _KEY_RE.match(key):
        raise NoKey(f"the RunPod API key from {src} does not look like a key (unexpected characters or length)")
    return key, src


def have_key(env=None, runner=subprocess.run):
    try:
        get_api_key(env, runner)
        return True
    except NoKey:
        return False


class Redactor:
    """Replace every occurrence of the secrets with a marker (logs, exceptions, HTTP error bodies)."""

    def __init__(self, *secrets):
        self.secrets = [s for s in secrets if s]

    def __call__(self, text):
        text = str(text)
        for s in self.secrets:
            text = text.replace(s, "[REDACTED]")
            if len(s) > 12:  # partial echoes (truncated error bodies)
                text = text.replace(s[:12], "[REDACTED]")
        return text


def child_env_without_key(env=None):
    """A copy of the environment for child processes (ssh, tar, git) with the key removed."""
    e = dict(os.environ if env is None else env)
    e.pop(ENV_VAR, None)
    return e


def assert_not_in_argv(argv, key):
    """Guard for every subprocess we start while the key is loaded."""
    if key and any(key in str(a) for a in argv):
        raise RuntimeError("refusing to start a process with the API key on its command line")

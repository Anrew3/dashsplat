"""Minimal RunPod client over HTTPS (urllib): the key travels only in the Authorization header of this process.

Not runpodctl: runpodctl keeps the key in ~/.runpod/config.toml (a file on disk) and some of its commands take it as
an argument. Endpoints (RunPod REST v1, https://rest.runpod.io/v1, and GraphQL for the balance):
  POST   /pods              create      GET /pods          list      GET /pods/{id}   get
  DELETE /pods/{id}         terminate   POST /pods/{id}/stop          stop (keeps the volume; we always terminate)
  POST   https://api.runpod.io/graphql  {myself {clientBalance currentSpendPerHr}}  (Bearer header, never a key in the URL query)
Field names were taken from RunPod's public API docs and the repo's earlier controller (run_pod.py); a live call
whose response lacks an expected field raises ApiShape, and the session terminates instead of guessing (POD-VERIFY:
the first live `up` prints the raw field names it saw, redacted).

`transport` is injectable: tests and every dry run use FakeTransport, so no request can leave the machine.
"""
import json
import urllib.error
import urllib.request

from pipeline.cuda.session.apikey import Redactor

REST = "https://rest.runpod.io/v1"
GRAPHQL = "https://api.runpod.io/graphql"


class ApiError(RuntimeError):
    pass


class ApiShape(ApiError):
    pass


def urllib_transport(method, url, headers, body, timeout):
    req = urllib.request.Request(url, data=body, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


class FakeTransport:
    """Records calls; answers from a script. Used by tests and dry runs (never touches the network)."""

    def __init__(self, answers=None):
        self.calls, self.answers = [], list(answers or [])

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append(dict(method=method, url=url, headers=dict(headers), body=json.loads(body) if body else None))
        if self.answers:
            status, obj = self.answers.pop(0)
            return status, json.dumps(obj).encode()
        return 200, b"{}"


class RunPod:
    def __init__(self, key, transport=urllib_transport, timeout=30):
        if transport is urllib_transport and not key:
            raise ApiError("no key")
        self._key, self.transport, self.timeout = key, transport, timeout
        self.redact = Redactor(key)

    def _call(self, method, url, obj=None):
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "User-Agent": "dashsplat-session/1"}
        body = json.dumps(obj).encode() if obj is not None else None
        try:
            status, raw = self.transport(method, url, headers, body, self.timeout)
        except OSError as e:
            raise ApiError(self.redact(f"{method} {url}: {type(e).__name__}: {e}")) from None
        text = raw.decode(errors="replace") if raw else ""
        if status >= 400:
            raise ApiError(self.redact(f"{method} {url}: HTTP {status}: {text[:300]}"))
        try:
            return json.loads(text) if text else {}
        except ValueError:
            raise ApiShape(self.redact(f"{method} {url}: not JSON: {text[:200]}")) from None

    # ---- pods
    def create_pod(self, spec):
        p = self._call("POST", f"{REST}/pods", spec)
        if "id" not in p:
            raise ApiShape(f"create: no 'id' in response (fields: {sorted(p)})")
        return p

    def list_pods(self):
        p = self._call("GET", f"{REST}/pods")
        return p if isinstance(p, list) else p.get("pods", p.get("data", []))

    def get_pod(self, pod_id):
        return self._call("GET", f"{REST}/pods/{pod_id}")

    def terminate_pod(self, pod_id):
        return self._call("DELETE", f"{REST}/pods/{pod_id}")

    def stop_pod(self, pod_id):
        return self._call("POST", f"{REST}/pods/{pod_id}/stop")

    # ---- account
    def balance(self):
        """-> (clientBalance $, currentSpendPerHr $/h)."""
        r = self._call("POST", GRAPHQL, {"query": "query { myself { clientBalance currentSpendPerHr } }"})
        try:
            me = r["data"]["myself"]
            return float(me["clientBalance"]), float(me["currentSpendPerHr"])
        except (KeyError, TypeError, ValueError):
            raise ApiShape(f"balance: unexpected response shape {sorted(r) if isinstance(r, dict) else type(r)}") from None


def ssh_endpoint(pod):
    """(ip, port) of the pod's public 22/tcp mapping, or None while it is still starting."""
    ip = pod.get("publicIp") or (pod.get("runtime") or {}).get("publicIp")
    pm = pod.get("portMappings") or {}
    port = pm.get("22") or pm.get(22)
    if not port:  # older shape: runtime.ports [{privatePort, publicPort, ip, isIpPublic}]
        for p in (pod.get("runtime") or {}).get("ports") or []:
            if p.get("privatePort") == 22 and p.get("isIpPublic"):
                ip, port = p.get("ip"), p.get("publicPort")
    return (ip, int(port)) if ip and port else None


def cost_per_hr(pod):
    for k in ("costPerHr", "adjustedCostPerHr"):
        if pod.get(k) is not None:
            return float(pod[k])
    raise ApiShape(f"pod has no costPerHr (fields: {sorted(pod)})")

"""HTTP clients for DeepSeek and ShopSimulator."""

from functools import partial
from ipaddress import ip_address
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen


class HTTPRequestError(RuntimeError):
    def __init__(self, service, detail, status=None):
        super().__init__(f"{service}: {detail}")
        self.status = status


def post_json(url, payload, headers, timeout, service, *, open_request=None):
    request = Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with (open_request or urlopen)(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as exc:
        with exc:
            detail = exc.read(2048).decode("utf-8", errors="replace")
        token = headers.get("Authorization", "").removeprefix("Bearer ")
        if token:
            detail = detail.replace(token, "[redacted]")
        raise HTTPRequestError(service, f"HTTP {exc.code} {detail}", exc.code) from exc
    except (URLError, OSError) as exc:
        raise HTTPRequestError(service, str(exc)) from exc
    try:
        result = json.loads(body)
    except (ValueError, UnicodeError) as exc:
        raise HTTPRequestError(service, "response is not valid JSON") from exc
    if not isinstance(result, dict):
        raise HTTPRequestError(service, "response must be a JSON object")
    return result


def _is_loopback(host):
    if host in {"localhost", "localhost."}:
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


class DeepSeekClient:
    def __init__(
        self,
        api_key,
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        thinking=True,
        max_tokens=8192,
        timeout=120,
        transport=post_json,
    ):
        self.model = model
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.thinking = thinking
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.transport = transport

    def complete(self, messages, tools):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "thinking": {"type": "enabled" if self.thinking else "disabled"},
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        for attempt in range(3):
            try:
                return self.transport(
                    self.endpoint, payload, self.headers, self.timeout, "DeepSeek"
                )
            except HTTPRequestError as exc:
                if exc.status not in {429, 500, 502, 503, 504} or attempt == 2:
                    raise
                time.sleep(2 ** attempt)


class ShopClient:
    def __init__(self, base_url="http://127.0.0.1:5700", timeout=45, transport=None):
        self.endpoint = f"{base_url.rstrip('/')}/api/shop_agent"
        self.timeout = timeout
        if transport is None:
            transport = post_json
            if _is_loopback(urlsplit(self.endpoint).hostname):
                opener = build_opener(ProxyHandler({}))
                transport = partial(post_json, open_request=opener.open)
        self.transport = transport
        self._slot = None

    def _call(self, payload):
        response = self.transport(self.endpoint, payload, {}, self.timeout, "ShopSimulator")
        result = response.get("result")
        if not isinstance(result, dict):
            raise RuntimeError("ShopSimulator response is missing result")
        if result.get("error"):
            raise RuntimeError(f"ShopSimulator: {result['error']}")
        return result

    def reset(self, task_id):
        if self._slot is not None:
            raise RuntimeError("Release the previous environment slot before resetting")
        result = self._call({"action": "reset", "idx": task_id})
        slot = result.get("env_idx")
        if type(slot) is not int or slot < 0:
            raise RuntimeError("ShopSimulator reset did not return a valid env_idx")
        self._slot = slot
        return result

    def _action(self, operation, response):
        if self._slot is None:
            raise RuntimeError("Reset the environment before sending an action")
        return self._call({"action": operation, "env_idx": self._slot, "response": response})

    def step(self, action):
        return self._action("interact", action)

    def terminate(self, reason):
        return self._action("terminate", reason)

    def release(self):
        if self._slot is None:
            return None
        slot = self._slot
        self._slot = None
        return self._call({"action": "release_one", "env_idx": slot})

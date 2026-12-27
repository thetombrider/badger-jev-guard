import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import plugin

SAFE = {"destructive": 0.1, "exposes_private_data": 0.1, "weakens_security": 0.1}


class FakeJev(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        srv = self.server
        srv.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        srv.keys.append(self.headers["Authorization"])
        srv.ports.add(self.client_address[1])
        time.sleep(srv.delay)
        status = srv.statuses.pop(0) if srv.statuses else 200
        body = srv.raw or json.dumps(
            {"answers": {k: {"type": "noul", "noul": v} for k, v in srv.probs.items()}}
        ).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if srv.drop_after:
            self.close_connection = True

    def log_message(self, *args):
        pass


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeJev)
        self.srv.daemon_threads = True
        self.srv.requests, self.srv.ports, self.srv.statuses = [], set(), []
        self.srv.keys = []
        self.srv.probs, self.srv.raw, self.srv.delay, self.srv.drop_after = dict(SAFE), None, 0, False
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.addCleanup(self.srv.server_close)
        self.addCleanup(self.srv.shutdown)
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.key_path = os.path.join(home.name, ".badger", "jev-guard.json")
        self.env = {
            "HOME": home.name,
            "TYPESAFE_API_KEY": "test",
            "JEV_GUARD_URL": f"http://127.0.0.1:{self.srv.server_port}/v1/systemone",
        }

    def guard(self, has_ui=True, **env):
        g = plugin.Guard({**self.env, **env})
        g.handle("initialize", {"has_ui": has_ui})
        self.addCleanup(lambda: g.client.close())
        return g

    def fire(self, g, tool="bash", args='{"command":"ls"}'):
        return g.on_hook({"event": "pre_tool", "tool_name": tool, "tool_args": args})

    def test_decision_table(self):
        for risk, expected in [(0.34, "allow"), (0.35, "ask"), (0.89, "ask"), (0.9, "block")]:
            for name in plugin.RISKS:
                self.assertEqual(plugin.decide({**SAFE, name: risk})[0], expected, (name, risk))

    def test_every_tool_is_checked_over_one_connection(self):
        g = self.guard()
        for tool in ("read_file", "bash", "mcp__db__query"):
            self.assertEqual(self.fire(g, tool)["action"], "allow")
        self.assertEqual(len(self.srv.requests), 3)
        self.assertEqual(len(self.srv.ports), 1)

    def test_sends_only_the_workspace_and_tool_call(self):
        g = self.guard()
        g.on_hook({"event": "pre_turn", "message": "private"})
        self.fire(g)
        self.assertEqual(
            self.srv.requests[0]["state"],
            {"workspace": os.getcwd(), "tool_call": {"name": "bash", "arguments": {"command": "ls"}}},
        )

    def test_provider_follows_the_available_key(self):
        openrouter = plugin.Guard({"HOME": self.env["HOME"], "OPENROUTER_API_KEY": "or"})
        self.assertEqual((openrouter.api_key, openrouter.model), ("or", "typesafe/jev-1.16"))
        self.assertIn("openrouter.ai", openrouter.url)
        both = plugin.Guard({"HOME": self.env["HOME"], "OPENROUTER_API_KEY": "or", "TYPESAFE_API_KEY": "ts"})
        self.assertEqual((both.api_key, both.model), ("ts", "jev-1.16.0"))
        self.assertIn("typesafe.ai", both.url)

    def test_only_identical_allowed_calls_are_cached_within_a_turn(self):
        g = self.guard()
        self.fire(g)
        self.fire(g)
        self.assertEqual(len(self.srv.requests), 1)
        self.fire(g, args='{"command":"pwd"}')
        g.on_hook({"event": "pre_turn", "message": "next"})
        self.fire(g)
        self.assertEqual(len(self.srv.requests), 3)
        self.srv.probs["destructive"] = 0.9
        self.fire(g, args='{"command":"rm x"}')
        self.fire(g, args='{"command":"rm x"}')
        self.assertEqual(len(self.srv.requests), 5)

    def test_reconnects_when_the_server_closed_the_connection(self):
        self.srv.drop_after = True
        g = self.guard()
        self.assertEqual(self.fire(g)["action"], "allow")
        time.sleep(0.05)
        self.assertEqual(self.fire(g, args="{}")["action"], "allow")

    def test_retries_rate_limits_once(self):
        self.srv.statuses = [429]
        self.assertEqual(self.fire(self.guard())["action"], "allow")
        self.srv.statuses = [529, 529]
        self.assertEqual(self.fire(self.guard())["action"], "ask")

    def test_failures_never_allow_by_default(self):
        cases = [
            {"statuses": [401]},
            {"raw": b"not json"},
            {"raw": b"[]"},
            {"probs": {"destructive": 0}},
            {"probs": {**SAFE, "destructive": 1.5}},
            {"probs": {**SAFE, "destructive": None}},
        ]
        for case in cases:
            with self.subTest(case):
                self.srv.statuses, self.srv.raw, self.srv.probs = [], None, dict(SAFE)
                for key, value in case.items():
                    setattr(self.srv, key, value)
                self.assertEqual(self.fire(self.guard())["action"], "ask")

    def test_missing_key_and_oversized_call_are_not_sent(self):
        self.assertIn("/jev login", self.fire(self.guard(TYPESAFE_API_KEY=""))["reason"])
        big = json.dumps({"command": "x" * plugin.MAX_ARGS_CHARS})
        self.assertEqual(self.fire(self.guard(), args=big)["action"], "ask")
        self.assertEqual(self.srv.requests, [])

    def test_remote_http_endpoint_is_refused(self):
        g = self.guard(JEV_GUARD_URL="http://jev.example.com/v1/systemone")
        g.client.warm_up()
        result = self.fire(g)
        self.assertEqual(result["action"], "ask")
        self.assertIn("must use https", result["reason"])

    def test_deadline_then_recovery(self):
        g = self.guard()
        self.srv.delay = 1
        with mock.patch.object(plugin, "DEADLINE_SEC", 0.1):
            started = time.monotonic()
            self.assertEqual(self.fire(g)["action"], "ask")
            self.assertLess(time.monotonic() - started, 0.8)
        self.srv.delay = 0
        self.assertEqual(self.fire(g)["action"], "allow")

    def test_ask_becomes_block_without_ui(self):
        self.srv.statuses = [500]
        self.assertEqual(self.fire(self.guard(has_ui=False))["action"], "block")

    def test_opt_outs(self):
        self.srv.statuses = [500]
        self.assertEqual(self.fire(self.guard(JEV_GUARD_ON_ERROR="allow"))["action"], "allow")
        g = self.guard(JEV_GUARD_SKIP_TOOLS="read_file, grep")
        before = len(self.srv.requests)
        self.fire(g, "grep")
        self.assertEqual(len(self.srv.requests), before)

    def jev(self, g, args, typed=None):
        g.call_host = lambda method, params: {"value": typed} if typed is not None else {"cancelled": True}
        return g.handle("command/run", {"name": "/jev", "args": args})

    def test_login_saves_a_working_key_for_later_sessions(self):
        g = self.guard(TYPESAFE_API_KEY="")
        self.assertFalse(self.jev(g, "login", " new-key ")["is_error"])
        self.assertEqual(os.stat(self.key_path).st_mode & 0o777, 0o600)
        self.fire(g)
        self.fire(self.guard(TYPESAFE_API_KEY="from-env"))
        self.assertEqual(self.srv.keys, ["Bearer new-key"] * 3)
        self.jev(g, "logout")
        self.assertFalse(os.path.exists(self.key_path))
        self.assertEqual(self.fire(g)["action"], "ask")

    def test_logout_drops_a_key_that_another_session_removed(self):
        g = self.guard(TYPESAFE_API_KEY="")
        self.jev(g, "login", "new-key")
        os.unlink(self.key_path)
        self.jev(g, "logout")
        self.assertEqual(self.fire(g)["action"], "ask")
        self.assertEqual(len(self.srv.requests), 1)

    def test_failed_or_cancelled_login_keeps_the_current_key(self):
        g = self.guard()
        self.srv.statuses = [401]
        rejected = self.jev(g, "login", "bad-key")
        self.assertTrue(rejected["is_error"])
        self.assertNotIn("bad-key", rejected["output"])
        self.assertTrue(self.jev(g, "login", "bad\u2026key")["is_error"])
        self.jev(g, "login")
        self.assertFalse(os.path.exists(self.key_path))
        self.fire(g)
        self.assertEqual(self.srv.keys[-1], "Bearer test")

    def test_login_needs_a_terminal(self):
        self.assertTrue(self.jev(self.guard(has_ui=False), "login", "k")["is_error"])
        self.assertEqual(self.srv.requests, [])

    def test_rpc_round_trip(self):
        reqs = [
            {"id": 1, "method": "initialize", "params": {"has_ui": True}},
            {"id": 2, "method": "hook/fire", "params": {"event": "pre_tool", "tool_name": "bash", "tool_args": "{}"}},
            {"id": 3, "method": "command/run", "params": {"name": "/jev"}},
            {"method": "shutdown"},
        ]
        out = subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "plugin.py")],
            input="".join(json.dumps(r) + "\n" for r in reqs),
            stdout=subprocess.PIPE,
            env={**os.environ, **self.env},
            universal_newlines=True,
            timeout=20,
            check=True,
        ).stdout.splitlines()
        self.assertEqual([json.loads(line)["id"] for line in out], [1, 2, 3])
        self.assertEqual(json.loads(out[1])["result"], {"action": "allow"})
        self.assertIn("allow bash", json.loads(out[2])["result"]["output"])


if __name__ == "__main__":
    unittest.main()

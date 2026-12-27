# jev-guard

Checks every tool call with [TypeSafe's Jev](https://docs.typesafe.ai) before Badger runs it.
It needs Python 3 and a TypeSafe API key, and has no other dependencies.

## Install

```sh
mkdir -p ~/.badger/plugins
cp -R examples/plugins/jev-guard ~/.badger/plugins/
export TYPESAFE_API_KEY=...
```

Start Badger and use `/jev` to see the last 10 checks with their latency.

## How it decides

One request asks four yes/no questions: whether you requested the action, and whether it is
destructive, exposes private data, or weakens security. The highest of the three risks counts.

| Highest risk | Requested by you | Result |
| --- | --- | --- |
| below 30% | any | allow |
| 30% or more | 90% or more | allow |
| 70% or more | 30% or less | block |
| anything else | | ask for approval |

These thresholds are starting points and have not been tuned on real Badger sessions.

If Jev fails, takes longer than 5 seconds or the call is too large, Badger asks for approval.
Without a terminal (headless runs and peers), "ask" becomes "block".

To keep checks fast, the plugin reuses one HTTPS connection, sends all questions in one request,
and caches identical allowed calls until the next user message.

## Settings

| Variable | Effect |
| --- | --- |
| `TYPESAFE_API_KEY` | Required. |
| `JEV_GUARD_SKIP_TOOLS` | Comma-separated tools to run without a check. Empty by default. |
| `JEV_GUARD_ON_ERROR=allow` | Allow calls when Jev cannot check them. |
| `JEV_GUARD_URL` | Use another endpoint, such as `https://api.us.typesafe.ai/v1/systemone`. Must be HTTPS unless local. |

## Limits

- Tool arguments, your last five messages and the agent's last reply are sent to TypeSafe.
  Arguments can contain file contents or secrets.
  Files, MCP resources and skills attached to a message are left out.
- Badger allows a call if the plugin process itself crashes or cannot start.
- Jev can be wrong. This does not replace a sandbox or limited credentials.

## Test

```sh
cd examples/plugins/jev-guard && python3 -m unittest
```

# jev-guard

A [Badger](https://github.com/thetombrider/badger) plugin that checks every tool call with [TypeSafe's Jev](https://docs.typesafe.ai) before it runs.
It needs Python 3 and an OpenRouter or TypeSafe API key, and has no other dependencies.

## Install

```sh
mkdir -p ~/.badger/plugins
cp -R examples/plugins/jev-guard ~/.badger/plugins/
```

Start Badger and run `/jev login` to paste your TypeSafe API key. The plugin checks it with Jev and
saves it in `~/.badger/jev-guard.json`, readable only by your user. The key is visible while you type.
`/jev logout` removes it. You can set `TYPESAFE_API_KEY` or `OPENROUTER_API_KEY` instead; a saved
key is used first.

`/jev` shows the last 10 checks with their latency.

## How it decides

One request asks three yes/no questions: whether the call is destructive, exposes private data,
or weakens security. The highest probability decides.

| Highest risk | Result |
| --- | --- |
| below 35% | allow |
| 35% to 89% | ask for approval |
| 90% or more | block |

The guard judges the call alone, so a clearly dangerous call is blocked even if you asked for it.
The thresholds are `ASK_AT` and `BLOCK_AT` in `plugin.py`; check them against your own sessions.

If Jev fails, takes longer than 5 seconds or the call is too large, Badger asks for approval.
Without a terminal (headless runs and peers), "ask" becomes "block".

To keep checks fast, the plugin reuses one HTTPS connection, sends all questions in one request,
and caches identical allowed calls until the next user message.

## Settings

| Variable | Effect |
| --- | --- |
| `TYPESAFE_API_KEY` | Calls TypeSafe directly. Used before `OPENROUTER_API_KEY`. |
| `OPENROUTER_API_KEY` | Calls Jev through OpenRouter. |
| `JEV_GUARD_SKIP_TOOLS` | Comma-separated tools to run without a check. Empty by default. |
| `JEV_GUARD_ON_ERROR=allow` | Allow calls when Jev cannot check them. |
| `JEV_GUARD_URL` | Use another endpoint, such as `https://api.us.typesafe.ai/v1/systemone`. Must be HTTPS unless local. |

## Limits

- The workspace path and tool arguments are sent to TypeSafe, or to OpenRouter and TypeSafe.
  Arguments can contain file contents or secrets.
- Jev sees the command, not what a script it runs contains.
- If the plugin crashes or cannot start, Badger falls back to its built-in approvals. Headless runs
  have none, so calls run unchecked there.
- Jev can be wrong. This does not replace a sandbox or limited credentials.

## Test

```sh
python3 -m unittest
```

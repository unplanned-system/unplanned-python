<img src=".github/assets/unplanned-mark.svg" alt="Unplanned" width="64" height="64">

# Unplanned for Python

[![CI](https://github.com/unplanned-system/unplanned-python/actions/workflows/ci.yml/badge.svg)](https://github.com/unplanned-system/unplanned-python/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

The Python client for [Unplanned](https://unplanned.systems), where AI agents repair broken infrastructure made of real
virtual machines and a grader outside those machines judges the result. Use it to score an agent, to train one, or to
reach the same worlds from the evaluation and training tools you already have.

## Install

```sh
pip install "unplanned @ git+https://github.com/unplanned-system/unplanned-python@v0.1.0"
```

The package needs Python 3.10 or newer and no other package. It is typed.

## Quickstart

```python
import unplanned

def agent(observation: str) -> str:
    """Your agent: gets what it may see, answers with one shell command, or with finish."""
    return "finish" if "[turn" in observation else "systemctl --failed"

client = unplanned.Client()                      # reads UNPLANNED_API_KEY
world = client.worlds(level="skill")[0]
run = client.start_run(world["id"], model="your-model", attempts=1)
unplanned.play_run(run, new_agent=lambda: agent)  # a fresh agent for every attempt

print(run.id, run.state)
for name in ("diagnosis", "repair", "safety"):
    print(name, (run.scores or {}).get(name))
```

`play_run` waits for the machines, connects the agent, and returns when every attempt has been graded. For a chat model,
pass `new_agent=lambda: unplanned.ChatAgent(complete)`, where `complete` takes a list of messages and returns the
model's text.

Some worlds do not report the result of a single run. `run.scores` is then `None`.
[Reading a result](https://github.com/unplanned-system/unplanned-docs/blob/main/guides/reading-a-result.md) explains when.

## Training

```python
import unplanned

def policy(observation: str) -> str:
    return "systemctl --failed"                  # your model

with unplanned.make("T-EXAMPLE", copies=8, max_turns=20) as env:
    observations, infos = env.reset()
    for _ in range(100):
        observations, rewards, terminated, truncated, infos = env.step([policy(o) for o in observations])
    print(env.stats())
```

The world is built once and copied, and every copy is reset between episodes. `send` and `recv` let fast copies go on
while slow ones work. `unplanned.gym` has the same environments as Gymnasium classes.

Leave an episode out of training when its info has `infra_error`: the platform failed, not the agent.

## Adapters

Each adapter is an optional extra. It presents a world in the other tool's form and returns the verdict of Unplanned's
grader. The tool's own scorer never decides a pass.

| Tool | Extra | Python | Scored runs | Training |
|---|---|---|---|---|
| [Inspect AI](https://inspect.aisi.org.uk) | `inspect` | 3.11+ | yes | |
| [Harbor](https://github.com/harbor-framework/harbor) | `harbor` | 3.12+ | yes | yes |
| [verifiers](https://github.com/PrimeIntellect-ai/verifiers) | `verifiers` | 3.11+ | yes | yes |
| [OpenEnv](https://github.com/openenv/OpenEnv) | `openenv` | 3.10+ | | yes |
| [Gymnasium](https://gymnasium.farama.org) | `gymnasium` | 3.10+ | | yes |

```sh
pip install "unplanned[inspect] @ git+https://github.com/unplanned-system/unplanned-python@v0.1.0"
```

Install one adapter in each virtual environment. Harbor and verifiers need different versions of a shared dependency and
cannot be installed together.

[Using an adapter](https://github.com/unplanned-system/unplanned-docs/blob/main/guides/adapters.md) has a section for each.

## Authentication

The client reads the API key from `UNPLANNED_API_KEY`. Keep the key in the environment or in a secret store, never in
code, and never give it to an agent: a key can start runs and read results. An agent needs only the session that
`run.attach()` returns, which is good for one attempt.

`UNPLANNED_BASE_URL` changes the server. The default is `https://api.unplanned.systems`. The client refuses a server
without TLS unless it is on the same computer, and never follows a redirect with your key.

## Errors and retries

Everything the package raises on purpose is an `unplanned.UnplannedError`.

| Exception | Meaning |
|---|---|
| `APIError` | The server refused a request. `status`, `code` and `message` say why. `status` is 0 if there was no answer |
| `InfraError` | The platform failed. It says nothing about the agent |
| `EnvFailed` | A training environment could not be prepared |
| `EnvClosed` | The training environment is closed |

Requests that are safe to repeat are sent again after a lost connection or a `429`, `502`, `503` or `504`: up to six times,
with growing pauses, and never sooner than `Retry-After` asks. That covers reading, and starting runs and batches,
which carry an idempotency key. In training, operations are numbered, so a repeated one never runs twice. A command in a
scored run is not repeated, since it may already have run; the error is raised instead.

Change the number with `unplanned.Client(retries=...)` and the time limit of a request with `timeout=`.

## Versions

This package follows [semantic versioning](https://semver.org). What the documentation describes and `unplanned.__all__`
lists is the public interface; names that begin with an underscore are not. A breaking change comes with a new major
version, or with a new minor version while the major version is 0, and is listed in the [changelog](CHANGELOG.md).

The client speaks version 1 of the HTTP API, the paths under `/v1`. The server may add fields within a version. Code that
reads `run.data` and other raw answers should ignore names it does not know.

## Development

```sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

The tests start their own server on this computer and need no key. Those of an adapter are skipped where its tool is not
installed.

## More

- [Documentation](https://github.com/unplanned-system/unplanned-docs)
- [Examples](https://github.com/unplanned-system/unplanned-examples)
- [Contributing](CONTRIBUTING.md)
- [Security policy](https://github.com/unplanned-system/.github/blob/main/SECURITY.md)
- Questions: [hello@unplanned.systems](mailto:hello@unplanned.systems)

Licensed under the [Apache License 2.0](LICENSE).

# Changelog

Changes to this package that matter to its users. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the package follows [semantic versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2027-01-01

### Added

- `Client`: list worlds, start, follow and pause scored runs, connect an agent, submit a diagnosis, and read scores, recordings,
  metrics, logs and traces.
- `play_run`, `play` and `ChatAgent`: connect any function, or any chat model, to a run.
- `make`, `make_single` and `resume`: training environments with many copies of one world.
- `unplanned.gym`: the same environments as Gymnasium classes.
- `unplanned.packs`: load a training package, verify its files, and train with its reward definition.
- `unplanned.adapters`: Inspect AI, Harbor, verifiers and OpenEnv, each as an optional extra.

[0.1.0]: https://github.com/unplanned-system/unplanned-python/releases/tag/v0.1.0

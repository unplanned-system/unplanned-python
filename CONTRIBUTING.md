# Contributing

Thank you for helping to improve this package.

## Reporting a problem

Open an [issue](https://github.com/unplanned-system/unplanned-python/issues) with the version of the package and of
Python, what you did, what you expected, and the full error. Remove API keys, session tokens and the contents of
worlds first. Worlds are confidential: describe a problem with one by its code only, and write to
[hello@unplanned.systems](mailto:hello@unplanned.systems) for anything more.

Report a vulnerability as the [security policy](https://github.com/unplanned-system/.github/blob/main/SECURITY.md)
describes, not in an issue.

## Proposing a change

1. Open an issue first for anything larger than a correction, so that the approach is agreed before you write it.
2. Add a test that fails without your change.
3. Run the checks:

   ```sh
   PYTHONPATH=src python3 -m unittest discover -s tests
   python3 -m pip install mypy && python3 -m mypy
   ```

4. Open a pull request that says what changes for a user of the package.

The package has no dependencies, and adapters import theirs only when they are used. Please keep it so.

Releases are built from Unplanned's main source tree. An accepted pull request is applied there and reaches this
repository with the next release.

By contributing you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).

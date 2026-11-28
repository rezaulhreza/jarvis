# Contributing

## Before you open a pull request

Run the tests and the linter. Neither needs a network or a real model.

```bash
pip install -e ".[all,dev]"
pytest
ruff check jarvis tests
```

If you change the web UI, also run `npm run build` and `npm run lint` in the `web` folder.

## Commit messages

Write the subject line in the imperative mood ("Add feature", not "Added feature"), in 72 characters or fewer. Leave a blank line after the subject. Use the body to say what changed and why.

Do not add AI attribution, such as a `Co-Authored-By: Claude` line.

```
Fix authentication bug
```

## Keep personal details out

This repository is public. Do not put personal details, account ids, tokens or paths from your own machine in code, tests, docs or fixtures.

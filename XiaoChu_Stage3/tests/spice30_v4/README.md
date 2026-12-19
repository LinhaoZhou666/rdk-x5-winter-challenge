The three v4 test scripts come from the original separate v4 patch test suite. Only the tests are copied here; they import the **integrated** source in `src/voice`, not an old patch implementation. From the project root:

```bash
PYTHONPATH="$PWD/src/voice" python -B tests/spice30_v4/checks.py
PYTHONPATH="$PWD/src/voice" python -B tests/spice30_v4/regression.py
PYTHONPATH="$PWD/src/voice" python -B tests/spice30_v4/clue_checks.py
```

These are offline contract/replay tests, not independent camera-label accuracy measurements.

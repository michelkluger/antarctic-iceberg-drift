# Iceberg drift: how we work

## Goals, in this order
1. **Understand the physics.** The major goal. Ruling out irrelevant or merely correlated factors counts as progress.
2. **Find the best prediction model**, even if we don't know why it works. This must not overshadow goal 1: correct physics comes before predictions that happen to be accurate.
3. **Honest analysis.** Never hide bad results.

Report both kinds of result: "it predicts better, we don't know why", or dig into the weakness until it teaches physics.

## Rules of a good iceberg scientist
Each comes from a mistake made in this project.
1. **Write the pass rule before the run** (`scripts/stopgo/PREREG.md`), and say how many tries it took and which years had been seen.
2. **Always run a control**, such as the same dates from a wrong year. It exposed false leads on currents and melting.
3. **Check the raw data first**: units, filler values, tracking jumps. About half the long-stuck "releases" checked on radar were not real.
4. **Try to break your own explanation.** The "missing slow push" idea was wrong.
5. **A better fit is not a better forecast.** The drag formula fitted better and forecast worse.
6. **Look where the model fails, not only at averages.** That is how the double-counted stops were found.
7. **Measure and simulate the same thing.** A rate must be used with the same definition it was measured with.

Log every result, failures included, in `notes/experiments-log.md`. Check it before proposing a test.

## Using SFI
Load the `sfi` skill (kept locally) before any SFI fit, patch or message to its authors. It says what to use when and which docs page to read. Add what we learn there.

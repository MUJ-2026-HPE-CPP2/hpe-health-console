# Realistic failures for the live simulation

The default live-simulation fleet makes every failing drive's error counters climb. Real drives
often give little or no warning, so the model looks better there than it should.
`src/live_sim/recorded_failures.py` builds a second fleet where each failing drive replays the
recorded readings of a real drive of the same model that failed between 31 July and
30 September 2026. The model was trained and tuned on rows up to 16 June 2026.

The default fleet and its numbers do not change. Site, racks, failure dates and healthy drives'
readings are the same in both. The failing drives themselves differ.

## Run it

```
uv run python scripts/compare_live_fleets.py                # default fleet and three draws
uv run python scripts/compare_live_fleets.py --allow-gaps   # also accept records with missing days
HPE_LIVE_SIM_ROOT=data/live_simulation/recorded_failures_0 make web-demo   # show draw 0
```

A draw is one random choice of 32 real failures.

## Results over 30 simulated days

| | Default | Draw 0 | Draw 1 | Draw 2 | Draws together |
|---|---|---|---|---|---|
| Failing drives at the warn line on day 3 | 30/32 | 16/32 | 16/32 | 18/32 | 50/96 (52%) |
| Failing drives at the warn line before failing | 32/32 | 21/32 | 21/32 | 20/32 | 62/96 (65%) |
| Prevented, every request approved at once | 32/32 | 18/32 | 18/32 | 18/32 | 54/96 (56%) |
| Prevented, no request answered | 23/32 | 13/32 | 9/32 | 11/32 | 33/96 (34%) |
| Healthy drives acted on | 11 | 10 | 10 | 11 | |

"Prevented" is the simulator's rule: the agent acted before the failure date.

**Check against the real scores.** In the recorded Q3 scores, the same 96 real failures reached the
warn line 69 times (72%) over the same days. The simulation scores them lower (65%). The cause of
that gap has not been established.

## Limits

- 32 failures a draw is few, so a single draw's percentage is rough.
- 2% of the drives fail in 30 days, far above the real fleet's rate. This gives enough failures to
  measure. It also means precision and cost figures from this fleet do not carry over.
- The main results use only real failures with unbroken daily records. With `--allow-gaps`, two
  draws flagged 18/32 and 26/32 before failure.
- The model was not retrained and no threshold was changed.

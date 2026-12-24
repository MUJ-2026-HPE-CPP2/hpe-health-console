# Synthetic daily scoring demo

This is an opt-in demonstration path for a daily CSV the frozen model cannot score. The React console at http://127.0.0.1:8600 is the operator interface. A day with the prior 30 days on disk is scored with `frozen_runs/stack_chrono_h30_seed0` even when this flag is set.

## Enable

Start the console with:

```bash
HPE_ENABLE_SYNTHETIC_SCORING=1 make web-demo
```

The heuristic runs only when fewer than 30 prior days are stored, or the frozen model folder is missing. The page labels those numbers as simulation scores. With the flag absent or set to any value other than `1`, a day the frozen model cannot score stays not scored.

## How the demo score is produced

The demo scorer reads the mapped daily upload and uses available SMART counters from this weighted, normalized heuristic:

| SMART counter | Weight | Normalization cap |
|---|---:|---:|
| `smart_5_raw` | 0.25 | 100 |
| `smart_197_raw` | 0.25 | 50 |
| `smart_198_raw` | 0.20 | 50 |
| `smart_196_raw` | 0.15 | 50 |
| `smart_187_raw` | 0.10 | 50 |
| `smart_188_raw` | 0.05 | 50 |

Only columns present in the uploaded file contribute; their weights are renormalized. The result is bounded to [0, 0.99], with a small 0.01 baseline. The demo watch threshold is 0.20.

## Safety and interpretation

- Results identify the scorer as `synthetic_smart_heuristic`.
- Every result is marked `simulation_only: true` and includes an explicit notice.
- The operational agent is not invoked for synthetic results.
- These values are not calibrated failure probabilities, are not predictions from the frozen model, and must not be used for real drive-health decisions.
- Disable the flag for normal frozen-model operation.

## Verified local demonstration

A synthetic daily CSV dated 2026-10-01 containing 120 drives across six sites was accepted and scored through the intake API. The API returned 120 scored drives, zero unscored drives, and a site-level breakdown. All drives were below the demo watch threshold in that sample. This is a workflow/UI smoke test, not a model-performance evaluation.

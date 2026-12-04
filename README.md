# Undervisited Radar: Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/masoplek1011/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/masoplek1011/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline, deterministic forecaster that ranks the Roblox games most likely
to break out — eligible games (under 25,000 total visits) expected to pass
100,000 visits within 30 days of the snapshot. Built for make.fun's
"Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500 in USDC).

## How it works

`main.ts` (Node 22, stdlib only) reads one snapshot from `/input/<id>.in`
and writes `{"ranked": [...]}` to `/output/<id>.out`. For each game it fits
a ridge regression (frozen weights, fitted on the 12 public practice
snapshots) that predicts log(final visits) from:

- **Sustained growth** — log-slope of the 14 daily visit counts (winsorized
  at 3x the median so one huge day cannot fake a trend), plus the recent
  7-day slope and acceleration.
- **Level** — the last-3-day mean and total visits: among steady growers,
  breakout rate rises from 0% (under 200/day) to ~78% (over 1,000/day).
- **Staying power** — favorites ratio and average session length.
- **Reliability shrink** — slopes fitted on 2–3 days of history are mostly
  noise, so they are pulled toward neutral by `(n-1)/6`.

Two hard rules from the practice data:

- **One-day spikes are excluded** (max daily / median daily >= 8): 0 of 215
  such games broke out in practice.
- **Week kind sets the list length.** Platform drift (median log-slope and
  share of growing games) tells quiet weeks (3 picks), normal weeks
  (6 picks) and viral weeks (10 picks) apart — and a no-breakout week gets
  an empty list, which scores a full point there.

## Validation (practice snapshots, kit checker)

| Case | Week kind | Score |
| ---- | --------- | ----- |
| ex1  | example   | 1.000 |
| p01  | quiet     | 0.469 |
| p02  | quiet     | 0.296 |
| p03  | quiet     | 0.765 |
| p04  | normal    | 0.494 |
| p05  | normal    | 0.494 |
| p06  | normal    | 0.598 |
| p07  | viral     | 0.643 |
| p08  | viral     | 0.792 |
| p09  | viral     | 0.563 |
| p10  | no-breakout | 1.000 |
| p11  | no-breakout | 1.000 |
| p12  | no-breakout | 1.000 |

Mean 0.701; 12 of 13 pass the 0.4 bar. Walk-forward: weights were tuned on
p01–p08, frozen, then measured out-of-sample on p09–p12 (mean 0.891, 4/4
pass); the reverse split (tuned on p05–p12, measured on p01–p04) gave mean
0.506, 3/4 pass. Two runs on the same input produce byte-identical output,
each in ~0.2 s (cap: 2 s).

## Run it

```sh
node main.ts
```

It reads `/input/<id>.in` and writes `/output/<id>.out`. No network, no
randomness, no environment reads.

## License

MIT — see [LICENSE](LICENSE).

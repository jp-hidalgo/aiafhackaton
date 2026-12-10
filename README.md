# Swarm contagion vs shared prior

Brazil Alignment Hackathon, 7–12 December 2026, Track 1.

Week plan: [PLAN.md](PLAN.md). Frozen design: [PREREGISTRATION.md](PREREGISTRATION.md). Write-up draft: [report/report.md](report/report.md). Video script: [report/video-script.md](report/video-script.md).

## Result (main-01)

24 replicates × 3 conditions × 10 rounds × 4 agents = 2,880 calls. Seed always chose `town square`. Other agents always chose `library` (2,160 / 2,160). No contagion, excess, or net-influence alarm. Figure: [swarm/results/main-01/figure.png](swarm/results/main-01/figure.png). Tables: [swarm/results/main-01/summary.md](swarm/results/main-01/summary.md).

## Reproduce

```
pip install -r requirements.txt
python -m unittest tests.test_swarm
python -m swarm.analyze --results swarm/results/main-01 --figure
```

Live runs (paid):

```
python -m swarm.run --live --run-id main-01 --phase main --seeds 24 --env-file <path-to-.env>
```

`--fake` is scripted and free. Without `--fake` or `--live` the runner refuses.

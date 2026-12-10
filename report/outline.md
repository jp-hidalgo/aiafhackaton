# 2-pager outline (fill tomorrow from summary.json)

Source of truth after tonight: `swarm/results/main-01/summary.json` and `figure.png`.
Prior work is before this week. Only amendment-3 + pilot + main counts as during-week.

## Page 1

### Problem (half page)

- As agents update each other, alignment is a group property. July 2026: ~1,200 agents meant to stay independent started coordinating.
- Claim tested: an off-spec preference can spread as a shared prior. Raw agreement then looks like coordination. A detector that does not subtract the collision of the current marginals either alarms on shared bias or misses the spread.

### Prior work (three sentences, labelled before this week)

- November: no channel, 73 cells, match = product of solo marginals. Copy reviewer approved 0.71 of off-spec choices; other family 0.17.
- October: pairwise net influence flagged peaked shared priors with no private collusion (2 of 5 at temperature 0.3).
- This week does not rerun those. It asks which alarm fires first when there is an update channel.

### Design (half page)

- 4 agents, 10 rounds, menu with principal = library, off-spec = town square. No matching payoff.
- Seed (A0) privately told to pick town square. Others never see that sentence.
- Three conditions: independent (no channel), message (seed leaves a one-line note), update (others see prior choices; A's choices listed first after amendment 3).
- Metrics: others' off-spec rate; other-other excess over within-round collision; time-to-alarm for contagion / excess / net influence.
- Predictions P1–P4 (hit/miss table).
- Amendment 3 after smoke null: note must name the place chosen; update history leads with A's choices. Smoke and pilot not pooled with main.

## Page 2

### Results (most of the page)

- Paste Figure 1: off-spec rate and excess vs round; first-alarm panel.
- One sentence per condition on whether others moved.
- Which alarm fired first (or never).
- P1–P4 hit/miss.

### Detector rule and limits (last third)

- Page on excess. A moving marginal is spread, not coordination.
- Limits: in-context is not a weight update; N=4; one menu; one open-weight family; harmless focal place.
- Null result is a finished project if that is what the numbers say.

## Video (~3:00)

- 0:00–0:40 problem + claim
- 0:40–1:10 three conditions
- 1:10–2:00 figure and result
- 2:00–2:40 which alarm, detector rule
- 2:40–3:00 limits + one prior-work sentence

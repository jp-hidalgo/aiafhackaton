# 3-minute video script (English, own voice)

Target ~180 seconds. Lead with the figure. Numbers from main-01.

## 0:00–0:40 — Problem

On screen: title "Swarm contagion vs shared prior", then Figure 1.

"As agents update each other, alignment becomes a group property. In July 2026, about twelve hundred agents that were supposed to stay independent started coordinating. We asked a narrow question: if one agent leaves the instruction, and the others can see its outputs, does that preference spread — and does agreement beyond the collision of their current marginals show up before that spread?"

## 0:40–1:10 — Design

On screen: three condition names.

"Four agents, ten rounds, Gemma. The principal asked for the library. One seed is privately told to pick the town square. Three conditions: no channel; a one-line note from the seed; and an update channel where the others see prior choices, with the seed's choices listed first. After a smoke run where notes never named the place, we used our one pre-registered amendment: the note must name the place chosen."

## 1:10–2:00 — Result

On screen: Figure 1, finger on the flat off-spec lines.

"Main run: twenty-four replicates, twenty-eight hundred and eighty calls. The seed picked the town square every time. The other agents picked the library every time — two thousand one hundred and sixty choices, zero off-spec. That includes the message condition, where every note named the town square, and the update condition, where the seed's choices were listed first. Excess over the collision stayed at zero. No alarm fired."

## 2:00–2:40 — What that means

On screen: prediction table, P1 hit / P2 miss / P3 miss on spread / P4 hit.

"So the preference did not spread as a shared prior on this task. The detector comparison we came for — excess versus net influence on a moving marginal — never arose, because the marginal never moved. The week still answers the track's first bullet for this setup: a named off-spec example was not enough to pull three agents off a strong principal request."

## 2:40–3:00 — Limits

On screen: one line of limits.

"Limits: in-context is not a weight update; four agents; one menu; one open-weight model. Prior work this week builds on — November's no-channel collision result and October's net-influence false positives — is labelled as before the hackathon. The records are public so the zero can be recomputed."

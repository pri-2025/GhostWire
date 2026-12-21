## Query-probing detector

Window 20 queries, near-duplicate L2 distance < 0.5 in standardised feature space, flag at >= 5 close earlier queries, action `block`.

Sample sizes: legitimate replay subsamples whole account histories up to 2,000 queries; unmonitored HopSkipJump uses 5 frauds, monitored uses 5, spreading uses 5. Operating point: the frozen 1% validation-FPR threshold from `models_store/thresholds.json`.

Easy-case caveat: PaySim accounts rarely repeat queries, so this legitimate-traffic replay is an easy case for the monitor. Most legitimate accounts produce few near-duplicate windows; real repeated-query traffic would give a higher false-positive rate.

| Setting | Samples | ASR detected | Run detection rate | Identity flag rate | Row flag rate | Blocked queries |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legitimate replay (test) | 2,000 rows of 914,611 | - | - | 0.00% | 0.00% | 0 / 2,000 |
| HopSkipJump Unmonitored | 5 | 40.00% | n/a | - | - | 0 |
| HopSkipJump Monitored (one account) | 5 | 0.00% | 0.6000 | - | - | 166 |
| HopSkipJump Monitoring + spreading | 5 | 60.00% | n/a | - | - | 0 |

Spreading attacker cost: 5.60 identities per transaction (9.33 per evasion, 5600.0 per 1,000 frauds; quota 5 queries per identity).

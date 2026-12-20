## Query-probing detector

Window 20 queries, near-duplicate L2 distance < 0.5 in standardised feature space, flag at >= 5 close earlier queries, action `block`.

Sample sizes: legitimate replay subsamples whole account histories up to 2,000 queries; unmonitored HopSkipJump uses 5 frauds, monitored uses 5, spreading uses 5.

| Setting | Samples | ASR detected | Run detection rate | Identity flag rate | Row flag rate | Blocked queries |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Legitimate replay (test) | 2,000 rows of 914,611 | - | - | 0.00% | 0.00% | 0 / 2,000 |
| HopSkipJump Unmonitored | 5 | 80.00% | n/a | - | - | 0 |
| HopSkipJump Monitored (one account) | 5 | 0.00% | 0.6000 | - | - | 171 |
| HopSkipJump Monitoring + spreading | 5 | 80.00% | n/a | - | - | 0 |

Spreading attacker cost: 6.80 identities per transaction (8.50 per evasion, 6800.0 per 1,000 frauds; quota 5 queries per identity).

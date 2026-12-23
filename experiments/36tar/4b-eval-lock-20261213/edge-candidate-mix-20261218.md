# Edge 4B preference candidates · 18 December 2026

## Review inventory and remaining gaps

| Task | Reviewed pool | Planning subset | Target | Reserve |
| --- | ---: | ---: | ---: | ---: |
| Current | 390 | 360 | 360 | 30 |
| Same question across distinct views | 220 | 220 | 220 | 0 |
| Three-turn chains | 312 | 300 | 300 | 12 |
| History | 98 | 98 | 120 | 0 |
| Total | 1,020 | 978 | 1,000 | 42 |

The pool adds 217 windows to the previous 803. It contains 702 groups and 5,615 distinct decoded images. Whole chains remain together. The 98 existing development identifiers had no detected overlap. Shared evaluation isolation remains open.

Two independent reviews with swapped answer order accepted 171 of 187 current questions and 13 complete chains. Rewritten questions on old material have new input bindings. The new current and chain records rejected 2,730 deliberately altered bindings across 13 checks. These checks concern evidence integrity only.

Of 12 new history questions, eight had agreement on the evidence in the full view and two indeterminate judgments on a recent-only control. One of these shared a decoded frame across groups and was held. Seven entered the pool.

| Time since evidence | Available | Gap |
| --- | ---: | ---: |
| 30 to under 120 s | 57 | 3 |
| 120 to under 300 s | 23 | 13 |
| At least 300 s | 18 | 6 |

ActivityNet-QA and TimeLens2 account for 39 and 36 of 98 history windows. Both exceed 35% at present. At 120 history windows they have room for three and six more respectively. At least 13 of the remaining 22 must come from other sources. The Charades family is at 98 of 978 overall, just above 10%. The full pool also has 210 MSRVTT-QA windows. The reserve stays separate.

## Checks on the planning subset

- First, middle and last thumbnails suggest 538 indoor, 302 outdoor, 29 mixed, 53 non-live and 56 uncertain windows. Indoor scenes account for 188 of 300 chain windows. A convenience recheck agreed on 240 of 264 scene labels, with disagreements coded uncertain. One additional sheet with invalid coding was reread. These are approximate scene counts.
- Six text-only probes grouped by parent or source scored 48.94% to 51.45% on 758 non-paired windows. This leaves possible shortcuts beyond the tested features. The answer token counts matched in 534 pairs. Preferred answers were longer in 244 and shorter in 200. Of 256 ratios above 1.3, 165 differ by one token.
- The proposed protection subset contains 200 current and 100 paired windows. All 300 passed local processor checks on both arms. The pending reference diagnostic matches 396 planning inputs, including 62 protection windows. Their processor checks also matched. The other 238 protection windows need separate measurements.

## Release status

Zero windows released. Remaining checks include the final mix, shared holdout isolation, at least 150 confirmed base-correct protection windows, and validation of the actual 4B retained values, positions, masking and reload. No new training or inference job in this round.

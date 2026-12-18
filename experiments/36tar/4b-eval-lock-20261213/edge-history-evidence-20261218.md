# History evidence checks · 18 December 2026

This is an aggregate audit of training candidates. No training or evaluation release was made.

| Task | Previous review | Reviewed now | Planning target | Gap |
|---|---:|---:|---:|---:|
| Current | 219 | 219 | 360 | 141 |
| Changed scene | 220 | 220 | 220 | 0 |
| Three-turn rows | 273 | 273 | 300 | 27 |
| Earlier evidence | 12 | 91 | 120 | 29 |
| Total | 724 | 803 | 1,000 | 197 |

## What changed

We screened 166 cached videos. We set aside 28 without a suitable question and one that changed the player route. We replayed the final timestamped questions for 137 inputs. Reviewers saw the eight actual selected images. A second control used only sampled images from the last 30 seconds and removed the target timestamp. Two independent reviewers per condition saw reversed answer orders. Both full-input reviewers had to select the preferred answer and identify its evidence frame. Both recent-only reviewers had to find the evidence insufficient.

| Outcome | Rows |
|---|---:|
| Passed | 79 |
| Both recent reviewers selected the same answer as the key | 30 |
| Both selected the opposite answer | 12 |
| Other recent disagreement or single choice | 7 |
| Full-input disagreement or uncertainty | 4 |
| Incomplete image display | 5 |

Of the 79 additions, 61 use new sources and 18 ask new questions on previously held videos. The old requests remain on hold. These are explicit time queries on the player's eight-image route. They do not establish model recall. The 91 history candidates cover 56 delays of 30 to under 120 seconds, 19 of 120 to under 300 seconds and 16 of at least 300 seconds.

## Retained evidence

Of 186 held requests, 29 matched the recorded context and retained layout. Original-image review supported 27. Two reviewers agreed with the key on 23 masked previews, including two of five history questions. For 22 requests with paired board outputs on the same selected frames, three normalized answer strings changed. Only one history request had both outputs. The previews are geometric approximations. Changes in wording do not measure accuracy.

CPU tests traced 28,271 of 47,088 visual rows through both answer branches using tagged rows. Real 4B projection values, runtime causal masking and checkpoint reload remain unverified for these requests. No held request was released on that basis.

## Checks and limits

All 79 new entries rejected each of 13 stale-evidence mutations. The candidate bundle covers 511 units and 4,112 distinct decoded images. No overlap was found against the 98 available development identifiers. Shared evaluation isolation remains open. Protection coverage remains 215 of 300. Source proportions still need balancing. Six text-only probes scored 48.37% to 51.97% on 583 unpaired rows. These checks cannot certify general capability retention.

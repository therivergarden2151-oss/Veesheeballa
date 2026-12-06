#  Dog2vec learned animal names vocalizations; (251 clips, 7 words) Mathematical analysis


## Entry Notes: Thank you Arlington Labs
-Thank you Li, Zhu & Wu, for your work on dog2vec, giving me another valuable tool to bridge conversations with my service dog.
-I appreciate all criticism and welcome anyone to try and prove my model wrong using actual data analysis and math. This paper will address a recent concern brought up, concerning recording dates of audio files. 
-I am an dyslexic engineer who makes a lots of spelling and grammar mistakes, please don't judge me harshly on those two things.

## Summary

Examining the python code, `dog2vec_animals.py` leave-one-out test. run on the animal-name dataset (all uploaded to Github.) We will look at statistical analysis for how well the model does, and examine a possible unintentional correlation brought up by another Github user. (I also asked an A.I. to debunk my model and it was also it's first guess.) Adds `dog2vec_stats.py`, which recomputes every number below from `dog2vec_predictions.csv` using only the Python standard library.

Results: **62.15% top-1 on 251 clips across 7 words, against a 14.29% chance level — p = 7.46 × 10⁻⁶⁸**, roughly a 1-in-7.5 × 10⁶⁸ coincidence if the model were guessing. Top-3 is 90.44% at p = 9.51 × 10⁻⁵⁷. All seven words clear a Bonferroni-corrected test individually.

This will also be addressing a concern raised by a Github author, and if the day of the recording was a heavy predictor of it's guess. Audio files are named with a word_day Index naming scheme (otter_260.wav → word: otter, day: 26) Files that begin with "0" were from older youtube videos, and do not follow the naming convention. The recording dates of these are not recorded, so will not be included in the analsis (this is only 8 audio files.) Among the 243 clips with a known recording day, **88.5% were recorded on a day that another audio sample was collected**, and a word is **2.0× more likely to be predicted when it was recorded in the same session** — day-label permutation `p = 0.0073`. We will examine this correlation as well as look at the statistic results of the program.

## Why report p-values at all?

Seven balanced words means chance is **1/7 = 14.29%**. 

1. With 251 clips the standard deviation of accuracy under pure guessing is **2.21 percentage points**. Anything within ±2 points of 14.29% is noise.

2. **The p-value answers tells us more than just, "is it above chance".** It answers *how often would guessing do this well* — which is what you, the reader, actually wants to know, and it is comparable across word sets of different sizes.
3. **Clips are not independent.** By the project's own `word_dayIndex` convention, **165 of the 243 dated clips (67.9%) share a recording day with another clip of the same word**, (example: two recordings of otter on the same day) and **215 of them (88.5%) share a day with a clip of a *different* word** (example, otter and squirrle being recorded on the same day). Leave-one-out trains on every other clip, so for those clips the class mean contains audio from the same session — same room, same mic, same distance. The effective sample size is smaller than 251, and the honest interval is wider than the naive binomial one. The 8 clips whose file numbers predate the `word_dayIndex` scheme have no recording day; calling their file-number block "day 0" would be inventing a session, so they are left out of these counts.

So this analysis looks at three tests with different assumptions.

## Findings (251 `.wav` files | 57 labeled recording days, 8 undated clips)

- **Top-1: `62.15%`** (156/251) vs `14.29%` chance — exact binomial **`p = 7.46 × 10⁻⁶⁸`** (1 in 7.46 × 10⁶⁸), **z = 21.67**. Wilson 95% CI: **`56.01% – 67.93%`**.
- **Top-2: `80.48%`** (202/251) vs `28.57%` — **`p = 4.00 × 10⁻⁶⁵`**.
- **Top-3: `90.44%`** (227/251) vs `42.86%` — **`p = 9.51 × 10⁻⁵⁷`**.
- **Rank test (distribution-free):** mean true-label rank **`1.753`** vs `4.000` expected; rank sum **`440`** vs `1004` — exact **`p = 5.30 × 10⁻⁸⁴`** (1 in 5.30 × 10⁸⁴). This test uses the full ranking of all 7 classes per clip, not just the argmax, so it cannot be driven by a handful of easy clips.
- **Day-clustered** (57 labeled days, the 243 dated clips, 20,000 replicates): 95% CI **`53.74% – 69.23%`**. Day 0 is not one session, so it is not resampled as one cluster. **Word-clustered** (7 clusters, all 251 clips): **`57.08% – 68.04%`**. In neither resampling did any replicate fall to chance (`P(acc ≤ chance) < 1/20,000`).
- **Guessing the most common word approach:** always guessing `squirrel` (the largest class, 60 clips) scores `23.90%`. The result is **2.6× that ceiling**, and this model beats the percentage on every word.
- **Macro-averaged:** macro-P `61.42%`, balanced accuracy `61.81%`, macro-F1 `61.12%` — close to raw accuracy, so the 62% is not an artifact of class imbalance.
- **Same-day leakage audit:** 165 of the 243 dated clips (67.9%) had a same-word, same-day companion in their LOO training set. Most crowded: `racoon` day 54 (6 clips), `skunk` day 54 (6 clips), `squirrel` day 5 (6 clips). 

### How big is 1 in 7.5 × 10⁶⁸?

There are 7.5 × 10¹⁸ grains of sand in the world. It would be mcuh easier to find the grain of sand I dropped at a beach somewhere in the world. Or It is the odds of guessing heads/tails 229 times in a row with a balanced coin. The rank test's 1 in 5.3 × 10⁸⁴ is about 2²⁷⁷. These are not just "very significant"; but undeniable results. The rank statistic saturates at `7⁻²⁵¹ = 10⁻²¹²`, so no possible ranking of 251 clips could produce a smaller p than that.

Remember that **P(the model is not guessing)**, is not the same as P(the model works well). The *effect size* is the 48-point gap and its interval — 53.7% to 69.2% even when whole recording days are resampled.

## Same Day Collection of Words

**40 of the 57 labeled days (70.2%) contain more than one word, and 215 of the 243 dated clips (88.5%) were recorded on one of those days.** The biggest are day 50 (14 clips across `armadillo`/`otter`/`skunk`/`squirrel`), day 54 (14 clips across `racoon`/`skunk`/`squirrel`) and day 67 (9 clips across six words). So for nearly every clip, the nearest class mean for most *other* words is also built from audio of the same session — same room, same distance, same background.

We can't just ask, does the same day help, but does the same day hurt? If two words were captured in one session, their embeddings share whatever is "session specific" rather than "word specific," and leave-one-out hands the model a "same session" exemplar of the wrong class. 

I tested it by treating every clip as 6 trials — one per *other* word — and asking whether the model chose that word, split by whether a clip of that word was recorded on the same day. The clip's own word never enters the trial, so repeated pronunciations of the same word cannot produce this statistic: it can only move if recordings of *different* words from one session are being pulled together.

| | word chosen | not chosen | rate |
|---|---:|---:|---:|
| word recorded that same day | 51 | 492 | **9.39%** |
| word not recorded that day | 43 | 872 | **4.70%** |

**A word is 2.00× more likely to be predicted if it was recorded on the same day** — one-sided Fisher exact `p = 3.9 × 10⁻⁴`.

That p-value treats 1,458 pair-trials as independent, which they are not: every trial from one clip shares that clip, and every clip from one day shares a session. So the same comparison was re-run under a permutation that holds the whole day × word structure fixed — each word keeps exactly the days it was recorded on, and only *which* clip of that word belongs to which of its days is shuffled (20,000 shuffles). The null is the question as asked: *given the words present on each day, does the day a clip came from predict what it is called?*

- **51 same-day hits observed, null mean 40.4 (SD 4.0)** — a standardised effect of **2.62**.
- **Permutation `p = 0.0073`**, about **1 in 137**. So, there is a fairly clear signal.

This correlation may reflect those things mentioned above (recording distance, ambient noise, room, dog condition sick/tired,) but may also reflect the dog's pronunctiation of a word is just more similar on the same day. The dog says "otter" then says "otter" in the same way. This may just be a token in how language works. From my own experience, it's certainly the case. We can look at cross-contamination of words recorded on same-day as other words. The model should also make incorrect choices based on same-day recordings. 

A weak signal from the other side: **51 of the 94 errors (54.3%) landed on a word that was recorded that same day**, against 40.6% expected. (If a sample of otter and squirrel were recorded on the same day, it is slightly more likely to confuse them.) 

Verdict: The recording day holds some significance because he vocalizes words in similar ways on the same day, but also slightly because of that day (ambience, voice, mic distance.) Neither comes close to explaining the success or any significant failure of the model.
 
Per pair, same-day vs other-day confusion rate (every off-diagonal cell with 5 or more confusions):

| confusion | same day | other day | ratio |
|---|---|---|---|
| `squirrel → otter` | 10/37 = 27.0% | 2/23 = 8.7% | 3.1× |
| `otter → squirrel` | 4/25 = 16.0% | 6/26 = 23.1% | 0.7× |
| `armadillo → groundhog` | 4/18 = 22.2% | 4/25 = 16.0% | 1.4× |
| `armadillo → otter` | 5/39 = 12.8% | 1/4 = 25.0% | 0.5× |
| `otter → skunk` | 2/8 = 25.0% | 3/43 = 7.0% | 3.6× |
| `skunk → racoon` | 4/9 = 44.4% | 1/13 = 7.7% | 5.8× |

So: **yes, same-day co-collection seems to matter somewhat, and it's concentrated around specific pairs that already sound accousitly similar.** The `squirrel`/`otter` pair — 22 of the 94 errors — is substantially a same-session effect in one direction (3.1×) and not the other. `skunk → racoon` (4/9 vs 1/13) and `otter → skunk` (2/8 vs 3/43) show the same pattern. `armadillo → groundhog` and `armadillo → otter` do not. These results are not resounding, but do suggest some correlation.

**On the background-noise worry.** Two different effects are being measured and they have different candidate explanations. The 67.9% same-word leakage can simply be near-duplicate pronunciation — two clips of one word said close together in time sound more alike, and that says nothing about the room. The cross-word effect is the one that needs a session-level cause, because the clip's own word is excluded from every trial: for `squirrel → otter` to rise 3.1×, some *squirrel* sessions must have produced audio closer to the otter recordings of that day than to otter recordings of other days. Ambient noise is one candidate; so is everything else a session fixes and a species does not — the individual animal, mic placement and distance, where the recordist cut the clip boundaries, and the overall character of one continuous take. The pair pattern argues against a single blanket "session fingerprint": a session-wide match should lift every pair recorded that day, but `otter → squirrel` moves the other way (0.7×) and `armadillo → otter` is 0.5×. A direction-specific effect looks more like a few particular sessions being acoustically close across two species than like a noise floor applied to everything.


What it does **not** do is carry the headline. The 215 clips recorded on multi-word days still score **59.53%** (128/215) against a 14.29% chance level, and top-3 requires picking the right word out of that session's own classes, which session matching alone cannot deliver. Clips on single-word days score 75.00% (21/28), but 28 clips is far too few to call that a difference.


## Animal Words Breakdown

| word | n | recall | precision | F1 | mean rank | exact p vs 1/7 |
|---|---:|---:|---:|---:|---:|---|
| skunk | 22 | 50.00% | 47.83% | 48.89% | 1.59 | 10⁻⁴·¹¹ |
| dog | 18 | 61.11% | 64.71% | 62.86% | **2.06** | 10⁻⁵·²² |
| racoon | 24 | 62.50% | 53.57% | 57.69% | 1.71 | 10⁻⁷·¹² |
| armadillo | 44 | 59.09% | 78.79% | 67.53% | 1.68 | 10⁻¹¹·¹¹ |
| otter | 51 | 56.86% | 54.72% | 55.77% | 1.80 | 10⁻¹¹·⁷³ |
| groundhog | 32 | 78.12% | 58.14% | 66.67% | 1.62 | 10⁻¹⁵·⁰⁵ |
| squirrel | 60 | 65.00% | 72.22% | 68.42% | 1.82 | 10⁻¹⁸·⁴² |

All 7 clear the Bonferroni threshold `log10(0.05/7) = −2.15`, so no word is carried by the others.

**`skunk` is the weakest class** (50.00% recall, 47.83% precision) despite having the *best* mean rank (1.59) — when it misses, it misses late, and it is commonly returned for `racoon`. **`dog` has the worst mean rank (2.06)** on only 18 clips: its recall is fine but its errors land in the middle of the shortlist, which is the signature of a word whose recordings vary most between sessions. "Dog" also has the smallest set of audio samples. **`groundhog` has the widest recall/precision gap** (78.12% vs 58.14%) — it absorbs `armadillo` clips.

Top confusions: `squirrel → otter` (12), `otter → squirrel` (10), `armadillo → groundhog` (8), `armadillo → otter` (6), `skunk → racoon` (5). The `squirrel`/`otter` pair accounts for 22 of the 94 errors. Note: These two words are commonly confused by all translation models I've run thus far.

## How to Run

**1. Reproduce the benchmark itself (needs the 1.1 GB checkpoint and fairseq on Python 3.10):**

```shell
python dog2vec_animals.py evaluate
```

**2. Reproduce every p-value above (standard library only, no checkpoint needed):**

```shell
python dog2vec_stats.py --csv runs/dog2vec_words/dog2vec_predictions.csv
```

**3. Point it at a different run:**

```shell
python dog2vec_stats.py --csv runs/dog2vec_l12/dog2vec_predictions.csv --boot 50000
```

The CSV reader matches columns by name, so extra columns (`similarity`, `shortlist`, `correct`) are ignored and a header reorder does not break it.

## Method

- **Binomial tests.** One-sided exact upper tail, `P(X ≥ k)` for `X ~ Binomial(n, p₀)`, with `p₀ = 1/7, 2/7, 3/7` for top-1/2/3. Evaluated in log space with `lgamma` + log-sum-exp because the tail underflows a float; verified against an exact rational sum in 80-digit decimal.
- **Rank test.** Under "no information", each clip's true-label rank is Uniform{1..7} and independent across clips, so the sum of ranks has an exactly computable null distribution (convolution, no simulation, no normal approximation). The informative tail is `P(sum ≤ observed)`.
- **Same-day common collection test.** Each clip contributes 6 trials, one per other word (never its own, so within-word near-duplicates cannot move it). A trial is same-day when a clip of that word was recorded on the clip's day. Rates are compared with a one-sided Fisher exact test, then re-tested with a 20,000-replicate day-label permutation that keeps each word's multiset of recording days fixed and shuffles only which clip of that word belongs to which day — the stricter test, because the Fisher p-value assumes 1,458 independent trials. The risk ratio is also bootstrapped over days, and recomputed with each day deleted in turn.
- **Cluster check.** Resample whole recording days (and separately, whole words) with replacement, recompute pooled accuracy, 20,000 replicates, seed 12345. Day resampling uses the 57 labeled days and the 243 dated clips; day 0 is not resampled as one cluster because it is not one session. Word resampling uses all 251 clips. This is the interval to quote if you do not trust clip independence.
- **Days.** Parsed with the project's `parse_day` convention from `lodo_validation.py` (`otter_260.wav` → day 26), so the day structure here matches the LODO analysis rather than a second ad-hoc rule. That convention maps single-digit and leading-zero file numbers to day 0. Those 8 clips come from older videos recorded before any labelling protocol, with no known date, so day 0 is treated as *undated* and dropped from every day-based count instead of being asserted as one session.

## What this does not show

- **Common Day Recordings** Day sharing runs both ways here — 67.9% of dated clips with a same-word same-day companion, 88.5% with a different-word same-day companion — and the second kind may concentrate pair confusions. Running the same clips through `lodo_validation.py` tests both.
- **Why the session effect exists.** The permutation test says the day predicts the label; it cannot separate room/ambient acoustics from the individual animal's voice, mic distance, or where the recordist cut the clips. Separating those needs paired re-recordings of two species in one session, not more statistics on these 243 clips.
- **8 clips have no day at all.** "Day 0" are audio files collected from old youtube videos, so those clips are counted in accuracy but in no day-based test.
- **One layer, one checkpoint.** Everything is `dog2vec_130k_9.pt` at encoder layer 9 of 12; no layer sweep is reported, so "layer 9 is best" is untested..
- **7 of the dataset's words.** `coyote` is not represented in these 251 clips, so nothing here speaks to it.


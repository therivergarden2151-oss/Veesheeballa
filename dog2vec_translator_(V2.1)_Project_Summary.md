Notice: (I'm still working on updating this document; I will remove this heading when the file has been finished.)

# dog2vec learned animal-name vocalizations: analysis (251 clips, 7 words)

## Abstract: 

This is an analysis of `dog2vec_animals.py`, found in this repository under the folder named, translator_V_2.1. A service dog, Veesheeballa, is trained to vocally mimic and speak in learned language to pronounce 7 animal word names. This model tested whether dog2vec, a speech model pretrained on about 6,000 hours of dog audio, can tell the words apart. The data-set has 251 clips from 57 recording days. The model turns each clip into one vector, and a simple classifier gives the clip the word whose average vector is closest to it. The clip itself is left out of that average (leave-one-out testing model.) Top-1 accuracy is 62.15% (156/251) against a 14.29% chance level (exact p = 7.46 × 10⁻⁶⁸). A 95% interval that resamples whole recording days is 53.74%–69.23%. When testing for Clever Hans effect in audio, a word is 2.00× more likely to be chosen when it was recorded on the same day (permutation p = 0.0073). The limits are one dog, one encoder layer, no separate comparison model for this data-set, and no test that holds out a whole recording day.

## Entry Notes: 

- The folder translator_V_2.1 contains all relevant files to recreate the following tests, including audio files used for data-set (`animal_name_dataset.zip`, parts 1–3,) excluding dog2vec and the other Python packages the script imports. Get those from their original source.
- I am looking for people to help improve this model. I also welcome thoughtful criticism, because that often does the same.
- Do you have a dog that speaks in a learned language (English)? I am working on another model that attempts to translate other dogs, and I would love your help with future research.
- I am a dyslexic engineer who makes a lot of spelling and grammar mistakes. Please do not judge me harshly on those two things.

## Brief History of Learned Speech in Canines

The scientific debate about talking dogs has gone on for hundreds of years. **Gottfried Wilhelm Leibniz**, one of the founders of modern calculus, encountered a dog that was trained to speak words in the early 1700s.

In the early 20th century, **Don the Talking Dog** was recorded by a skeptic, **Oskar Pfungst**. His analysis used wax cylinders to record audio, and simple methods to compare the dog's audio. He believed the dog could not mimic or speak in context, as the owner and many spectators believed.

Instead, the spectators who watched Don were **imagining what they expected to hear**. For example, the owner says a word, then the dog makes a random noise, and the listener attributes that noise to the word by suggestion. Pfungst also believed that dogs do not understand the meaning of words.

More than 100 years later, Pfungst's ideas about Don are still quoted by prominent scientists. His belief that dogs do not understand words was largely debunked by the work of **John W. Pilley** and his dog **Chaser** in the early 21st century. Since Pfungst's 1912 report on Don, no published experiment has tested whether a dog imitates human words or uses vocal sounds as context-dependent language. That is what this project will do.

Modern technology lets us examine, Veesheeballa, a modern-day version of "Don the Talking Dog", and reach a very different conclusion from Pfungst.

Side-note: Hundesprechschule Asra in 1930s Germany tested vocal language in dogs and cats, including speech used in context. This information seems to have been lost at the end of the Second World War. I have been unable to track down any surviving records from the school.

## Data-set Collection Methodology

This model trains and tests on a single dog, recorded over 65 days. Some of those 65 days contain no animal names. Only 57 days contain at least one animal name used in this 7-word animal_names model.

A recording day is one session. Each session is a different day, and every audio file name carries its recording day.

The majority of the data-set was gathered by mimicry. For example, I ask the dog to repeat a word, "otter", and the dog repeats it, but with the phonemes of a canine. To avoid ambient sound correlations, I have the dog repeat a series of words on a given day, and I try to limit how many audio files of each word come from one day. I title each audio clip with its recording day. I have documented the process for collecting audio files through mimicry in videos uploaded to YouTube.

**Collecting audio samples, 30–39:** https://youtu.be/Hpm3rrl_Dfs

**Collecting audio samples, 40–49:** https://youtu.be/rfnRgpKRlN8

The goal of this project is strictly to translate new samples of these words, not just old files.

**Rejected files:** Files that contain human voice overlap, loud hums, some tail-thumping recordings, background sounds, or any recording that was probably a wrong answer were removed. (Imagine asking a toddler to repeat you over and over, and he says "I'm hungry" instead of "otter". Including that recording of "I'm hungry" as a sample of "otter" would quickly confuse the model. Suspected wrong answers are removed.)

**Left in:** Samples taken when the dog is sick, stuffy, tired or excited, and many word variations, are all kept in the data-set. Because our goal is real-time translation of new speech, I keep every variation of the word, as long as it was correct.

## Word Variants

**Variations:** The dog breaks words into segments. Below are spectrograms for the word "racoon", which can be split into two segments, **"ra...coon"** with a significant pause, or **"ra.coon"** with only a slight break, or it can merge into a **single vocalization**.

<img src="images/racoonsexamine.png" alt="Compare racoon variant spectrograms" width="900">

Note that `racoon_650` and `racoon_651` are back-to-back recordings from recording day 65, said in two different variants. How best to handle variants is an open question, but they are currently grouped together as one word and one training folder.

**Insight:** The primary formant (F1) in canine vocalizations stays fairly flat, but the weaker formants at high frequency have many curves. There is a lot of information in the high frequency. That is why the spectrogram model was created, and why it was so successful in past translation attempts. The spectrogram model is also in this repository, but it uses an earlier data-set group. It may also explain the success of the dog2vec model trained on dog vocalizations.

**Why does the dog break a word into sound bites? (Possible explanations)**

1. Dogs cannot hold their breath as long as humans, so they may need a break between sounds.
2. Pronouncing cross-species words is difficult, and breaking them into sound bites is easier.
3. The dog is trying to make the word easier for the human listener to understand.

## Examining `dog2vec_animals.py` results

This file reports the `dog2vec_animals.py` leave-one-out test run on the animal-name data-set.

<img src="images/python_results_dog2vec_animal_names.png" alt="dog2vec_animals.py code results" width="900">

(These are the results you get when you recreate the test run with the `dog2vec_animals.py` script and animal_name_dataset parts 1–3 in this repository.)

This adds `dog2vec_stats.py`, which recomputes every number below from `dog2vec_predictions.csv` using only the Python standard library.

Results: **62.15% top-1 on 251 clips across 7 words, against a 14.29% chance level — p = 7.46 × 10⁻⁶⁸**, roughly a 1-in-7.5 × 10⁶⁸ coincidence if the model were guessing. Top-3 is 90.44% at p = 9.51 × 10⁻⁵⁷. All seven words clear a Bonferroni-corrected test individually.

<img src="images/statistics_dog2vec_animals.png" alt="Statistical results for dog2vec_animals.py" width="900">

## Same-day Recordings Methodology

This section answers a concern from another GitHub user: how strongly does the recording day predict the prediction? Audio file names use a `word_day` index (`otter_260.wav` → word: otter, day 26). Files whose day number is a single digit or starts with 0 come from older YouTube videos and do not follow the naming convention. Their recording dates are not known, so they are not included in the same-day checks. This is 8 audio files.

Among the 243 clips with a known recording day, **88.5% were recorded on a day when a clip of a different word was also collected**, and a word is **2.0× more likely to be predicted when it was recorded on the same day** — day-label permutation `p = 0.0073`.

## P-values

Seven balanced words means chance is **1/7 = 14.29%**.

With 251 clips, the standard deviation of accuracy under pure guessing is **2.21 percentage points**. Anything within ±2 points of 14.29% is noise.

**The p-value tells us more than "is it above chance?"** It answers *how often would guessing do this well*, and it is comparable across word sets of different sizes.

**Clever Hans effect.** A common problem in audio training is that the model memorizes background sounds. A human listener can miss these sounds, so they do not know the problem exists. However, this problem is expected, so the audio files were collected over many days, with only a handful of samples of any single word in one day. Still, multiple audio files in the **animal_names** word group come from a single day.

Based on the **word_day** index (used to monitor this concern), **165 of the 243 dated clips (67.9%) share a recording day with another clip of the same word** (for example, two recordings of "otter" on the same day), and **215 of them (88.5%) share a recording day with a clip of a *different* word** (for example, a sample of "otter" and a sample of "squirrel" recorded on the same day). Leave-one-out trains on every other clip, so for those clips the class mean contains audio from the same recording day — same room, same mic, same distance. The effective sample size is smaller than 251, and the honest interval is wider than the naive binomial one.

The 8 clips whose file numbers predate the **word_day** index have no recording day. They do not all come from "day 0", so they are left out of the same-day checks.

This analysis uses several tests with different assumptions.

## Findings (251 `.wav` files, 57 labeled recording days, 8 undated clips)

- **Top-1: `62.15%`** (156/251) vs `14.29%` chance — exact binomial **`p = 7.46 × 10⁻⁶⁸`** (1 in 7.46 × 10⁶⁸), **z = 21.67**. Wilson 95% CI: **`56.01% – 67.93%`**.
- **Top-2: `80.48%`** (202/251) vs `28.57%` — **`p = 4.00 × 10⁻⁶⁵`**.
- **Top-3: `90.44%`** (227/251) vs `42.86%` — **`p = 9.51 × 10⁻⁵⁷`**.
- **Rank test (distribution-free):** mean true-label rank **`1.753`** vs `4.000` expected; rank sum **`440`** vs `1004` — exact **`p = 5.30 × 10⁻⁸⁴`** (1 in 5.30 × 10⁸⁴). This test uses the full ranking of all 7 classes per clip, not just the top choice, so a few easy clips cannot drive it.
- **Day-clustered** (57 labeled days, the 243 dated clips, 20,000 replicates): 95% CI **`53.74% – 69.23%`**. The undated clips are not resampled as one cluster. **Word-clustered** (7 clusters, all 251 clips): **`57.08% – 68.04%`**. In neither resampling did any replicate fall to chance (`P(acc ≤ chance) < 1/20,000`).
- **Guessing the most common word:** always guessing `squirrel` (the largest class, 60 clips) scores `23.90%`. The result is **2.6× that ceiling**, and every word's recall is above 23.90%, so the score does not come from over-predicting `squirrel`.
- **Macro-averaged:** macro-P `61.42%`, balanced accuracy `61.81%`, macro-F1 `61.12%` — close to raw accuracy, so the 62% is not an artifact of class imbalance.
- **Same-day leakage check:** 165 of the 243 dated clips (67.9%) had a same-word, same-day companion in their LOO training set. Most crowded: `racoon` day 54 (6 clips), `skunk` day 54 (6 clips), `squirrel` day 5 (6 clips).

### How big is 1 in 7.5 × 10⁶⁸?

There are 7.5 × 10¹⁸ grains of sand in the world. It would be much easier to find one grain of sand that I dropped somewhere in the world. These are not just "very significant". They are undeniable.

Remember that **P(the model is not guessing)** is not the same as P(the model works well). I am still working to improve the model for everyday use. The *effect size* is the 48-point gap and its interval — 53.7% to 69.2% even when whole recording days are resampled.

## Same Day Collection of Words

**40 of the 57 labeled days (70.2%) contain more than one word, and 215 of the 243 dated clips (88.5%) were recorded on one of those days.** The biggest are day 50 (14 clips across `armadillo`/`otter`/`skunk`/`squirrel`), day 54 (14 clips across `racoon`/`skunk`/`squirrel`) and day 67 (9 clips across six words). So for nearly every clip, the nearest class mean for most *other* words also comes from the same recording day — same room, same distance, same background, and the same emotional state of the dog.

So we must ask two questions. Does a same-day recording help the prediction? Does it hurt too? If two words were captured on one recording day, their embeddings share whatever is specific to that day rather than to the word, and leave-one-out gives the model a same-day example of the wrong class.

I tested this by treating every clip as 6 trials — one per *other* word — and asking whether the model chose that word, split by whether a clip of that word was recorded on the same day. The clip's own word never enters the trial, so repeated pronunciations of the same word cannot produce this statistic. It can only move if recordings of *different* words from one recording day are pulled together.

| | word chosen | not chosen | rate |
|---|---:|---:|---:|
| word recorded that same day | 51 | 492 | **9.39%** |
| word not recorded that day | 43 | 872 | **4.70%** |

**A word is 2.00× more likely to be predicted if it was recorded on the same day** — one-sided Fisher exact `p = 3.9 × 10⁻⁴`.

That p-value treats 1,458 pair-trials as independent, which they are not: every trial from one clip shares that clip, and clips from one day share the same recording day. So the same comparison was re-run with a permutation that holds the whole day × word structure fixed. Each word keeps exactly the days it was recorded on, and only *which* clip of that word belongs to which of its days is shuffled (20,000 shuffles). The null is the question as asked: *given the words present on each day, does the recording day of a clip predict what it is called?*

- **51 same-day hits observed, null mean 40.4 (SD 4.0)** — a standardized effect of **2.62**.
- **Permutation `p = 0.0073`**, about **1 in 137**. So there is a fairly clear signal.

This correlation may reflect the factors above (recording distance, ambient noise, room, the dog's condition), but it may also reflect that the dog pronounces a word more similarly on the same day. The dog says "otter", then says "otter" in the same way. This may be part of how language works.

From my own experience, it is certainly the case. We can look at examples of exactly that below. The dog often breaks a single word into multiple segments, as mentioned earlier. How he does this tends to be more consistent on one recording day. (Our current model treats these variations as one word.)

Below you can see some extreme examples. The word "armadillo" can be broken into two vocalizations, a series of four vocalizations, or one long sound **(ar-ma-dillo, ar-ma-dill-o, armadillo)**. These variations are more likely to be consistent within one recording day.

<img
src="images/samedaywordsarmadillo.jpg" alt="Compare same day armadillo spectrogram examples" width="900">

**Does the model also make wrong choices because of same-day recordings?**

A weak signal from the other side: **51 of the 94 errors (54.3%) landed on a word that was recorded that same day**, against 40.6% expected. (If a sample of "otter" and a sample of "squirrel" were recorded on the same day, the model is slightly more likely to confuse them.)

**Verdict:** The recording day holds some significance, mainly because he vocalizes words in similar ways on the same day, but to a lesser extent because of that day (emotional state, sickness, ambient noise, mic distance). These are natural artifacts in language, human or canine. Neither comes close to explaining the success or any significant failure of the model.

Per pair, same-day vs other-day confusion rate (every off-diagonal cell with 5 or more confusions):

| confusion | same day | other day | ratio |
|---|---|---|---|
| `squirrel → otter` | 10/37 = 27.0% | 2/23 = 8.7% | 3.1× |
| `otter → squirrel` | 4/25 = 16.0% | 6/26 = 23.1% | 0.7× |
| `armadillo → groundhog` | 4/18 = 22.2% | 4/25 = 16.0% | 1.4× |
| `armadillo → otter` | 5/39 = 12.8% | 1/4 = 25.0% | 0.5× |
| `otter → skunk` | 2/8 = 25.0% | 3/43 = 7.0% | 3.6× |
| `skunk → racoon` | 4/9 = 44.4% | 1/13 = 7.7% | 5.8× |

So: **yes, same-day co-collection seems to matter somewhat, and it is concentrated around specific pairs that already sound acoustically similar.** The `squirrel`/`otter` pair — 22 of the 94 errors — is largely a same-day effect in one direction (3.1×) and not the other. `skunk → racoon` (4/9 vs 1/13) and `otter → skunk` (2/8 vs 3/43) show the same pattern. `armadillo → groundhog` and `armadillo → otter` do not. These results are not resounding, but they do suggest some correlation.

The cross-word effect: the clip's own word is excluded from every trial. For `squirrel → otter` to rise 3.1×, some *squirrel* recordings must have produced audio closer to the otter recordings of that day than to otter recordings of other days. Ambient noise is one candidate. Mic placement and distance, where the clip boundaries were cut, and the general voice of the dog on that day are others. The pair pattern argues against a single blanket "day fingerprint": a day-wide match should lift every pair recorded that day, but `otter → squirrel` moves the other way (0.7×) and `armadillo → otter` is 0.5×. A direction-specific effect looks more like a few particular days being acoustically close across two species than a noise floor applied to everything. In my opinion, the strongest candidate to explain the correlation is the emotional state of the dog (tired, bored or excited). Samples of "squirrel" on a sleepy or sick day may sound like several copies of "otter" from a sleepy or sick day. If this is the case, more data-set should make this effect fade.

What it does **not** do is explain the success of the model. The 215 clips recorded on multi-word days still score **59.53%** (128/215) against a 14.29% chance level, and top-3 requires picking the right word out of that day's own classes, which day matching alone cannot deliver. Clips on single-word days score 75.00% (21/28).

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

**`skunk` is the weakest class**, with the second fewest samples (50.00% recall, 47.83% precision) and the *best* mean rank (1.59). When it misses, it misses late, and it is most often confused with `racoon`. **`dog` has the worst mean rank (2.06)** on only 18 clips: its recall is fine, but its errors land in the middle of the shortlist, the sign of a word whose recordings vary most between recording days. "dog" also has the smallest set of audio samples. **`groundhog` has the widest recall/precision gap** (78.12% vs 58.14%) — it absorbs `armadillo` clips.

Top confusions: `squirrel → otter` (12), `otter → squirrel` (10), `armadillo → groundhog` (8), `armadillo → otter` (6), `skunk → racoon` (5). The `squirrel`/`otter` pair accounts for 22 of the 94 errors. Note: all the translation models I have run so far confuse these two words.

## Using the program to translate an anecdotal real-world case

This project is not just about mimicry. Its goal is to translate speech in real time to answer unknown questions. Let's examine such a case with the `dog2vec_animals.py` script. This section describes an incident where Veesheeballa (the trained dog) smelled an animal in a shed. He was asked to identify the animal, and the listener had no prior knowledge of the expected response. We confirmed which animal came out of the shed only after the answer.

This episode is documented in a video: https://youtu.be/dMjtDw0k4o4. The original translation was done by human ears, but we can examine the responses with `dog2vec_animals.py` for an unbiased result. These audio files are not in the training data. You can get them from `armadillo_responses.zip`, which is in this repository. It contains three audio files, labeled `armadillo_500001`, `armadillo_500002` and `armadillo_500003`, in the order they were said in the video. Only the first sample came before the human repeated the word, so `armadillo_500001` is the only full vocalization said before the repeat. The human listener does not know the expected response. We should not assume the dog is trying to mimic rather than to answer, because he is not asked to repeat the word.

<img src="images/armadillo_anecdotal_responses.png" alt="Spectrograms of real-world answers to a question" width="900">

**How does it do?** All three samples are translated as `armadillo`. However, the class mean shifts, so another sample, `armadillo_260.wav`, moves to the wrong word, `groundhog`.

<img src="images/Adding_armadillo_responses.zip_results.png" alt="Python results when adding novel answers" width="900">

This is a demonstration of real-world use. This single anecdote is not much mathematical proof on its own. This project currently provides strong evidence of mimicry in canines, and in the near future it will provide the same evidence that learned language is used in context to answer real-world questions.

**Phone app**

To move to a real-world translator in my dog's daily life, using a limited data-set and 7-word models, I devised a binary check (yes/no) to confirm a translation. This is an experimental phone app, not a commercial product. It models his training directly, and in theory it gives higher accuracy than the single 7-word model. (Brief video testing phone app v2.0: https://youtube.com/shorts/KtZyZnbBLQw) The model v2.0 in the video does not contain the binary checkpoint.

<img src="images/logictree2.png" alt="Logic tree of phone app v2.1" width="700">

## How to Run

**1. Recreate the benchmark itself (needs the 1.1 GB checkpoint and fairseq on Python 3.10):**

```shell
python dog2vec_animals.py evaluate
```

**2. Recreate every p-value above (standard library only, no checkpoint needed):**

```shell
python dog2vec_stats.py --csv runs/dog2vec_words/dog2vec_predictions.csv
```

**3. Point it at a different run:**

```shell
python dog2vec_stats.py --csv runs/dog2vec_l12/dog2vec_predictions.csv --boot 50000
```

The CSV reader matches columns by name, so extra columns (`similarity`, `shortlist`, `correct`) are ignored and a header reorder does not break it.

## Method

- **Binomial tests.** One-sided exact upper tail, `P(X ≥ k)` for `X ~ Binomial(n, p₀)`, with `p₀ = 1/7, 2/7, 3/7` for top-1/2/3. Evaluated in log space with `lgamma` and log-sum-exp because the tail underflows a float. Verified against an exact rational sum in 80-digit decimal.
- **Rank test.** Under "no information", each clip's true-label rank is Uniform{1..7} and independent across clips, so the sum of ranks has an exactly computable null distribution (convolution, no simulation, no normal approximation). The informative tail is `P(sum ≤ observed)`.
- **Same-day co-collection test.** Each clip contributes 6 trials, one per other word (never its own, so within-word near-duplicates cannot move it). A trial is same-day when a clip of that word was recorded on the clip's recording day. Rates are compared with a one-sided Fisher exact test, then re-tested with a 20,000-replicate day-label permutation that keeps each word's multiset of recording days fixed and shuffles only which clip of that word belongs to which day. This is the stricter test, because the Fisher p-value assumes 1,458 independent trials. The risk ratio is also bootstrapped over days, and recomputed with each day deleted in turn.
- **Cluster check.** Resample whole recording days (and separately, whole words) with replacement, recompute pooled accuracy, 20,000 replicates, seed 12345. Day resampling uses the 57 labeled days and the 243 dated clips. The undated clips are not resampled as one cluster, because they are not one day. Word resampling uses all 251 clips.
- **Days.** Parsed with the project's `parse_day` convention from `lodo_validation.py` (`otter_260.wav` → day 26), so the day structure here matches the LODO analysis rather than a second ad-hoc rule. That convention maps single-digit and leading-zero file numbers to day 0. Those 8 clips come from older videos recorded before any labeling protocol, with no known date, so day 0 is treated as *undated* and dropped from every day-based count instead of being asserted as one day.

## What this does not show

- **No leave-one-day-out number.** 67.9% of dated clips share a recording day with another clip of the same word, and 88.5% share one with a clip of a different word. The day-clustered interval corrects only for the first kind. Running the same clips through `lodo_validation.py` tests both.
- **A recording day comes from the file name.** The day number is a proxy for "same continuous recording". It is not a separate log.
- **This is one layer of one checkpoint.** All results use `dog2vec_130k_9.pt` at encoder layer 9 of 12. No layer sweep is reported, so "layer 9 is best" is untested.
- **No comparison model.** Nothing here is measured against another model on the same 251 clips. The only reference points are chance (14.29%) and the always-`squirrel` ceiling (23.90%).
- **7 of the data-set's words.** `coyote` is not in these 251 clips, so nothing here applies to it.
- **No sentence-level claim.** Per-clip classification is not translation. The multi-word case is not tested by this protocol.

## Near Future Real-World Applications

Identifying animals by smell and sound is only one demonstration of how this model can be used. A similar limited-word model could be used in canine bomb detection, to identify the exact explosive material the dog smelled, and let the handler anticipate the danger and the explosive potential. Search and rescue, guide dogs and many other working dogs could use this simple model for better performance.

## Acknowledgements

dog2vec authors:
Li, X., Zhu, K. Q., & Wu, M. (2025). Dog2vec: Self-Supervised Pre-Training for Canine Vocal Representation. Proc. Interspeech 2025, 1698–1702. https://doi.org/10.21437/Interspeech.2025-1287
Code: https://github.com/fispresent/dog2vec
Weights (`dog2vec_130k_9.pt`): https://doi.org/10.5281/zenodo.15494042 (CC BY 4.0)

## Thank you 
Elizabeth McNeill for helping in my research of Don the Talking Dog.

Dr. Fargo Tamas and Dr. Zsiros Laszio of Barks Lab in Hungary, and to Rada Mihalcea of the University of Michigan, for taking the time to answer questions by email.

Shadowmaskkk for being the first to contribute to my early work on GitHub.

Priyam Mazumdar for helping answer questions regarding Audio Processing for Deep Learning.

My greatest champion, Veesheeballa, my Rosetta Stone dog, that made the entire project possible.

I appreciate all of you for helping with my research and my early translation models.

## Research References

- Pfungst, O. (1912). Über „sprechende“ Hunde (mit phonographischen Demonstrationen). In F. Schumann (Ed.), *Bericht über den V. Kongreß für experimentelle Psychologie in Berlin vom 16. bis 20. April 1912* (pp. 241–245). Leipzig: J. A. Barth. — The report on Don. He gave the talk on 19 April 1912 and played his wax cylinders.
- Pfungst, O. (1907). *Das Pferd des Herrn von Osten (Der kluge Hans)*. Leipzig: J. A. Barth. English edition: *Clever Hans (The Horse of Mr. von Osten)*, New York: H. Holt, 1911.
- Johnson, H. M. (1912). The talking dog. *Science*, 35(906), 749–751. https://doi.org/10.1126/science.35.906.749
- McNeill, E. A. (2022). *Speaking of Animals: Animal Psychology between Experimental Science and Imagination (1840–1920)* [Doctoral dissertation, University of Michigan]. https://hdl.handle.net/2027.42/174434 — Chapter 3 covers the Don recordings.
- Lenkei, R., Pérez Fraga, P., Zsiros, L. R., Szigeti, B., & Faragó, T. (2025). Let's talk about “talking” dogs! Reviewing the science behind a bold idea. *Biologia Futura*, 76(2), 273–291. https://doi.org/10.1007/s42977-025-00276-0
- Pilley, J. W., & Reid, A. K. (2011). Border collie comprehends object names as verbal referents. *Behavioural Processes*, 86(2), 184–195. https://doi.org/10.1016/j.beproc.2010.11.007
- Berliner Phonogramm-Archiv, Experimental cylinders index (the Don recordings, 1910–1911): https://soundandscience.de/text/index-experimental-cylinders-berliner-phonogramm-archiv-ca-1907-1916

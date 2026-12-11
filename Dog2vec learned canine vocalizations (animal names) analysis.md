Notice: (I'm still working on updating this document; I will remove this heading when the file has been finished.)

#  Dog2vec learned animal names vocalizations; (251 clips, 7 words) Analysis

This is an analysis of Dog2vec_animals.py found in the files section. This program translates learned speech in a specific canine using the data-set files (animal_name_dataset.zip 1-3) found in the files section. These files contain everything needed to recreate the following test and analysis, excluding the dog2vec and other python features called upon in the script. Those should be acquired from their original source.

## Entry Notes: Thank You Arlington Labs
-Thank you Li, Zhu & Wu, for your work on dog2vec, giving me another valuable tool to bridge conversations with my service dog. 

-I am looking for people to help improve my model, but I also welcome thoughtful criticism as that often does the same.
 
-Do you have a dog that speaks in learned language (English)? I am working on another model that attempts to translate other dogs and I would love your assistance for future research.

-I am an dyslexic engineer who makes a lots of spelling and grammar mistakes, please don't judge me harshly on those two things.

## Brief History Of Learned Speech In Canines

The scientific debate on talking dog has been going on for 100's of years. **Gottfried Wilhelm Leibniz**, one of the founders on modern calculus, encountered such a dog that was trained to mimic in the early 1700s. In the early 20th century, **Don the Talking dog** was recorded by a skeptic, **Oskar Pfungst**. His analysis used wax cylinders for recording audio, and used crude methods for comparing the dog's audio. He believed the dog could not mimic or speak in context, such as the owner and many spectators believed. Instead, the spectators that watched Don, were **imagining what they expected to hear**. Example: An owner says a word, then the dog makes a random noise; which the human listener attributed to the word he said by mere suggestion.  Pfungst also believed dogs did not understand the meaning of words. Over 100 years later, Pfungst's ideas about Don, are still quoted by prominent scientists. Although his belief that a dog's understanding of words was largely debunked by the work of **John W. Pilley** and his dog **Chaser** in the early 21st Century; There has not been any experiment done to question or affirm his beliefs on canine mimicry or use of contextual vocal language. This is what we will be doing. Modern technology will allow us to examine a modern day version of "Don the talking dog," and reach a starkly different conclusion from Pfungst. 

Side-note: Hundesprechschule Asra in 1930's Germany tested vocal language in dogs and cats, including speech used in context. However, this information seems to have been lost at the end of the 2nd world war. I have been unable to track down any surviving records from the school. 

## Data-set Collection Methodology

This LLM trains and tests on a single dog recorded over 65 days. Some of those 65 days did not collect any animals names; only 57 days contain at least one animal name used in this 7-word animal_names model. 

-The majority of data-set is gathered by mimicry. Example: I ask the dog to repeat a word, "otter" and the dog repeats the word, but within the phonemes of a canine. 

In order to avoid ambient sound correlations, I have the dog repeat a series of words in a day, trying to limit how many audio files of each word come from a single day. I title each audio clip based on it's sample day source. I have documented my process for collecting audio files through mimicry in videos uploaded to Youtube.

**Collecting Audio Samples: 30-39:** https://youtu.be/Hpm3rrl_Dfs

**Collecting Audio Samples 40-49:** https://youtu.be/rfnRgpKRlN8

The goal of this project is strictly to translate new samples of these words, not just old files. 

**Rejected Files:** Files that contain human voice over-lap, large hums, some but not all tail-thumping recordings, background sounds, or any recordings that were likely wrong answer responses were removed. (Imagine asking a toddler to repeat you over-and-over and he says "I'm hungry" instead of "otter," including that recording of "I'm hungry" as a sample of "otter" would quickly confuse the model. Suspected wrong responses are removed.

**Left in:** Samples taken when the dog is sick, stuffy, tired, excited, and multiple variations of words are all left in the model. Because our goal is real-time translations on new speech, I've left every variation of the word, as long as it was correct.

## Word Variants

**Variations:** The dog breaks up words into segments. Here you'll see spectrograms for the word "Racoon" which can be broken up into two segments; **"ra...coon"** with a significant pause, **"ra.coon"** with only a slight break, or the word can merge into a **single vocalization**. 

<img src="racoonsexamine.png" alt="Compare Racoon Variant Spectrograms" width="900">

Note that racoon_650 and racoon_651 are back-to-back same day recordings (from recording day 65,) pronounced in two different variants. How to best handle variants is an ongoing question, but they are currently grouped together as a single word and training folder. 

**Insight:**  The primary formant (f1) in canine vocalizations stays fairly flat, but the weaker formants at high frequency have lots of curves. There is a lot of information in the high frequency. That's why the spectrogram model was created and has been so successful in past translation attempts. The spectrogram model can also be found in files, but uses an earlier data-set group. It may also explain the success in the dog2vec model trained on dog vocalizations.

**Why does the dog break a word into sound bites? (Possible explanations)** 
1.) Dogs can not hold their breath as long as humans and may need a break between sounds.
2.) Pronouncing cross-species words is difficult, and breaking them into sound bites is easier.
3.) The dog is trying to make the word easier for the human listener to understand.

## Examining dog2vec_animals.py results
Examining the python code, `dog2vec_animals.py` leave-one-out test run on the animal-name dataset.

<img src="python_results_dog2vec_animal_names.png" alt="dog2vec_animals.py code results" width="900">

(These are the results you get when recreating the test run running dog2vec_animals.py script using animal_name_dataset 1-3 found in the files section.)

Adds `dog2vec_stats.py`, which recomputes every number below from `dog2vec_predictions.csv`using only the Python standard library.

Results: **62.15% top-1 on 251 clips across 7 words, against a 14.29% chance level — p = 7.46 × 10⁻⁶⁸**, roughly a 1-in-7.5 × 10⁶⁸ coincidence if the model were guessing. Top-3 is 90.44% at p = 9.51 × 10⁻⁵⁷. All seven words clear a Bonferroni-corrected test individually.

<img src="statistics_dog2vec_animals.png" alt="Statistical results for dog2vec_animals.py" width="900">

## Same-day Recordings Methodology
This will also be addressing a concern raised by a Github author, and if the day of the recording was a heavy predictor of it's guess. Audio files are named with a word_day Index naming scheme (otter_260.wav → word: otter, day: 26) Files that begin with "0" were from older youtube videos, and do not follow the naming convention. The recording dates of these are not recorded, so will not be included in the analysis of same-day sessions (this is only 8 audio files.) Among the 243 clips with a known recording day, **88.5% were recorded on a day that another audio sample was collected**, and a word is **2.0× more likely to be predicted when it was recorded in the same session** — day-label permutation `p = 0.0073`. 

##  P-values 

Seven balanced words means chance is **1/7 = 14.29%**. 

With 251 clips the standard deviation of accuracy under pure guessing is **2.21 percentage points**. Anything within ±2 points of 14.29% is noise.

**The p-value answers tells us more than just, "is it above chance".** It answers *how often would guessing do this well*, and it is comparable across word sets of different sizes. 
  
**"Clever Hans effect"** A common problem is audio training involves memorizing background sounds. These can be accidentally missed by a human listener, making them unaware of the problem.  However, this problem is an expected one, so the audio files were intentionally collected over a long period of days, collecting only a handful of audio samples of any single word in a single day. Still, multiple audio files in the **animal_names word group** still come from a single day. Based on the **word_day** Index convention (used to monitor this exact concern,) **165 of the 243 dated clips (67.9%) share a recording day with another clip of the same word**, (example: two recordings of otter on the same day) and **215 of them (88.5%) share a day with a clip of a *different* word** (example, a sample of otter and squirrel being recorded on the same day). Leave-one-out trains on every other clip, so for those clips the class mean contains audio from the same session — same room, same mic, same distance. The effective sample size is smaller than 251, and the honest interval is wider than the naive binomial one. The 8 clips whose file numbers predate the **word_day** Index scheme have no recording day. (These are not all from "day 0," so they are left out of the same-day file checks.

This analysis looks at three tests with different assumptions.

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

There are 7.5 × 10¹⁸ grains of sand in the world. It would be much easier to find the grain of sand I dropped somewhere in the world.  These are not just "very significant"; but undeniable results. 

Remember that **P(the model is not guessing)**, is not the same as P(the model works well). I am still trying to improve the model for everyday use. The *effect size* is the 48-point gap and its interval — 53.7% to 69.2% even when whole recording days are resampled.

## Same Day Collection of Words

**40 of the 57 labeled days (70.2%) contain more than one word, and 215 of the 243 dated clips (88.5%) were recorded on one of those days.** The biggest are day 50 (14 clips across `armadillo`/`otter`/`skunk`/`squirrel`), day 54 (14 clips across `racoon`/`skunk`/`squirrel`) and day 67 (9 clips across six words). So for nearly every clip, the nearest class mean for most *other* words is also built from audio of the same session — same room, same distance, same background, and same emotional state of the dog.

We can't just ask, does the same day recording help, but does the same day hurt too? If two words were captured in one session, their embedding share whatever is "session specific" rather than "word specific," and leave-one-out hands the model a "same session" exemplar of the wrong class. 

I tested it by treating every clip as 6 trials — one per *other* word — and asking whether the model chose that word, split by whether a clip of that word was recorded on the same day. The clips' own word never enters the trial, so repeated pronunciations of the same word cannot produce this statistic: it can only move if recordings of *different* words from one session are being pulled together.

| | word chosen | not chosen | rate |
|---|---:|---:|---:|
| word recorded that same day | 51 | 492 | **9.39%** |
| word not recorded that day | 43 | 872 | **4.70%** |

**A word is 2.00× more likely to be predicted if it was recorded on the same day** — one-sided Fisher exact `p = 3.9 × 10⁻⁴`.

That p-value treats 1,458 pair-trials as independent, which they are not: every trial from one clip shares that clip, and every clip from one day shares a session. So the same comparison was re-run under a permutation that holds the whole day × word structure fixed — each word keeps exactly the days it was recorded on, and only *which* clip of that word belongs to which of its days is shuffled (20,000 shuffles). The null is the question as asked: *given the words present on each day, does the day a clip came from predict what it is called?*

- **51 same-day hits observed, null mean 40.4 (SD 4.0)** — a standardized effect of **2.62**.
- **Permutation `p = 0.0073`**, about **1 in 137**. So, there is a fairly clear signal.

This correlation may reflect those things mentioned above (recording distance, ambient noise, room, dog condition (sick/tired,) but may also reflect the dog's pronunciation of a word is just more similar on the same day. The dog says "otter" then says "otter" in the same way. This may just be a token in how language works. From my own experience, it's certainly the case. We can look at examples of exactly that bellow. The dog often breaks a single word into multiple segments as mentioned earlier. But how he does this tends to be more consistent on the same day. (Our current model treats these variations as a single word.)

Bellow, you can see some extreme examples of such a case. The world "Armadillo" can be broken into two vocalizations, a series of 4 vocalizations, or one long single sound **(Arma-dillo, Arm-a-dill-o, Armadillo.)** These variations are more likely to be consistent within a recording session(day.)

<img src="samedaywordsarmadillo.jpg" alt="Compare Same Day Armadillo Spectrogram Examples" width="900">

**Will the model will also make incorrect choices based on same-day recordings?** 

A weak signal from the other side: **51 of the 94 errors (54.3%) landed on a word that was recorded that same day**, against 40.6% expected. (If a sample of otter and squirrel were recorded on the same day, it is slightly more likely to confuse them.) 

**Verdict:** The recording day holds some significance mainly because he vocalizes words in similar ways on the same day, but to a lesser extent, because of that day (emotional state, sickness, ambience, mic distance.) These are natural expected artifacts expected in language, human or canine. Neither comes close to explaining the success or any significant failure of the model.
 
Per pair, same-day vs other-day confusion rate (every off-diagonal cell with 5 or more confusions):

| confusion | same day | other day | ratio |
|---|---|---|---|
| `squirrel → otter` | 10/37 = 27.0% | 2/23 = 8.7% | 3.1× |
| `otter → squirrel` | 4/25 = 16.0% | 6/26 = 23.1% | 0.7× |
| `armadillo → groundhog` | 4/18 = 22.2% | 4/25 = 16.0% | 1.4× |
| `armadillo → otter` | 5/39 = 12.8% | 1/4 = 25.0% | 0.5× |
| `otter → skunk` | 2/8 = 25.0% | 3/43 = 7.0% | 3.6× |
| `skunk → racoon` | 4/9 = 44.4% | 1/13 = 7.7% | 5.8× |

So: **yes, same-day co-collection seems to matter somewhat, and it's concentrated around specific pairs that already sound acoustically similar.** The `squirrel`/`otter` pair — 22 of the 94 errors — is substantially a same-session effect in one direction (3.1×) and not the other. `skunk → racoon` (4/9 vs 1/13) and `otter → skunk` (2/8 vs 3/43) show the same pattern. `armadillo → groundhog` and `armadillo → otter` do not. These results are not resounding, but do suggest some correlation.

The cross-word effect: The clips' own word is excluded from every trial: for `squirrel → otter` to rise 3.1×, some *squirrel* sessions must have produced audio closer to the otter recordings of that day than to otter recordings of other days. Ambient noise is one candidate;, mic placement and distance, where the clip boundaries were cut, and the general voice of the dog on that day. The pair pattern argues against a single blanket "session fingerprint": a session-wide match should lift every pair recorded that day, but `otter → squirrel` moves the other way (0.7×) and `armadillo → otter` is 0.5×. A direction-specific effect looks more like a few particular sessions being acoustically close across two species than like a noise floor applied to everything. In my opinion, the strongest candidate to explain the correlation lies in the emotional state of the dog (tired/bored/excited.) So, samples of "squirrel" on a sleepy/sick day may sound like multiple copies of a "otter" on a sleepy/sick day. If this is the case, more data-set should cause this effect to fade. 

What it does **not** do is explain the success of the model. The 215 clips recorded on multi-word days still score **59.53%** (128/215) against a 14.29% chance level, and top-3 requires picking the right word out of that session's own classes, which session matching alone cannot deliver. Clips on single-word days score 75.00% (21/28).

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

**`skunk` is the weakest class** with the 2nd fewest samples (50.00% recall, 47.83% precision) despite having the *best* mean rank (1.59) — when it misses, it misses late, and it is commonly returned for `racoon`. **`dog` has the worst mean rank (2.06)** on only 18 clips: its recall is fine but its errors land in the middle of the shortlist, which is the signature of a word whose recordings vary most between sessions. "Dog" also has the smallest set of audio samples. **`groundhog` has the widest recall/precision gap** (78.12% vs 58.14%) — it absorbs `armadillo` clips.

Top confusions: `squirrel → otter` (12), `otter → squirrel` (10), `armadillo → groundhog` (8), `armadillo → otter` (6), `skunk → racoon` (5). The `squirrel`/`otter` pair accounts for 22 of the 94 errors. Note: These two words are commonly confused by all translation models I've run thus far.

## Using the program to translate an anecdotal real-world case

This project is not just about mimicry. It's goal is to translate speech in real time to answer unknown questions. Let's examine such a case using the dog2vec_animals.py script.

This section will focus on an incident where Veesheeballa (the trained dog) smelled an animal in a shed. He was asked to identify the animal, without the listener having any advanced knowledge of the expected response. It was confirmed,  only after the answer, what animal emerged from the shed. This anecdotal episode is documented on a video: (https://youtu.be/dMjtDw0k4o4) The original translation was done with human ears, but we can examine the responses using dog2vec_animals.py for an unbiased result. These audio files are not included in the original training data, so you may get them from armadillo_responses.zip, which are located in the files section. This contains 3 audio files, labeled armadillo_500001, armadillo_500002, and armadillo_500003 in the order they were said in the video. Only the first sample came before the human repeated the word. So, armadillo_500001 was the only full vocalization said before repeating the word. However, the human listener does not know the expected response. It should not be assumed the dog is trying to mimic, rather than give the answer, as he's not being asked to repeat the word.

<img src="armadillo_anecdotal_responses.png" alt="Spectrograms of real-world answers to a question" width="900">

**How does it do?**   -All 3 samples are successfully translated into Armadillo, however the class mean shifts, causing another sample, **"armadillo_260.wav"** to shift over to an incorrect "ground_hog"

<img src="Adding_armadillo_responses.zip_results.png" alt="Python Results when adding novel answers" width="900">

This is a demonstration on real world use. This single anecdote does not provide much mathematical proof on it's own. This project currently provides over-whelming proof of mimicry in canines, and in the very near future, will provide the same evidence of learned language being applied in context to answer real-world questions.  

**Phone App**
In order to jump to a real world translator in the life of my dog, using limited data-set and 7-word models, I've devised a binary check (yes/no) to confirm translation. This is an experimental phone app, not a commercial product. This directly models his training, and theoretically provides a higher translation than the single 7-word model. (Brief video testing phone app v2.0: https://youtube.com/shorts/KtZyZnbBLQw) The model v2.0 used in the video does not contain the binary checkpoint. 

<img src="logictree2.png" alt="Logic Tree of Phone App v2.1" width="700">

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
- **Same-day common collection test.** Each clip contributes 6 trials, one per other word (never its own, so within-word near-duplicates cannot move it). A trial is same-day when a clip of that word was recorded on the clips' day. Rates are compared with a one-sided Fisher exact test, then re-tested with a 20,000-replicate day-label permutation that keeps each word's multiset of recording days fixed and shuffles only which clip of that word belongs to which day — the stricter test, because the Fisher p-value assumes 1,458 independent trials. The risk ratio is also bootstrapped over days, and recomputed with each day deleted in turn.
- **Cluster check.** Resample whole recording days (and separately, whole words) with replacement, recompute pooled accuracy, 20,000 replicates, seed 12345. Day resampling uses the 57 labeled days and the 243 dated clips; day 0 is not resampled as one cluster because it is not one session. Word resampling uses all 251 clips. 
- **Days.** Parsed with the project's `parse_day` convention from `lodo_validation.py` (`otter_260.wav` → day 26), so the day structure here matches the LODO analysis rather than a second ad-hoc rule. That convention maps single-digit and leading-zero file numbers to day 0. Those 8 clips come from older videos recorded before any labeling protocol, with no known date, so day 0 is treated as *undated* and dropped from every day-based count instead of being asserted as one session.

## Near Future real-world Applications

Identifying animals by smell and sound is just a single demonstration of how this model can be used. A similar limited word model could be used in canine bomb detection to identify the exact explosive material the dog smelled, allowing the handler to anticipate the danger and explosive potential. Search and rescue, guide dogs, and many of applicable working dogs could apply this simple model for enhanced performance.

## Acknowledgements: 

Dog2Vec authors
Li, X., Zhu, K. Q., & Wu, M. (2025). Dog2vec: Self-Supervised Pre-Training for Canine Vocal Representation. Proc. 
Interspeech 2025, 1698–1702. https://doi.org/10.21437/Interspeech.2025-1287 Code: https://github.com/fispresent/dog2vec· 
Weights (dog2vec_130k_9.pt): https://doi.org/10.5281/zenodo.15494042 (CC BY 4.0)
Github repository-code: "https://github.com/fispresent/dog2vec"

Thank you to Elizabeth McNeill for helping in my research of Don the Talking Dog.

Thank you Dr. Fargo Tamas and Dr Zsiros Laszio of Barks Lab in Hungary, and Rada Mihalcea of MI University for taking the time to answer questions by email.

Shadowmaskkk for being the first to contribute to my early work on Github

I appreciate all of you for helping with my research and early model translator.

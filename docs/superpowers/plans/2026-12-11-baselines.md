# Word boundary baselines — spec

Baselines that predict word onsets per phone, used to interpret the model word-boundary measures (Approach A) by asking what drives each one: acoustics, stress, sublexical phonotactics, or lexical knowledge.

## Shared setup

- **Data:** estimate on LibriSpeech train; evaluate on dev and test, exactly like the other measures.
- **Unit:** phones from the dataset's forced alignments, ARPAbet. Drop stress marks everywhere except B2.
- **Syllables/stress:** use the syllabification and stress labels already in the dataset (don't re-derive them).
- **Target:** y_t = 1 if phone t is word-initial. Exclude utterance-initial phones (trivially 1).
- **Causality:** everything is left-context only, matching the models under study (which are strictly causal).
- **History:** oracle past boundaries. Past word boundaries are known; only the boundary before the current phone is predicted.
- **Output:** one score per phone, placed at that phone's onset time.
- **Evaluation:** same pipeline as the other measures: 20 ms tolerance; boundary P/R/F1 with threshold or peak settings tuned on dev; token-level F1; AUROC/AP on the graded per-phone scores; the specificity control (word-initial vs non-word-initial syllable onsets).

## B1. Acoustic (keep simple)

- Frame features at a 10 ms hop: log broadband envelope; its half-wave-rectified derivative; 32-band log-mel spectrogram; spectral flux.
- Left-only context window: the current frame plus the past ~100 ms, stacked.
- Classifier: L2 logistic regression with balanced class weights. Choose the regularization strength on dev.
- Training labels (frame level): positive = the word-onset frame ±1 frame; negative = all other frames.
- Per-phone readout: classifier score at the phone-onset frame.

## B2. Stress

- For each phone, take two features from the dataset labels: (a) whether the phone is a syllable onset; (b) if so, that syllable's lexical stress (primary, secondary, unstressed).
- Estimate P(word onset | category) as a lookup table on train.

## B3. Sublexical phonotactic

- A phone 4-gram LM with Kneser-Ney smoothing, trained on train transcripts as a phone stream with `#` tokens at word boundaries.
- The history h is the preceding phones, including the true `#` tokens (oracle history).
- Outputs per phone t:
  - **Prior:** P(# | h). This is the boundary expectation before x_t arrives.
  - **Posterior (main score):** P(# before x_t | h, x_t) = P(#|h)·P(x_t|h,#) / [P(#|h)·P(x_t|h,#) + P(¬#|h)·P(x_t|h,¬#)], where P(x_t|h,¬#) is the LM's distribution over non-`#` continuations, renormalized.
- Also save the prior→posterior gap (e.g. log ratio) as a "boundary surprise" regressor for the neural analyses.

## B4. Lexical (cohort)

- A pronunciation trie built from train transcripts, with word unigram frequencies from train.
- The current word's onset s is known (oracle history), so the prefix is p = x_s … x_{t−1}. The cohort is all words with prefix p, weighted by frequency.
- Outputs per phone t:
  - **Prior:** frequency mass of cohort words exactly equal to p, divided by total cohort mass.
  - **Posterior (main score):** compare
    - (a) p is a complete word and x_t starts a new word: mass(word = p) × P_init(x_t), where P_init is the unigram-weighted distribution over word-initial phones;
    - (b) x_t continues a cohort word: mass(words with prefix p·x_t).
    - Posterior = (a) / ((a) + (b)), with both terms normalized by total cohort mass.
- Fallback: if the cohort is empty (OOV prefix), use B3's score for that phone. Log how often this happens.
- Save the prior and the gap, as for B3.

## Planned follow-up (not a baseline)

Fit a logistic regression on the B1–B4 scores, then do variance partitioning of each model measure (per layer) against them to get each one's unique and shared contribution.

## Deliverables per baseline

A per-phone table (utterance id, phone index, phone, onset time, label, score, plus prior and gap for B3/B4), and the evaluation metrics on dev and test in the same format as the Approach A results.

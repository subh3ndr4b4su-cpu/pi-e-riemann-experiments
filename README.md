# Can a model learn from π, e, and the Riemann zeros?

A set of small, fully reproducible experiments testing whether an autoregressive
(next-token) model can learn anything from three kinds of "mathematical" data:

1. the decimal digits of **π** and **e**,
2. the same digits under **different tokenizations** and **paired** position-wise,
3. the **non-trivial zeros of the Riemann zeta function**.

Every claim here is a *measurement*, not an assertion. Each script prints its own
controls so you can see the detector works (it recovers known structure) before you
trust a null result.

## TL;DR of the findings

| Data | Is there structure a model can use? | Evidence |
|------|-------------------------------------|----------|
| π, e digits | **No.** Pure noise to any finite-context model. | Conditional entropy = log₂10 = 3.32 bits at every reliable order; a trained net stays at 10% accuracy (chance). |
| π digits, retokenized | **No.** Tokenizer moves no information. | Per-digit entropy invariant across 1/2/3/4-gram tokenizers; π ≡ random everywhere. |
| π paired with e | **No.** The two are independent. | Mutual information I(π;e) = 8×10⁻⁵ bits = the finite-sample noise floor. |
| Riemann zeros | **Yes — and they encode the primes.** | GUE level repulsion; next-spacing R² = 0.26 (vs 0.00 shuffled); Σcos(γₙ·log m) spikes exactly on prime powers. |

**Conclusion:** feeding a model a deterministic-but-structureless stream (digits) gives
it nothing to learn — the barrier is information-theoretic, not architectural, so no
tokenizer, pairing, or scaling helps. The Riemann zeros are the opposite: a genuinely
structured sequence whose *spectrum* reconstructs the primes. The catch is that the
prime content is **global/spectral**, not a local next-token relationship — so the right
tool is a spectral read-out, not a vanilla autoregressive LLM.

## Requirements

```bash
pip install numpy mpmath      # add --break-system-packages on a system Python
```

## How to run, step by step

### Part 1 — π and e digits

```bash
python3 gen_data.py        # generate 1,000,000 digits each of π and e -> pi.npy, e.npy
python3 entropy.py         # H(next | prev k digits) with controls (random / Markov / rational)
python3 tokenizer_test.py  # per-digit entropy under 1/2/3/4-gram tokenizers: π vs random
python3 neural.py          # train a net: it LEARNS the Markov control, FAILS on π (10% = chance)
```

What to look for: π, e and true-random sit at 3.32 bits/digit at every reliably
estimated order; the Markov control is recovered to 3 decimals (detector works); the
apparent drop at k≥5 is finite-sample bias (π and random drop in lockstep).

### Part 2 — pairing π with e

```bash
python3 pairwise.py        # mutual information I(π;e) + lagged cross-MI + pair-stream entropy
python3 cross_neural2.py   # can a net map π_n -> e_n? (no: 10%); controls hit 100%
```

What to look for: I(π;e) equals the shuffled/independent bias floor, while the positive
controls read the full 3.32 bits. Pairing two independent noise sources gives a bigger
noise source, not a learnable one.

### Part 3 — Riemann zeta zeros

```bash
python3 gen_zeros.py       # compute the first 1,500 non-trivial zeros via mpmath -> zeros.npy
python3 zero_analysis.py   # spacing statistics (GUE vs Poisson), sequential R², prime spectrum
```

What to look for:
- **[B]** unfolded nearest-neighbour spacings follow the GUE Wigner surmise, not Poisson
  (level repulsion — far fewer small gaps than random).
- **[C]** the next unfolded spacing is partly predictable from the previous few
  (R² ≈ 0.26) while the shuffled control is ≈ 0 — the sequence carries real correlations.
- **[D]** Σ cos(γₙ · log m) over the zeros spikes on prime powers (2,3,4,5,7,8,9,11,…)
  and is flat on composites; a random-point control with the same density shows no such
  peaks. The primes are the spectrum of the zeros.

## Files

- `gen_data.py` — generate π and e digits (mpmath), with sanity checks.
- `entropy.py` — plug-in conditional-entropy estimator with four controls.
- `tokenizer_test.py` — per-digit block entropy across tokenizations.
- `neural.py` — numpy MLP next-token model; Markov positive control + π.
- `pairwise.py` — mutual information, lagged cross-MI, pair-stream entropy.
- `cross_neural2.py` — same-position neural map π→e with working controls.
- `gen_zeros.py` — compute zeta zeros (incremental save).
- `zero_analysis.py` — spacing statistics, sequential predictability, prime spectrum.

## Honest caveats

- Entropy/MI estimates are plug-in and have finite-sample bias; every script includes a
  control that isolates it. We can't *prove* normality or π–e independence (both open
  conjectures) — only show no detectable structure down to ~10⁻⁴ bits at 10⁶ samples.
- The zero experiments use ~1,200–1,500 zeros, enough for the qualitative results above;
  sharper spectral peaks need more zeros.

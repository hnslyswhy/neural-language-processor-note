---
tags:
  - nlp
  - machine-learning
  - llm
  - course-notes
date: 2026-02-22
youtube link: https://www.youtube.com/watch?v=BjKMN286W2Y
status: in-progress
---

# Day 3 — Neural Language Models
## 1. Generating Text — Decoding

After training a language model, we use it to **generate** new text. This process is called **decoding**.

> [!info] Key Terms
> - **Inference**: The high-level process of using a *trained* model to produce outputs on new input. (Contrast with *training*, where we update the model's weights.)
> - **Decoding**: A specific form of inference where the model **generates text** by repeatedly predicting the next token, given everything that came before.

### The Basic Setup

We start with a **prefix** (the input context so far) and ask the model to predict what comes next:

```
Prefix: "My favourite LLM is"
          ↓
    Language Model
          ↓
P(w | "My favourite LLM is") — a probability distribution over every word in the vocabulary
```

The LM outputs **one number per vocabulary word** — all non-negative and summing to 1. This tells us how likely each word is to come next.

---

## 2. Decoding Strategies

### 2.1 Greedy Decoding

> [!tip] Greedy Decoding
> At each step, **always pick the single most probable next word**:
>
> $$\hat{w}_t = \arg\max_{w \in V}\ P(w \mid w_1, \ldots, w_{t-1})$$

> [!question] "Is the probability independent of the prefix?"
> he probability is conditioned on the prefix.** The LM computes $P(w \mid \text{prefix})$, meaning the prefix *fully determines* the output distribution. Different prefixes produce completely different distributions.

**Properties of greedy decoding:**
- **Deterministic** — given the same prefix, you always get the same output.
- **Fast and simple** — one forward pass per token.
- **Limitation** — can get stuck in repetitive loops (e.g., "The cat sat on the mat. The cat sat on the mat…") because it never explores less obvious but better continuations.

### 2.2 Sampling

> [!tip] Sampling
> Instead of always picking the **max**, we **randomly draw** from the probability distribution:
>
> $$w_t \sim P(w \mid w_1, \ldots, w_{t-1})$$

This introduces **randomness** — different runs produce different outputs, making text feel more creative and varied.

**The risk**: very low-probability words can still be sampled occasionally, leading to incoherent or surprising output.

#### Truncated Sampling — Top-k and Top-p

> [!question] "What is 'truncated vocabulary' in sampling?"
> To prevent sampling very unlikely words, we **truncate** (cut down) the vocabulary to only the most probable candidates *before* sampling. We never sample from the full vocabulary — only from a filtered shortlist.
>
> The three-step process:
> 1. **Feed prefix to LM** → model computes $P(w \mid \text{prefix})$ for every word in the vocabulary
> 2. **Truncate** → discard low-probability words; renormalise the remaining ones so they sum to 1
> 3. **Sample** → draw randomly from the truncated distribution
>
> Truncation happens *after* the prefix-conditioned distribution is already computed — it is just a filter on the tail. The prefix still fully determines which words rank at the top.

> [!example] Why the prefix still matters
> Prefix: "My favourite LLM is"
>
> | Word | $P(w \mid \text{prefix})$ |
> |------|--------------------------|
> | ChatGPT | 0.45 |
> | Gemini | 0.30 |
> | LLaMA | 0.15 |
> | Claude | 0.08 |
> | pizza | 0.001 |
> | elephant | 0.0001 |
>
> Top-k (k = 3) keeps {ChatGPT, Gemini, LLaMA}. A different prefix like "I want to eat" would produce a completely different shortlist. Truncation just removes the tail — the prefix shapes the entire distribution.

> [!info] Top-k Sampling
> Only keep the **k most probable words**; redistribute probability mass among them and sample.
>
> *Example (k = 3):* From {ChatGPT: 0.45, Gemini: 0.30, LLaMA: 0.15, Claude: 0.08, GPT-4: 0.02}, keep only {ChatGPT, Gemini, LLaMA}, renormalise to sum to 1, then sample.

!!!
> [!info] Top-p (Nucleus) Sampling
> Keep the **smallest set of words whose cumulative probability ≥ p**, then sample from that set.
>
> *Example (p = 0.9):* Sort words by probability descending. Add them until the running total hits 0.9. Sample only from those words.
>
> This adapts dynamically — when the model is confident (one word has 0.95 probability), the set is tiny; when it is uncertain, the set is larger.

### 2.3 Autoregressive Decoding

> [!important] Autoregressive Decoding
> After generating each token, **append it to the prefix** and feed the extended sequence back into the model to predict the *next* token. Repeat until a stop token is produced.

```
Step 1: "My favourite LLM is"            → model → "ChatGPT"
Step 2: "My favourite LLM is ChatGPT"    → model → "."
Step 3: "My favourite LLM is ChatGPT."   → model → </s>  ← stop! Done.
```

- This is how **all major LLMs** (ChatGPT, Claude, Gemini) generate text.
- The process stops when the model outputs a special **end-of-sequence token** `</s>`.
- Each token conditions on **all previously generated tokens**, preserving coherence.

> [!note] Why Not Generate Multiple Tokens at Once?
> Some research explores parallel generation, but generating multiple tokens simultaneously loses the dependency structure — the model can't condition token 3 on token 2 if they're generated at the same time. Autoregressive decoding trades speed for coherence, which is why major LLMs use it.

---

## 3. From N-Grams to Neural Language Models

N-gram models used **counts and division** to estimate probabilities. Neural LMs replace this with a **learnable neural network** that can generalise to unseen sequences.

| Feature | N-gram Models | Neural LMs |
|---------|--------------|------------|
| Probability estimation | Count / total count | Learned weight matrices |
| Word representation | One-hot (sparse) | Dense embeddings |
| Context window | Fixed ($n-1$ words) | Flexible (RNN / Transformer) |
| Unseen sequences | Probability = 0 (sparsity) | Generalises via embeddings |
| Storage | $V^n$ entries | Fixed-size weight matrices |

---

## 4. Word Embeddings

### 4.1 The Problem with One-Hot Vectors

In n-gram models, each word is represented as a **one-hot vector**: a $V$-dimensional vector with a single `1` at the word's position and `0` everywhere else ($V$ = vocabulary size).

$$\text{movie} = \langle 0,\ 0,\ \ldots,\ \underbrace{1}_{\text{index }i},\ \ldots,\ 0 \rangle \quad \in \mathbb{R}^V$$

$$\text{film} = \langle 0,\ 0,\ \ldots,\ \underbrace{1}_{\text{index }j},\ \ldots,\ 0 \rangle \quad \in \mathbb{R}^V$$

> [!warning] The Problem
> Every pair of words is **equally distant** from each other. "Movie" is no closer to "film" than it is to "elephant". The model learns nothing about semantic similarity — every word is a completely isolated symbol.
>
> This also means that if the model learned "movie" is usually followed by "theatre", it gets **zero benefit** when it encounters "film theatre" — those look like completely different words.

### 4.2 Dense Embeddings — The Solution

> [!success] Dense Word Embeddings
> Replace the sparse $V$-dimensional one-hot vector with a **dense low-dimensional learned vector** (e.g., $d = 300$):
>
> $$\text{movie} = \langle 0.3,\ -1.4,\ 5.8 \rangle$$
> $$\text{film} = \langle 0.2,\ -1.8,\ 6.3 \rangle$$
> $$\text{elephant} = \langle 7.9,\ 3.2,\ -17.5 \rangle$$

Now "movie" and "film" are **close together** in $d$-dimensional space (their vectors are similar), while "elephant" is far away. The model can generalise — knowledge about "movie" transfers to "film".

> [!info] How Embeddings Are Learned
> - At the start of training, all embeddings are **randomly initialised** (the model knows nothing about word relationships).
> - Through **backpropagation**, the model adjusts these vectors so that words appearing in similar contexts end up nearby in embedding space.
> - Each word has exactly **one embedding vector** — even polysemous words like "bank" (river bank vs. financial bank). The surrounding context in the model helps resolve ambiguity.

> [!question] "What is an embedding?"
> An embedding is a **translation** from a symbolic word (a string) into a **point in geometric space** (a vector of real numbers). The geometry of that space encodes semantic relationships: similar meaning → similar location.

---

## 5. Composition — Combining Embeddings

> [!question] "What is composition?"
> **Composition** is the step where we take the individual embeddings of each word in the prefix and combine them into a **single vector** that represents the meaning of the *whole* sequence.

[[Day 4 - Forward propagation in neural language models]]

Given embeddings for ["my", "favourite", "LLM", "is"]:

$$e_{\text{my}},\ e_{\text{favourite}},\ e_{\text{LLM}},\ e_{\text{is}} \quad \in \mathbb{R}^d$$

We need a single **prefix vector** $\mathbf{h} \in \mathbb{R}^d$ that encodes the full context so we can predict the next word.

Different neural architectures handle composition differently:

| Architecture    | Composition Method                                                   |
| --------------- | -------------------------------------------------------------------- |
| Feed-forward NN | Concatenate or average embeddings, pass through linear layers        |
| RNN / LSTM      | Process embeddings sequentially, maintaining a running hidden state  |
| Transformer     | Use **self-attention** to dynamically weigh each word's contribution |

---

## 6. Forward Propagation

**Forward propagation** is the complete flow from an input sequence to an output probability distribution — the model "thinking" about what word comes next.

```
Input:  ["My", "favourite", "LLM", "is"]
              ↓
   1. Look up word embeddings -- section 4 embedding 
              ↓
   2. Compose into prefix vector h ∈ ℝ^d  -- section 5 composition
              ↓
   3. Multiply by weight matrix W ∈ ℝ^{V × d}
              ↓
   4. Apply softmax
              ↓
Output: P(w | prefix) — probability distribution over vocabulary V
```

### 6.1 Step 3 — Projecting to Vocabulary Size (Logits)

The prefix vector $\mathbf{h} \in \mathbb{R}^d$ has $d$ dimensions. We need a score for each of the $V$ words in the vocabulary. We multiply by a **weight matrix** $W \in \mathbb{R}^{V \times d}$:

$$\mathbf{z} = W\mathbf{h} \quad \in \mathbb{R}^V$$

$\mathbf{z}$ is the **logits** vector — $V$ raw unnormalised scores, one per vocabulary word.

> [!example] Worked Example
> - Prefix vector: $\mathbf{h} = \langle -2.3,\ 0.9,\ 5.4 \rangle$ (dimension $d = 3$)
> - Vocabulary: {ChatGPT, LLaMA, Gemini, Claude} ($V = 4$)
> - Weight matrix $W \in \mathbb{R}^{4 \times 3}$: 4 rows (one per word), 3 columns (one per embedding dimension)
>
> ![[Pasted image 20260222120812.png]]
>
> The matrix-vector product $W\mathbf{h}$ gives a 4-dimensional logits vector — one score per candidate word.

> [!info] What Do the Weight Matrices Represent?
> - Each **row** of $W$ is a "query vector" for that vocabulary word.
> - A high dot product between a row and $\mathbf{h}$ means the model assigns a high score to that word.
> - Every entry in $W$ is a **learnable parameter** — adjusted during training via backpropagation to improve predictions.

### 6.2 Step 4 — Softmax: Converting Logits to Probabilities

The logit vector $\mathbf{z}$ contains raw scores that can be any real number (positive or negative). We need to convert them into a valid **probability distribution** — non-negative values that sum to 1. The **softmax function** does exactly this:

> [!info] Softmax Formula
> $$P(w_i \mid \text{prefix}) = \text{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\displaystyle\sum_{j=1}^{V} e^{z_j}}$$
>
> - $z_i$ = raw logit score for word $i$
> - $e^{z_i}$ = exponential of the score (always positive, regardless of whether $z_i$ is negative)
> - Dividing by $\sum_j e^{z_j}$ normalises so all values sum to 1

> [!tip] Why Exponential?
> The exponential $e^z$ has three useful properties:
> 1. Always **positive** (no negative probabilities)
> 2. **Amplifies differences** — higher logits get disproportionately higher probability
> 3. **Never zero** — even very negative logits get a small non-zero probability

 > [!Definition] logit 
 > is the raw score the network outputs for each word before any conversion to probability. It's just a number — can be positive, negative, large, small, anything.

  $$\mathbf{z} = W\mathbf{h} \quad \Rightarrow \quad \mathbf{z} = \langle 2.1,\ 0.3,\ 1.8,\ -0.5 \rangle$$

  These scores have no probabilistic meaning yet — they just say "ChatGPT scores higher than Claude". Softmax is what converts them into actual probabilities.

 > [!tip] Analogy
  Think of logits like raw exam scores (72, 45, 68, 12). They rank the students, but they don't tell you a probability. Softmax is like converting those scores into percentages that sum to 100%.

---
 >[!info] Why must probabilities be non-negative and sum to 1?

 - These are the two axioms of probability — they come from what "probability" means:
	 - A probability of −0.3 is meaningless. Likelihood can't be less than impossible (0)
 - Sums to 1
	 - The vocabulary covers all possible next words. Exactly one of them will be chosen, so the total certainty must be 100%.
	 - If they summed to 1.5, you'd be claiming 150% confidence across your options — that's incoherent. If they summed to 0.6, you'd be saying there's a 40% chance the next word is nothing.

---
  Softmax guarantees both properties automatically via the exponential (always positive) and the division by the total sum (normalises to 1).
  
> [!example] Softmax Walkthrough
> Logits $\mathbf{z} = \langle 2.1,\ 0.3,\ 1.8,\ -0.5 \rangle$ for {ChatGPT, LLaMA, Gemini, Claude}:
>
> | Word | Logit $z_i$ | $e^{z_i}$ | Probability |
> |------|------------|-----------|-------------|
> | ChatGPT | 2.1 | 8.17 | 0.49 |
> | LLaMA | 0.3 | 1.35 | 0.08 |
> | Gemini | 1.8 | 6.05 | 0.37 |
> | Claude | −0.5 | 0.61 | 0.04 |
> | **Sum** | | **16.18** | **1.00** |
>
> The model assigns 49% probability to ChatGPT, 37% to Gemini, etc.

---

## 7. Backpropagation — Training the Model

> [!info] Backpropagation
> **Backpropagation** (backprop) is the algorithm that computes how much each parameter in the model **contributed to the prediction error**. It then propagates this information backwards through the network so each parameter knows which direction to move to reduce the error.

### 7.1 The Training Loop

```
For each training example (prefix → true_next_word):

    1. Forward pass
       → compute P(w | prefix) for all w in vocabulary

    2. Compute loss
       → NLL = -log P(true_next_word | prefix)
          (how surprised was the model by the correct answer?)

    3. Backward pass (backprop)
       → compute gradient of loss w.r.t. every parameter

    4. Gradient descent update
       → nudge every parameter to reduce the loss
```

### 7.2 Gradient Descent

> [!info] Gradient Descent
> The **gradient** of the loss tells us in which direction each parameter should move to *increase* the loss. We move in the **opposite** direction to decrease it:
>
> $$\theta \leftarrow \theta - \eta \cdot \nabla_\theta \mathcal{L}$$
>
> - $\theta$ = all model parameters (embeddings, weight matrix entries)
> - $\eta$ = **learning rate** — controls the step size
> - $\nabla_\theta \mathcal{L}$ = gradient — points in the direction of steepest loss *increase*
> - Subtracting moves us **downhill** on the loss surface

> [!tip] Intuition for Gradient Descent
> Imagine you're blindfolded in a hilly landscape trying to reach the lowest valley (minimum loss). You feel the slope under your feet (the gradient) and take a step downhill. Repeat until you stop descending. That's gradient descent.
>
> The **learning rate** $\eta$ controls how big each step is — too large and you overshoot; too small and training takes forever.

---

## 8. Key Takeaways

> [!summary] Summary
> - **Inference** = using a trained model to produce outputs;
> - **Decoding** = generating text token by token
> - **Greedy decoding**: always pick $\arg\max P(w \mid \text{prefix})$ — deterministic, but can loop
> - Probability in greedy decoding **is** conditioned on the prefix — "greedy" means locally optimal, not context-free
> - **Sampling**: randomly draw from $P(w \mid \text{prefix})$ for diversity; **top-k / top-p** truncate the vocabulary first to avoid incoherent outputs
> - **Autoregressive decoding**: append each generated token to the prefix before generating the next — used by all major LLMs
> - Neural LMs replace count tables with **learnable weight matrices** and **word embeddings**
> - **One-hot vectors** treat all words as equally different; 
> - **dense embeddings** place similar words close together in geometric space
> - **Composition** combines word embeddings into a single prefix vector $\mathbf{h}$
> - **Forward pass**: embed → compose → $\mathbf{z} = W\mathbf{h}$ → softmax → $P(w \mid \text{prefix})$
> - **Softmax**: $\frac{e^{z_i}}{\sum_j e^{z_j}}$ — converts raw logits into a valid probability distribution
> - **Backpropagation** computes gradients; **gradient descent** updates parameters to minimise NLL loss

---

## 9. Vocabulary Cheat Sheet

| Term | Definition |
|------|-----------|
| **Inference** | Using a trained model to produce outputs (as opposed to training) |
| **Decoding** | Generating text from an LM by predicting tokens one at a time |
| **Greedy Decoding** | Always pick $\arg\max P(w \mid \text{prefix})$ — fast, deterministic |
| **Sampling** | Randomly draw next word from $P(w \mid \text{prefix})$ |
| **Top-k Sampling** | Sample only from the $k$ most probable words |
| **Top-p (Nucleus) Sampling** | Sample from smallest set with cumulative probability $\geq p$ |
| **Autoregressive** | Each generated token is appended to the prefix for the next step |
| **One-Hot Vector** | Sparse $V$-dim vector with a single 1 at the word's index |
| **Word Embedding** | Dense $d$-dim learned vector representing a word's meaning |
| **Composition** | Combining multiple word embeddings into one prefix representation |
| **Forward Propagation** | Computing the output distribution from the input sequence |
| **Logits ($\mathbf{z}$)** | Raw unnormalised scores before softmax; $\mathbf{z} = W\mathbf{h}$ |
| **Softmax** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ — converts logits to a probability distribution |
| **Weight Matrix ($W$)** | Learnable parameter matrix; rows are per-word query vectors |
| **Backpropagation** | Algorithm to compute gradients of the loss w.r.t. all parameters |
| **Gradient Descent** | $\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}$ — parameter update rule |
| **Learning Rate ($\eta$)** | Step size for gradient descent |
| **NLL Loss** | $-\log P(\text{true word} \mid \text{prefix})$ — training objective to minimise |

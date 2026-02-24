---
tags:
  - nlp
  - machine-learning
  - llm
  - course-notes
date: 2026-02-21
youtube link: https://www.youtube.com/watch?v=MwRLRKmOuWo
---

## 1. What is a Language Model?

> [!info] Definition
> A **language model (LM)** is a system that assigns a **probability** to a sequence of words (or tokens). The higher the probability, the more "natural" or "likely" the model considers that text.

Think of it like predicting how fluent a sentence sounds:

| Sentence | Probability |
|----------|------------|
| "I want to eat pizza" | High — natural sentence |
| "Pizza eat want I to" | Low — grammatically wrong |
| "I want to eat table" | Medium-low — grammatically ok, but semantically odd |

Language models are used for:
- **Next word prediction** (autocomplete on your phone)
- **Text generation** (GPT, Claude)
- **Spell checking / grammar checking**
- **Machine translation**

---

## 2. How LLMs Compute Probabilities

Given a sequence of words $w_1, w_2, \ldots, w_n$, a language model computes the **joint probability** of the entire sequence using the **chain rule of probability**.

> [!info] Chain Rule of Probability
> The chain rule lets us break a joint probability into a product of conditional probabilities:
>
> $$P(B \mid A) = \frac{P(A, B)}{P(A)}$$
>
> Which rearranges to:
>
> $$P(A, B) = P(A) \cdot P(B \mid A)$$

Applied to a full sentence:

$$P(w_1, w_2, \ldots, w_n) = P(w_1) \cdot P(w_2 \mid w_1) \cdot P(w_3 \mid w_1, w_2) \cdots P(w_n \mid w_1, \ldots, w_{n-1})$$

Each term $P(w_i \mid w_1, \ldots, w_{i-1})$ answers: *"Given everything I've seen so far, how likely is this next word?"*

> [!example] Example
> $P(\text{"I want pizza"}) = P(\text{I}) \times P(\text{want} \mid \text{I}) \times P(\text{pizza} \mid \text{I want})$

---

## 3. Count-Based Language Models

The simplest approach: **estimate probabilities from raw counts** in a training corpus.

$$P(\text{Gemini} \mid \text{My favorite LLM is}) \approx \frac{\text{Count("My favorite LLM is Gemini")}}{\text{Count("My favorite LLM
is")}}$$

> [!example] Intuition
> If "My favorite LLM is" appears 100 times and "My favorite LLM is Gemini" appears 30 of those times:
> $$P(\text{Gemini} \mid \text{My favorite LLM is}) = \frac{30}{100} = 0.30$$

---

### 3. Problems with Count-Based LLMs

#### 3.1 Data Sparsity

> [!warning] Sparsity Problem
> **Sparsity** = most possible word sequences have **zero counts** in training data, so their probability becomes zero — even if they're valid sentences.
>
> Language has a huge vocabulary and exponentially many possible sequences. Even enormous datasets can't cover all combinations.

> [!example] Example
> "My favorite LLM is Gemini" → might appear in training. Count > 0. ✅
> "My absolute favorite LLM is Gemini" → probably never seen. Count = 0. Probability = 0. ❌

#### 3.2 Storage Cost

> [!warning] Storage Problem
> Storing all possible n-word sequence counts requires $V^n$ entries ($V$ = vocabulary size).
>
> With $V = 50{,}000$ and $n = 5$: that's $50{,}000^5 \approx 3 \times 10^{23}$ entries. Completely impractical.

---

## 4. N-Gram Models — The Solution

> [!tip] Key Idea: The Markov Assumption
> Instead of conditioning on **all** previous words, we approximate by only looking at the **last $n-1$ words**.
>
> $$P(w_i \mid w_1, \ldots, w_{i-1}) \approx P(w_i \mid w_{i-(n-1)}, \ldots, w_{i-1})$$

N-gram models **drop far-back context** to avoid sparsity and reduce storage.

| Model | $n$ | Conditions on | Example |
|-------|-----|--------------|---------|
| **Unigram** | 1 | Nothing — just word frequency | $P(\text{pizza})$ |
| **Bigram** | 2 | Previous 1 word | $P(\text{pizza} \mid \text{eat})$ |
| **Trigram** | 3 | Previous 2 words | $P(\text{pizza} \mid \text{to eat})$ |
| **4-gram** | 4 | Previous 3 words | $P(\text{pizza} \mid \text{want to eat})$ |

> [!example] Bigram vs. Trigram Approximation
> Full conditioning (impractical):
> $$P(\text{Gemini} \mid \text{My favorite LLM is})$$
>
> **Bigram** (last 1 word):
> $$P(\text{Gemini} \mid \text{is}) = \frac{\text{Count("is Gemini")}}{\text{Count("is")}}$$
>
> **Trigram** (last 2 words — more context, more accurate):
> $$P(\text{Gemini} \mid \text{LLM is}) = \frac{\text{Count("LLM is Gemini")}}{\text{Count("LLM is")}}$$

#### [[Day 3 - Neural language models]]
---

## 5. Worked Example — Dr. Seuss Corpus

**Training corpus (3 sentences):**
```
<s> I am Sam </s>
<s> Sam I am </s>
<s> I do not like green eggs and ham </s>
```

> [!info] Sentence Boundary Tokens
> `<s>` = start-of-sentence token
> `</s>` = end-of-sentence token
>
> Added so the model learns what words commonly start or end sentences.

### Types vs. Tokens

> [!info] Vocabulary / Types / Tokens
> - **Vocabulary**: the full set of unique symbols → `{<s>, </s>, I, am, Sam, do, not, like, green, eggs, and, ham}` = 12 entries
> - **Types**: unique words (= vocabulary size here)
> - **Tokens**: every single occurrence, including duplicates
>
> In "Sam I am, I am Sam": "am" is **1 type** but **3 tokens**.

### Bigram Probability Table

$$P(w_i \mid w_{i-1}) = \frac{\text{Count}(w_{i-1},\ w_i)}{\text{Count}(w_{i-1})}$$

| Bigram | Count (pair) | Count (prefix) | Probability |
|--------|-------------|---------------|-------------|
| $P(\text{I} \mid \texttt{<s>})$ | 2 | 3 | $\frac{2}{3} \approx 0.67$ |
| $P(\text{Sam} \mid \texttt{<s>})$ | 1 | 3 | $\frac{1}{3} \approx 0.33$ |
| $P(\text{ham} \mid \texttt{<s>})$ | 0 | 3 | $0$ ← sparsity! |

> [!important] Key Insight
> $P(\text{ham} \mid \texttt{<s>}) = 0$ not because "ham" starting a sentence is impossible — it's just **unseen** in our tiny corpus.
This zero-probability problem is what motivates **smoothing techniques**.

### Storage Complexity

| Model | Entries needed ($V = 1{,}000$) |
|-------|-------------------------------|
| Unigram ($V^1$) | 1,000 |
| Bigram ($V^2$) | 1,000,000 |
| Trigram ($V^3$) | 1,000,000,000 |
| 4-gram ($V^4$) | 1 trillion |

---

## 6. Overfitting vs. Underfitting

Choosing $n$ is a trade-off:

> [!danger] Overfitting (Too Large $n$)
> **Overfitting** = the model memorizes training data so well it can't generalize to new text.
>
> - Large $n$ → sees very specific sequences → if they don't appear in new text, probability = 0
> - The model is too rigid; it only "accepts" sequences seen in training exactly
>
> *Analogy: A student who memorizes every practice problem word-for-word but fails when the wording changes slightly.*

> [!danger] Underfitting (Too Small $n$)
> **Underfitting** = the model is too simple to capture meaningful patterns.
>
> - Unigram ($n=1$) ignores all context — $P(\text{eggs})$ is the same regardless of what came before
> - Can't distinguish "green eggs" from "rotten eggs"
>
> *Analogy: A student who always picks the most common answer regardless of the question.*

```mermaid
graph LR
 A["Unigram\nUnderfits\nNo context"] --> B["Bigram / Trigram\nGood balance"]
 B --> C["Large n\nOverfits\nSparsity returns"]
 style A fill:#ff9999
 style B fill:#99ff99
 style C fill:#ff9999
```

> [!tip] Rule of Thumb
> Trigrams and 4-grams offer a good balance in practice. But even these fail for long-range dependencies — which is why **neural language models** (Transformers) were developed.

---

## 7. Evaluating Language Models

### 7.1 The Numerical Underflow Problem

When computing the probability of a long sequence using the chain rule, you multiply many small probabilities together:

$$P(w_1, \ldots, w_T) = \prod_{t=1}^{T} P(w_t \mid w_1, \ldots, w_{t-1})$$

> [!warning] Problem: Numerical Underflow
> Each conditional probability is a small number (e.g., 0.01). Multiplying hundreds of them gives something like $0.01^{100} =
10^{-200}$ — too small for computers to represent accurately. This is called **numerical underflow**.

### 7.2 Log Probability

> [!tip] Solution: Use Logarithms
> Instead of multiplying probabilities, we **sum their logarithms**:
>
> $$\log P(w_1, \ldots, w_T) = \sum_{t=1}^{T} \log P(w_t \mid w_1, \ldots, w_{t-1})$$
>
> Since $\log$ converts products to sums, we avoid underflow entirely.
>
> **Higher log probability = better model** (less negative number, closer to 0).

### 7.3 Average Log Probability (Per-Token)

To compare models on texts of different lengths, we normalize by the number of tokens $T$:

$$\text{Avg log prob} = \frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid w_1, \ldots, w_{t-1})$$

This gives the **per-token log probability** — how confident the model is on each word on average.

### 7.4 Loss Function — Negative Log Likelihood

> [!info] Loss Function
> In training, we want to **maximize** log probability, which is equivalent to **minimizing** negative log probability:
>
> $$\mathcal{L} = -\frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid w_1, \ldots, w_{t-1})$$
>
> This is the **negative log-likelihood (NLL)** loss — the standard loss function for training language models.

### 7.5 Perplexity (PPL)

> [!info] Perplexity — Definition
> **Perplexity** is the standard metric for evaluating language models. It is defined as:
>
> $$\text{PPL} = \exp\!\left(-\frac{1}{T} \sum_{t=1}^{T} \log P(w_t \mid \text{context})\right) = e^{\mathcal{L}}$$
>
> **Lower perplexity = better model.**
> **Higher probability assigned to the text → lower perplexity.**

> [!tip] Intuition for Perplexity
> Perplexity measures **how many equally likely choices the model is deciding between** at each step.
>
> - PPL = 10 → at each word, the model is as confused as if it were choosing uniformly from 10 options
> - PPL = 2 → the model is very confident, like flipping a coin between 2 choices
> - PPL = 1 → perfect model (predicts every word with certainty)

> [!example] More Context → Lower Perplexity
> | Model | Conditioning | PPL |
> |-------|-------------|-----|
> | Unigram | $P(\text{Gemini})$ | High — no context, many equally likely words |
> | Bigram | $P(\text{Gemini} \mid \text{is})$ | Lower — "is" narrows the options |
> | Trigram | $P(\text{Gemini} \mid \text{LLM is})$ | Even lower — "LLM is" strongly implies a model name |
>
> More context → model is less "perplexed" → lower PPL.

 overfitting -> PPL(train) is low, PPL(test) is high
 
---

## 8. Key Takeaways

> [!summary] Summary
> - A **language model** assigns probabilities to text using the chain rule of probability
> - **Count-based LMs** estimate probabilities from corpus frequencies
> - Two main problems: **sparsity** (zero counts) and **storage cost** ($V^n$)
> - **N-gram models** fix this via the **Markov assumption** — condition only on last $n-1$ words
> - Larger $n$ → more context but more sparsity (overfitting); smaller $n$ → less sparsity but less context (underfitting)
> - **Log probability** avoids numerical underflow when evaluating sequences
> - **Perplexity (PPL)** = standard evaluation metric; lower is better; measures average branching factor

---

## 9. Vocabulary Cheat Sheet

| Term | Definition |
|------|-----------|
| **Language Model** | Assigns probabilities to word sequences |
| **Conditional Probability** | $P(B \mid A)$ — probability of B given A occurred |
| **Chain Rule** | $P(A,B) = P(A) \cdot P(B \mid A)$ |
| **Corpus** | Training dataset of text |
| **Vocabulary ($V$)** | Complete set of unique tokens the model knows |
| **Type** | A unique word in the vocabulary |
| **Token** | A single occurrence of a word (duplicates count) |
| **Sparsity** | Zero-count problem for unseen sequences |
| **N-gram** | Contiguous sequence of $n$ words |
| **Markov Assumption** | Only last $n-1$ words matter for prediction |
| **Overfitting** | Model memorizes training data, fails to generalize |
| **Underfitting** | Model too simple, misses real patterns |
| **Log Probability** | $\log P$ — avoids numerical underflow |
| **NLL Loss** | Negative log-likelihood — training objective to minimize |
| **Perplexity (PPL)** | $e^{\text{NLL}}$ — evaluation metric; lower = better |
| **$\langle s \rangle$ / $\langle /s \rangle$** | Sentence start/end boundary tokens |

---

## 11. What's Next

- [[Smoothing Techniques]] — Handling zero-probability sequences (Laplace, Kneser-Ney)
- [[Neural Language Models]] — How neural nets replace count tables
- [[Word Embeddings]] — Representing words as dense vectors
- [[Transformer Architecture]] — The architecture behind modern LLMs
- [[Attention Mechanism]] — How models handle long-range dependencies

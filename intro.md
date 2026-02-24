---
tags:
  - nlp
  - machine-learning
  - llm
  - course-notes
date: 2026-02-20
youtube link: https://www.youtube.com/watch?v=eVXhKC3K4dI&list=PLWnsVgP6CzaeR8srSti9zRNsEpbTbL1nf&index=24&t=12s
---
## 1. What is Natural Language Processing?

**Natural Language Processing (NLP)** is a field at the intersection of **linguistics**, **computer science**, and **artificial intelligence** that gives computers the ability to understand, interpret, and generate human language.

> [!info] Definition
> **NLP** = teaching machines to read, understand, and produce text (or speech) the way humans do.

### Natural Language vs. Programming Language

| | Natural Language | Programming Language |
|---|---|---|
| **Examples** | English, Chinese, Spanish | Python, Java, C++ |
| **Ambiguity** | Very ambiguous | Completely unambiguous |
| **Rules** | Informal, constantly evolving | Strict — errors crash programs |
| **Origin** | Emerged organically over centuries | Deliberately designed by engineers |

> [!example] Why Ambiguity Matters
> *"I saw the man with the telescope."*
> - Meaning 1: I used a telescope to see the man.
> - Meaning 2: I saw a man who was holding a telescope.
>
> A human resolves this instantly from context. Teaching a machine to do the same is the core challenge of NLP.

---

## 2. Types of NLP Tasks

### 2.1 Supervised Learning — *Text → Labels*

> [!info] Definition
> Training a model on **labeled examples** (input → correct answer) so it learns to predict labels for new, unseen text.

**Common tasks:** Sentiment Analysis, Spam Detection, Text Classification

> [!example] Amazon Reviews
> - Input: *"This headphone broke after two days. Total waste of money."*
> - Label: **Negative** ⭐
>
> Train on thousands of such pairs → model predicts sentiment on new reviews automatically.

---

### 2.2 Unsupervised Learning — *Find Hidden Patterns*

> [!info] Definition
> Training on **raw text with no labels** — the model discovers structure on its own.

**Example**
> [!example] Social Media Trends
> Feed a model millions of tweets with no labels. It might discover that "inflation," "prices," and "cost of living" cluster together → people are talking about economic hardship. No human told it what to look for.

#### Self-Supervised Learning

> [!tip] Key connection to LLMs
> GPT-style models are pre-trained using **self-supervised learning** — a special form of unsupervised learning where the task is simply: *predict the next word*. This is how models learn a rich understanding of language from raw internet text — no human labels required.

> [!note]
> Raw text from the internet, books, and code repositories is used as training data — **no human labels needed**. The label for each word is just the *next word in the sentence*.
>
> ```
> Input:  "The cat sat on the"
> Label:  "mat"   ← the model's job is to predict this
> ```
>
> Do this billions of times → the model learns grammar, facts, reasoning, and common sense.

---

### 2.3 Reinforcement Learning — *Teaching Models to Reason Better*

> [!info] Definition
> Training a model by giving it **rewards for good behavior** and penalties for bad behavior — encouraging better reasoning and problem-solving over time.

In NLP, this is most famously used as **RLHF — Reinforcement Learning from Human Feedback**.

> [!example] How ChatGPT Was Fine-Tuned with RLHF
> 1. The model generates several responses to the same question.
> 2. Human raters **rank** the responses from best to worst.
> 3. A "reward model" is trained on those rankings.
> 4. The main model is updated to produce responses that score highly.
>
> This is why ChatGPT sounds helpful and avoids harmful outputs — it was *trained* to do so through human feedback.

---

## 3. Language Modeling

> [!info] Definition
> **Language modeling** is the task of predicting the next word (or token) in a sequence, given all the words before it.
>
> *"The cat sat on the ___"* → model predicts: `mat`, `floor`, `roof`, ...

### The Three Paradigms of Modern LLM Development

| Stage | What Happens | Who Does It |
|---|---|---|
| **Pre-training** | Train from scratch on trillions of words | Only a few companies (OpenAI, Google, Meta, Anthropic) — requires massive compute |
| **Fine-tuning** | Take a pre-trained model and specialise it on a specific task or domain | Many companies and researchers |
| **Prompting** | Guide a fine-tuned model's behaviour with carefully written instructions | Everyone — no training required |

> [!tip] Mental Model
> Think of pre-training as giving a model a university education. Fine-tuning is like an internship in a specific field. Prompting is like giving that employee a clear briefing before a meeting.

---

## 4. Syntax vs. Semantics

This is one of the most fundamental distinctions in linguistics — and in NLP.

> [!tip] Summary
> **Syntax** = *how* words are arranged (grammar / structure)
> **Semantics** = *what* those words mean (meaning / interpretation)

---

### 4.1 Syntax — The Structure of Language

> [!info] Definition
> **Syntax** refers to the rules governing how words are combined into phrases and sentences. It is about **form**, not **meaning**.

A sentence can be syntactically correct but semantically nonsensical:

> [!example] Famous Example (Noam Chomsky)
> *"Colorless green ideas sleep furiously."*
> - **Syntactically** ✅ — perfectly grammatical (adjective + noun + verb + adverb)
> - **Semantically** ❌ — complete nonsense; ideas can't sleep, green can't be colorless

#### The Syntactic Pipeline

Language has a hierarchy from smallest to largest units:

```
Characters → Morphemes → Words → Phrases → Sentences
     a          un+happy   unhappy  very unhappy  "I am very unhappy"
```

| Level | Term | Example |
|---|---|---|
| Characters | — | `h`, `e`, `l`, `l`, `o` |
| Morphemes | Morphology | `un` + `happy` (smallest meaning-bearing units) |
| Words | Lexicon | `unhappy`, `running` |
| Phrases | Constituents | `the big red dog` |
| Sentences | — | `The big red dog ran away.` |
#### Tokenization
> [!note] Tokenization
> **Tokenization** = splitting raw text into **tokens** (words or sub-words) that the model can process.
>
> ```
> Input:  "I'm learning NLP!"
> Tokens: ["I", "'m", "learning", "NLP", "!"]
> ```
>
> Modern LLMs use **subword tokenization** (e.g., Byte Pair Encoding). `"unhappy"` might become `["un", "happy"]` — this helps handle rare or unknown words.

> [!important] How LLMs Changed Syntax
> Traditional NLP needed **hand-crafted parsers and grammar rules** to extract structure before doing anything useful.
>
> **Modern LLMs learn syntactic structure implicitly** — just by predicting the next word billions of times, they internalise grammar without being explicitly taught it. No separate parser needed.

---

### 4.2 Semantics — The Meaning of Language

> [!info] Definition
> **Semantics** = the study of **meaning** — what words and sentences refer to, and how they relate to each other and to the world.

#### Why Semantics is Hard for Machines

**Challenge 1: Coreference Resolution** — linking related mentions across sentences

> [!example]
> > *"The trophy didn't fit in the suitcase because **it** was too big."*
>
> What does "it" refer to — the trophy or the suitcase?
> *(Answer: the trophy — but you need world knowledge to know that.)*

**Challenge 2: Pragmatics** — what is *implied*, not said

> [!example]
> 
> >*"It's cold in here"* might be a request to close the window — not just an observation about temperature.
>
>  Language is always used **in a context** — who is speaking, to whom, with what intent. Understanding communication events means understanding speech acts: is this a question, a request, a promise, a warning? Humans understand this instantly. Machines must be taught to.

---
### Why Syntax Alone Isn't Enough

> [!warning] The Core Limitation
> A model that only understands syntax knows **how** sentences are structured but not **what** they mean. It can't:
> - Relate information across sentences
> - Understand implied or contextual meaning
> - Answer questions that require world knowledge
>
> This is why modern LLMs are trained to capture deep **semantic** representations — not just surface structure.

> [!example] Syntax vs. Semantics in Action
> Both sentences have identical syntactic structure (Subject + Verb + Object):
> 1. *"The dog bit the man."*
> 2. *"The man bit the dog."*
>
> Syntax alone can't tell you which one is surprising or newsworthy. Semantics (and world knowledge) can.

---

## 5. Big Picture — How It All Connects

```mermaid
graph TD
    A[Raw Text] --> B[Tokenization\nSyntax Level]
    B --> C[Word Representations\nEmbeddings]
    C --> D[Attention and Context\nTransformer]
    D --> E{NLP Task}
    E --> F[Classification\nSupervised]
    E --> G[Topic Discovery\nUnsupervised]
    E --> H[Text Generation\nLLMs]
    E --> I[Better Reasoning\nRLHF]
```

---

## 6. Key Takeaways

> [!summary]
> 1. **NLP** teaches machines to understand and generate human language.
> 2. Language tasks span **supervised**, **unsupervised**, **generative**, and **reinforcement learning** paradigms.
> 3. **Language modeling** (predict the next word) is the core engine behind all modern LLMs.
> 4. Pre-training → Fine-tuning → Prompting is the modern LLM development pipeline.
> 5. **Syntax** = structure. **Semantics** = meaning. Both are essential for deep language understanding.
> 6. Traditional NLP needed separate tools for syntax. LLMs learn both implicitly from raw text.

---

## 7. Vocabulary Cheat Sheet

| Term | Definition |
|---|---|
| **NLP** | Teaching machines to understand and generate human language |
| **Token** | The basic unit a model processes (word, subword, or character) |
| **Tokenization** | Splitting raw text into tokens |
| **Morphology** | The study of word structure (prefixes, roots, suffixes) |
| **Syntax** | Rules governing sentence structure |
| **Semantics** | The study of meaning in language |
| **Language Modeling** | Predicting the next word/token in a sequence |
| **Self-supervised Learning** | Learning by predicting missing/next words — no human labels needed |
| **Pre-training** | Training a model from scratch on trillions of words |
| **Fine-tuning** | Specialising a pre-trained model on a specific task |
| **Prompting** | Guiding model behaviour with written instructions |
| **RLHF** | Reinforcement Learning from Human Feedback — how ChatGPT is aligned |
| **Embedding** | A numerical vector representation of a word or sentence |
| **LLM** | Large Language Model (e.g., GPT-4, Claude, Gemini) |

---
*Notes from course lecture. Last updated: 2026-02-20.*

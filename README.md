# AZ4C Campus Assignment, Level 4: HR policy assistant

Welcome. This is the level 4 problem in AZ4C's campus drive. It should take **about 15 to 20 hours**, and you have **4 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. A free local model (Ollama) is optional.

Level 4 is hard on purpose. **An unfinished solution with clear reasoning can score more than a finished level 1.** If you run out of time, stop, and write down what works, what doesn't, and what you would do next.

> **Keep the `assistant` folder and its function names as they are.** Our hidden tests run your code through them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade one problem: if you started another level first, delete that level's folder before you hand in.

## The business problem

Tarangini Softworks (a made-up company) has 1,200 employees and a long employee handbook: 25 chapters, over 100 numbered sections, tables and appendices. Every day HR answers the same questions: "How many leaves do I have?", "Can I work from home on Friday?", "What is the hotel limit in Pune?". The answers are all in the handbook, but nobody reads it.

HR wants an assistant that:

1. answers **only from the handbook**, never from general knowledge;
2. says **which section** the answer comes from (for example "4.2 Earned leave"), so people can check it;
3. replies **"Please ask HR"** when the handbook doesn't cover the question, instead of guessing.

A wrong answer here is worse than no answer: an employee who is told the wrong notice period can lose money.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/handbook.md` and `data/sample_qa.json`. Every student's handbook has different numbers, so please use the email your invitation was sent to.

Read the handbook before you write code. Look for the tricky parts: an old policy replaced by a new one, exceptions, tables, sections that look alike, worked examples.

## Step 1: research first (RESEARCH.md)

Before you build, find out how this is usually done, and fill in `RESEARCH.md` (one page). Compare at least:

- **Chunking:** how to split a long document (by heading, by fixed size, with overlap...). What goes wrong with each?
- **Retrieval:** keyword search (for example BM25), vector search (embeddings), and hybrid (both). Which fits a handbook full of numbers and section names?
- **Stopping made-up answers:** how does your assistant know when the handbook doesn't answer the question?
- **Your test set:** write **at least 20 questions** with the right answer and section (include some the handbook does not cover, and some phrased differently from the handbook). Report your own accuracy on them.

## Step 2: build the assistant

Write `answer(question)` in `assistant/qa.py`. Its docstring is the contract:

```python
answer("How many earned leaves do I get?")
# {"answer": "You get 18 days of earned leave a year.", "section": "4.2 Earned leave"}

answer("Does the company pay for my gym?")
# {"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

You choose the method. Some options:

- **No model:** keyword retrieval plus rules to pull out the right sentence. Free, fast, and you can explain every answer.
- **With a model:** retrieve the right sections, then ask a model to answer from them only. `assistant/llm.py` supports OpenAI-compatible endpoints. It uses the official Groq Python SDK for Groq endpoints and the standard-library HTTP implementation for other compatible endpoints. Ollama on your laptop and Azure for Students are also possible options. Read its docstring.

You may use any library (list it in `requirements.txt`). Two rules:

- Always read the handbook with `load_handbook()`: we test on a handbook you have not seen (same sections, different numbers), so answers typed into your code will be wrong.
- We test with **our own model settings** (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`), so don't hard-code yours, and never commit an API key.

## Deliverables

1. A **public GitHub repository** with your code, your own tests in `tests/`, and this README with your notes below.
2. `RESEARCH.md`, filled in.
3. A **video of at most 5 minutes** (screen and voice): run your assistant on a few questions, including one it should refuse, and explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

## How we score (100 points, plus a level 4 bonus of 15)

| Part | Points |
| --- | --- |
| Hidden tests: 30 questions on a handbook you haven't seen (right fact, right section, "ask HR" when it isn't there) | 50 |
| RESEARCH.md: what you compared, what you chose and why, your accuracy on your own test set | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README notes and an honest AI-use note | 5 |

In the hidden tests, **a made-up answer to a question the handbook doesn't cover costs you points**; "Please ask HR" does not. Some questions are phrased differently from the handbook, some have two parts, and some try to trick the assistant.

## Rules

- Your own work. AI tools (ChatGPT, Copilot, others) are allowed: say how you used them in your notes. Be honest: it counts, and you must be able to explain your code in the video.
- Don't edit the generated data files. Don't commit API keys.

## Submit

Push your work to a public GitHub repository, then use the submit link in your invitation email to send us the repository link and the video link before the deadline.

## Your notes

### How to run

1. Generate the handbook using the invitation email:
   `python data/generate.py --me your.email@example.com`
2. Install the project requirements:
   `python -m pip install -r requirements.txt`
3. Run the tests:
   `python -m pytest -v`
4. Ask a question from the project root:
   `python -c "from assistant.qa import answer; print(answer('How many casual leave days are provided?'))"`

The assistant reads `data/handbook.md` through `load_handbook()`. To use a model endpoint, set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in the environment before running it. For Groq endpoints, the project uses the official Groq Python SDK (included in `requirements.txt`); for other OpenAI-compatible endpoints, it uses the standard-library HTTP implementation. The API key is read from the environment and must never be committed to the repository. If model settings are not supplied, the assistant uses its conservative extractive fallback.

### What was challenging and how I approached it

The main challenge was retrieving the correct policy when the handbook contains similar sections, tables, and older policies that have been replaced. I used heading-based chunks to keep each policy section and its tables together, marked superseded content so it is excluded from retrieval, and used BM25 with HR-related synonym expansion. I also implemented TF-IDF and hybrid Reciprocal Rank Fusion so I could compare retrieval strategies. For travel questions, the fallback reads the applicable grade and city values from the handbook table instead of relying on fixed amounts.

Another challenge was avoiding unsupported answers. The assistant is instructed to answer only from retrieved handbook evidence. It validates the returned section against retrieved section IDs. The extractive fallback also uses lexical coverage and BM25 score checks to avoid answering when sufficient evidence is unavailable. Numerical claims are checked against retrieved evidence, while allowing the exact city hotel-limit calculation defined by the handbook's travel uplift rule. These safeguards reduce the risk of unsupported answers, but they do not guarantee that every non-numerical statement is correct.

### What I would improve with more time

I would add a dense embedding retriever and evaluate it against the current BM25, TF-IDF, and hybrid approaches. I would also add stronger retrieval-confidence checks and deeper validation for multi-part and non-numeric claims. I tested the live Groq path with representative direct, unsupported, multi-part, and current-policy questions. With more time, I would evaluate the live LLM path against the complete test set and the exact model endpoint configuration supplied for grading.

### AI-use note

I used ChatGPT to help research retrieval approaches, draft and review code, design test questions, and interpret test failures. I also used it to debug the Groq HTTP integration. I ran the code and tests locally, checked the outputs against my generated handbook, and remain responsible for reviewing and explaining the submitted implementation.

## Run the local experiments

Generate your own handbook first, then run:

```bash
python scripts/compare_chunking.py
python scripts/compare_retrieval.py
python scripts/evaluate.py
python -m pytest -v
```

`compare_retrieval.py` reports Recall@1, @3 and @5 for BM25, a sparse TF-IDF vector baseline, and hybrid RRF. `evaluate.py` checks predefined required fact fragments, cited sections, refusal phrases and false refusals on the gold set. These automated checks are not a full semantic evaluation of every answer. The TF-IDF implementation is a sparse term-vector baseline, not a neural dense-embedding model; that is listed as future work in `RESEARCH.md`.

## Implementation notes

- Section-based chunks preserve headings, tables and current/superseded status.
- BM25 retrieval filters superseded policies and expands common HR paraphrases.
- Hybrid RRF and TF-IDF vector retrieval are included for comparison.
- When an LLM endpoint is configured, answers are generated from retrieved current evidence, checked against retrieved section IDs, and rejected if they contain unsupported numeric values. Without an endpoint, a conservative extractive fallback is used.
- Groq endpoints use the official Groq SDK; other OpenAI-compatible endpoints use the standard-library HTTP implementation.
- The fallback reads travel allowances from the handbook table and applies the stated city uplift when the question requires it.
- A small set of common explicit prompt-injection patterns is rejected. This is a basic safeguard, not a complete prompt-injection defense.

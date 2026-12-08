# Research note

## 1. Chunking strategy

I compared three approaches on my generated handbook:

  ------------------------------------------------------------------------
  Strategy                                    Result Main trade-off
  --------------------- ---------------------------- ---------------------
  Section heading         118 chunks (114 current, 4 Preserves policy
                                         superseded) text, tables, section
                                                     IDs and status; some
                                                     chunks are long

  Fixed size (180            49 chunks; 2 start at a Consistent size, but
  words, 30 overlap)                         heading may split policies
                                                     and tables

  Paragraph               408 chunks; 118 start at a Keeps paragraphs
                                             heading intact, but often
                                                     loses section context
  ------------------------------------------------------------------------

**Choice:** I use section-based chunking because HR answers need
complete conditions, table context and reliable section citations. The
comparison can be reproduced with `python scripts/compare_chunking.py`.

**Sources:** [LangChain text
splitting](https://docs.langchain.com/oss/python/integrations/splitters);
[LlamaIndex
SentenceSplitter](https://developers.llamaindex.ai/python/framework-api-reference/node_parsers/sentence_splitter/).

## 2. Retrieval strategy

I compared BM25 keyword retrieval, sparse TF-IDF vector retrieval, and
hybrid Reciprocal Rank Fusion (RRF).

  Method            Recall@1   Recall@3   Recall@5
  --------------- ---------- ---------- ----------
  BM25                  100%       100%       100%
  TF-IDF vector        91.7%      95.8%       100%
  Hybrid RRF           95.8%       100%       100%

These results are from 24 answerable development questions. **Choice:**
BM25 with HR synonym expansion and current-policy filtering performed
best on this set. It is also straightforward for exact policy terms,
section numbers and amounts. TF-IDF is a sparse vector baseline, not a
neural embedding model; dense embeddings remain future work. Reproduce
with `python scripts/compare_retrieval.py`.

**Sources:** [Elasticsearch
BM25](https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity);
[Sentence Transformers semantic
search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html);
[Cormack et al. (2009), RRF](https://doi.org/10.1145/1571941.1572114).

## 3. Preventing unsupported or unsafe answers

Retrieval excludes superseded policies, including older Appendix A
content. The LLM prompt restricts answers to retrieved handbook
evidence, asks it to answer every part, and treats the employee's
question as untrusted input. The returned section is checked against
retrieved sections, and numerical claims are checked against evidence
(including the handbook-defined travel allowance uplift calculation).
Common explicit prompt-injection patterns are also rejected.

These safeguards reduce risk; they do not prove every non-numerical
claim is correct. Questions not supported by the handbook should receive
the required "Please ask HR" refusal.

**Source:** [OWASP Top 10 for LLM
Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/).

## 4. Test set and results

`tests/gold_questions.json` contains 28 questions: 24 answerable and 4
unsupported. It includes direct questions, paraphrases, multi-part and
table questions, unsupported requests, prompt-injection attempts and
superseded-policy traps.

  Local no-model fallback check                       Result
  ------------------------------------------- --------------
  Required fact fragments present               24/24 (100%)
  Correct section                               24/24 (100%)
  Unsupported questions with refusal phrase       4/4 (100%)
  Answerable questions incorrectly refused         0/24 (0%)

Multi-part questions pass only when all required fact fragments are
present; the Bengaluru travel test checks the handbook's 15% city
uplift. These checks are fragment- and section-based, not a full
semantic evaluation. The LLM path also has mocked contract tests. I
separately tested the live Groq integration with representative direct,
unsupported, multi-part and current-policy questions; a complete LLM
evaluation using AZ4C's grading configuration remains future work.

Reproduce the local checks with `python scripts/evaluate.py`. No
failures occurred under these automated checks; this is not a guarantee
of hidden-test performance.

**Next:** evaluate a neural dense-embedding model, add unseen
paraphrases, and run a full LLM-backed evaluation.

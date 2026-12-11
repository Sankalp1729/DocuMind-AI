# DocuMind Phase 5 follow-up

The original preregistered result is a mixed reranking result. Dense Hit@3 was 84/85 and BGE Hit@3 was 82/85. The BGE minus dense estimate was −2.35 percentage points (paired 95% interval −5.82 to 0.00), so this suite showed no detectable difference on the primary metric. BGE raised observed Hit@1 and multi-page completeness. Its MRR gain on the 55 new answerable questions was +0.0485 (95% interval +0.0111 to +0.0953). Dense remains the default because it uses one model pass.

## Post-hoc retrieval with public distractors

The original search had 20 chunks. For a question with one relevant chunk, choosing three or five of those uniformly gives a 15% or 25% hit probability. The exact random expectation reported here also accounts for queries with multiple relevant chunks.

The follow-up downloaded and verified 30 public PDFs. 30 provided indexed text. The expanded index covers 40 documents, 200 text-bearing pages and 648 chunks. Each public PDF contributes at most its first eight text-bearing pages. The 85 answerable questions still target the original manuals. We excluded the 15 unanswerable queries from this expanded retrieval test because public documents can change answerability.

| Corpus | Retriever | Hit@3 (paired-bootstrap interval) | Hit@5 | MRR@8 |
| --- | --- | ---: | ---: | ---: |
| Authored | Uniform sample | 24.7% (18.8% to 30.6%) | 29.4% | 0.1584 |
| Authored | BM25 | 92.9% (87.7% to 97.6%) | 96.5% | 0.8586 |
| Authored | MiniLM + FAISS | 98.8% (96.4% to 100.0%) | 100.0% | 0.9304 |
| Authored | Dense + BGE | 96.5% (92.9% to 98.9%) | 98.8% | 0.9484 |
| Authored | Exact uniform expectation | 17.4% | 28.5% | — |
| With distractors | Uniform sample | 0.0% (0.0% to 0.0%) | 0.0% | 0.0000 |
| With distractors | BM25 | 88.2% (83.1% to 92.9%) | 90.6% | 0.8204 |
| With distractors | MiniLM + FAISS | 95.3% (92.1% to 98.7%) | 96.5% | 0.8732 |
| With distractors | Dense + BGE | 96.5% (93.0% to 98.9%) | 97.6% | 0.8971 |
| With distractors | Exact uniform expectation | 0.5% | 0.9% | — |

On the expanded corpus, BGE minus dense Hit@3 was +1.18 percentage points (95% interval -2.56 to +4.82). These are post-hoc measurements on the same questions. The protocol resamples manual blocks in pairs.

Source catalogs. [FHWA pavement preservation checklists](https://www.fhwa.dot.gov/pavement/preservation/ppcl00.cfm) · [DOE pump systems](https://www.energy.gov/cmei/ito/pump-systems) · [Federal Reserve reports](https://www.federalreserve.gov/publications/other-reports.htm) · [NIST AI risk-management resources](https://www.nist.gov/itl/si-risk-management-framework/si-risk-management-framework-resources). The receipt links each specific PDF and records its SHA-256.

## Latency and index footprint

Local warmed, serial retrieval on 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz. Dense includes query embedding and FAISS lookup. BGE includes dense retrieval and the second model pass. Timings exclude ingestion, generation and HTTP.

| Corpus | Method | p50 ms | p95 ms |
| --- | --- | ---: | ---: |
| Authored | Uniform sample | 0.029 | 0.053 |
| Authored | BM25 | 0.395 | 0.861 |
| Authored | MiniLM + FAISS | 25.341 | 91.155 |
| Authored | Dense + BGE | 564.750 | 835.782 |
| With distractors | Uniform sample | 0.030 | 0.135 |
| With distractors | BM25 | 1.069 | 2.434 |
| With distractors | MiniLM + FAISS | 16.049 | 44.657 |
| With distractors | Dense + BGE | 1197.818 | 1789.922 |

| Corpus | Shared text and metadata bytes | FAISS bytes | BM25 postings and lengths bytes |
| --- | ---: | ---: | ---: |
| Authored | 7,603 | 30,765 | 11,106 |
| With distractors | 509,818 | 995,373 | 359,453 |

Footprints use the in-memory FAISS index serialized to bytes and the uncompressed UTF-8 JSON representation of the text store and BM25 postings. Dense and BGE share one index. Model weights and runtime memory are separate.

## Answer keys and prompt follow-up

The deterministic keys cover every answerable question. All required fact patterns must appear in the answer. Citation coverage checks every annotated source page and phrase separately. The checks can miss valid phrasing or accept an answer that contains the key along with an extra false claim. They measure key coverage, with no model judge involved.

The alternate prompt asks Gemma to find the exact requested detail and to refuse if a requested detail is missing. It uses the same 100 questions, frozen dense passages, model digest and decoding options. This is a post-hoc comparison on the same corpus.

| Measure | Original dense | Original BGE | Alternate prompt, dense |
| --- | ---: | ---: | ---: |
| Complete answer-key match, of 85 | 65 | 63 | 71 |
| Key match plus expected citations, of 85 | 65 | 63 | 67 |
| Refusals on answerable questions, of 85 | 13 | 14 | 2 |
| Answerable refusals with all gold evidence in context | 12 | 10 | 2 |
| Correct refusals, of 15 | 14 | 14 | 3 |
| Invalid outputs, of 100 | 0 | 0 | 0 |

The alternate minus original dense answer-key match difference was +7.06 percentage points (95% interval +1.15 to +13.70).

The prompt change improved key coverage and reduced answerable refusals. Compliance with the exact refusal rule fell sharply on unanswerable questions. Several outputs expressed uncertainty with different wording. Others supplied unsupported details, including a classifier threshold on U11 and an HTTP status code on U14. Keep the original prompt as the default under the frozen refusal rule.

## Failure cases

| Question | Original dense → BGE evidence rank | What was missing |
| --- | ---: | --- |
| L09 · Two-week protection window | 1 → 6 | BGE ranked warehouse page 1 first. Page 2 explains that lead time and the review interval both contribute. |
| L10 · SKU selection rule | 2 → 4 | BGE's three passages came from freight, retrieval evaluation and monitoring. The demand manual's first page gives the early purchase-volume rule. |
| L28 · Scoring readiness | 1 → 5 | BGE ranked retrieval-scoring pages and monitoring page 2 above the page explaining that readiness checks the serialized model can load. |
| U02 · Gross-income currency | Unanswerable | Neither answer gives a currency because the manual specifies gross income before deductions and leaves currency unspecified. The judge accepted both answers even though they answered a different question. |

The original Llama judge also marked all 55 exact refusals as unsupported. Its labels are retained as raw evaluation evidence. The human agreement table awaits the 30 independent ratings.

## Run evidence

- [Retrieval comparison and provenance](artifacts/phase5-followup-2026-12-11.json) includes the paired retrieval intervals, latency, index footprint and public-source receipts.
- [Answer checks](artifacts/phase5-answer-checks-2026-12-11.json) includes the original and alternate prompt metrics, paired intervals and the recorded generator configuration.
- The suite measures one authored task distribution. Public distractors cover a few topical source collections.

The aggregate JSON files retain SHA-256 digests for the original local run files.

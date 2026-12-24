# How results of several searches are put together

A retrieval score describes one query and one ranking stage. It is not a
probability, and scores of two searches cannot be compared.

`HybridRetrievalEngine.query` returns a single channel's raw score when only
one channel has results, weighted RRF when several channels contribute, and
reranker outputs when reranking runs. Recency may adjust these values. MMR
selects evidence by its own normalized objective and keeps the returned scores.

## The rule

Most questions need one search. A comparison, or a question with several
parts, gets one search per part. Gatherer records
`EvidenceChunk.retrieval_rank`, the one-based position in each engine response
after all ranking and MMR stages, and leaves `score` unchanged. Putting the
passages of several searches together does not turn them into one ranked list.

`aggregate_evidence` removes repeats by chunk ID and keeps the observation with
the lowest rank. Equal ranks keep the first observation. It sorts by that best
rank; ties between IDs follow the order in which the IDs first appeared.
Finding a passage twice does not add votes. Empty snippets are excluded.
Passages without a rank (RAPTOR and graph) follow the ranked ones in the order
they arrived.

This is an order, not a measure of relevance. Rank one of a short targeted
list counts as much as rank one of a broad list, and a rank-one hit of a weak
query can tie with a hit of a useful one.

Afterwards, verified sources are put before the rest, and `pack_evidence`
fills the evidence budget (`target_tokens`) with whole passages in that order.
A passage that does not fit is left out and listed in the `evidence` step of
the trace. No rank reserves room for RAPTOR or graph passages, so they can be
left out.

## Looking again

There is no loop that searches until a score is reached. A second step runs
only when the passages do not contain an exact name, number or quoted phrase
from the question, or when they contain less of the question's own words than
`coverage_target`. It looks near the passages already found, asks no model, and
is recorded as `second_step` with the reason. The words of the question are
compared with the text of the passages; retrieval scores play no part in it.

## Limits

This does not calibrate retrieval. The optional abstention rule
(`abstain_when_unverified`) still compares the average raw score with a fixed
threshold. The tests in `api/tests/core/test_iterative_score_contract.py`
check that the order is kept when scores are scaled or shifted. They do not
measure retrieval quality.

Earlier versions had an iterative search that stopped on a novelty fraction
(`compute_marginal_gain`). It has been removed. The measurements made for it are
in the git history of this file.

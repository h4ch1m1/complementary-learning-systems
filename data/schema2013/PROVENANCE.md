# Materials and unresolved source differences

Source: McClelland (2013), DOI 10.1037/a0033812; author-hosted Online First PDF, 22 PDF pages including cover. Printed page numbers are PDF page minus one. The public PDPTool package is a supporting implementation source, not the author's recovered 2013 experiment archive.

## Exact source copies

`source_pdptool/` contains unchanged members from the locally held public PDPTool archive. `source_manifest.json` records SHA256 of the archive and each member. `base_patterns.json` is a lossless semantic decoding of its 32 patterns, 8 item inputs, 4 relation inputs, and 36 attributes. Input order follows `ItemNames` (sunfish before salmon); this is only a label ordering, and does not change the knowledge structure.

The article's Figure 2 shows `tall` and its diagram omits some attributes in the public matrix; the matrix has `leaves` and `branch` but not `tall`. The figure and its schematic output list also do not furnish an unambiguous complete 36-column replacement matrix. We use the exact available 36-output matrix and flag this material uncertainty. We do NOT invent extra target columns or silently alter facts to match curves.

The public `semnet.net` initializes the hidden bias to zero. The article explicitly initializes representation and hidden biases uniformly in [-.45,.45]. The reconstruction follows the article for both biases, not that default configuration. `semnet.m` confirms a .1 learning rate, no momentum and 0/1 targets. `bp_run.m` confirms sigmoid derivatives, online updates and masking of unspecified targets.

## Metric definitions

- Figure 3 main metric: mean across tested patterns of SUM of absolute error at fish, bird, fly, swim (PDF p.7 prose). Full per-output mean and relation-relevant two-output mean are retained as explicit normalization diagnostics. They never replace the primary metric. The displayed paper curves may use a different aggregation: this cannot be resolved without the original measurement script.
- Figure 6/7: average squared parameter change, as stated in the method and axis. The Figure 6 caption says SUM instead. Both sum, count and mean are exported. Incoming representation counts all 11 item rows plus representation bias (96 parameters); hidden counts 195; output counts 576 including 36 fixed biases with zero changes. A 540-parameter output-only alternative is also saved.
- EI: L1 endpoint change / cumulative L1 per-presentation changes, over connections incoming to representation. The earlier planning document's suggestion of an all-network EI is corrected by the exact p.12 text. Both inclusion/exclusion of the representation bias are exported. Reported .93 and .27 are rounded reference values, not fit targets.
- Simulation 2 error: one designated positive critical output per new pattern. Old pattern error is the maximum absolute error over tree, flower, bird, fish, swim, fly, sing, then averaged. Do not substitute Figure 3's metric.
- Frozen analysis: only one new input row learns, including freezing the shared representation bias. Score only specified targets. The text's "closer to correct" criterion means a 0.5 decision boundary, not zero numerical error.
- Figure 9: L1 difference of weights at adjacent epoch endpoints; exclude conscience biases. Probe learning is off. A fixed first row/column is the primary probe; average and best-probe activations are also saved because the figure annotations and caption differ.

## Competitive-learning discrepancy

The printed model initializes each incoming vector to sum to 1 and updates it toward `x/n`, with n=5. Its sum consequently stays 1. With five presentations per epoch, epsilon=.1, winner activity <=1, and L1 distance between probability vectors <=2, the epoch endpoint L1 change is bounded by `5*.1*2=1`. The second Figure 9 peak is approximately 1.43, above this bound. Thus these literal equations cannot produce all plotted values, independently of random seed or plotting conventions.

The public `cl_run.m` instead uses an unnormalized `x` target. We therefore additionally run `pdptool` as a clearly labeled diagnostic: this source-supported target convention with the paper's hedged softmax, conscience and parameters. Its incoming weight sum can approach 5. It is NOT certified as the author's actual unpublished modified program, even if it resembles Figure 9. No gain/learning-rate fitting is performed.

The text specifies a common bias increment per epoch but not whether it occurs before or after its five trials. Both timings are run with identical random initialization and orders. `start` is the primary literal convention, `end` is an explicitly reported sensitivity result.

## Reference figures and reproducibility limits

`reference_figures/` holds the original embedded raster images extracted from the user's local PDF for comparison. `paper_reference.json` contains approximate manual visual readings, with stated reading uncertainty, separate from rounded numeric values explicitly reported in prose. These are not the original underlying data. They are used only for comparison after training; the trainer does not import them.

Original random seeds, exact modified simulation scripts, target-mask scope across new-name outputs, and the 2013-specific 36-column training file have not been recovered. All new-item name outputs are masked in this reconstruction. Seed 0 was designated for individual illustrations before training; seeds 0..31 are all reported, without favorable seed selection. Four inner repetitions of Simulation 2 do not count as four independently pretrained networks. Cross-seed standard deviations are separate from the original figure's error bars.

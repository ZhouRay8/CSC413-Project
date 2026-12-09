# Course-code training reference

This local reference uses the team's processed matches and the sources below.
The source comments mark direct excerpts, adaptations and AI-written code used
to connect the sources to this tennis experiment.

| Source | Code used | Project changes |
| --- | --- | --- |
| [Team dataset](../src/dataset.py) and [feature generator](../src/features.py) | Imports `TennisMatchDataset`, `build_draw_vocab`, and `collate_matches`. Uses the existing processed splits and prematch priors. | Project code materializes the splits once and retains match metadata for evaluation. |
| [PyTorch LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html), [ModuleDict](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleDict.html) and [pad](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.pad.html) | Native batch-first recurrent layer and time-axis padding. | Registers the layer under the existing `recurrent.rnn` checkpoint path. The first point is left at the frozen baseline. |
| D2L v1.0.3 [Accumulator](https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L2911-L2924), [evaluate_loss](https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L2996-L3005) and [Trainer.fit_epoch](https://github.com/d2l-ai/d2l-en/blob/v1.0.3/d2l/torch.py#L274-L292) | The three used accumulator methods come from D2L. The epoch uses its loss-sum/weight reduction and training/validation structure. | Uses dictionary batches, excludes points outside the team mask, and counts only retained points. |
| Supplied `quiz_w10_interpretability_rnns_completed.ipynb`, Q3b, code cell beginning with `VOCAB` | Adam update sequence. | Applies the tennis loss and clips gradients following the D2L trainer. |
| Supplied `quiz_w09_generalization_completed.ipynb`, Q1, cells defining `early_stopping_epoch` and `train` | The selected-epoch logic is reused with the exercise comment removed. The fit loop follows the lab's validation-error history. | Project code adds patience and stores the best state dict. |
| [CSC413 GAN exercise 1(b)](https://utm-csc413.github.io/2026F-website/optional_exercises/w11/exercises_w11.html#cb1-4) | The BCE-with-logits loss declaration is verbatim. | The caller selects the valid points. |
| [PyTorch functional losses](https://docs.pytorch.org/docs/stable/nn.functional.html#loss-functions) | Library calls compute pointwise log loss and Brier score in float64. | The existing sigmoid transform is retained because an equivalent formula can round differently at a calibration cutoff. |
| [PyTorch index_add_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html) | Native count, probability-sum, and positive-label-sum aggregation for ECE. | Keeps ten left-closed bins, puts 1 in the last bin, and emits the existing reliability fields. |
| [NumPy Generator.integers](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.integers.html) and [quantile](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html) | Native match-index draws and percentile intervals. | Shares each draw across both model comparisons and discards replicates with no valid points. |
| [PyTorch inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html) and [pandas groupby](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.groupby.html) | Runs evaluation without gradient tracking and aggregates the constant baseline by tour. | Uses valid training points for the constant baseline and exports the same test point rows. |

[Third-party license notices](THIRD_PARTY_NOTICES.md) cover the D2L excerpts.
Runtime dependencies are PyTorch, NumPy, pandas and a parquet engine.

The baseline feature bundles, frozen count MLP and server-specific residual
are project code. The team dataset already supplies the previous point. The
LSTM skips the initial zero sentinel so the first prediction equals the
baseline. The command line and result exports combine the team data and these
experiment-specific outputs.

## Local inputs

See [local data preparation](../README.md#local-data-preparation) for dependencies
and the required files. The code reads the prepared splits from `data/processed/`.

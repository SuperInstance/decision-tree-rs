# Changelog

## [0.1.1]

### Fixed
- Random forests with feature bagging trained on a column subset but predicted with the full sample.
- Reduced error pruning scored every node on the whole validation set.
- `cost_complexity_alpha` always returned 0 or less; leaf errors in `cost_complexity_prune` were not weighted by sample count.
- `max_depth` and `min_samples_split` were ignored.
- Unseen values followed a random child. They now get the majority class.
- Empty data, uneven samples and `k < 2` folds no longer panic. `cross_validate` and `oob_error` return NaN when there is nothing to measure.

### Added
- `DecisionTree::try_build` and `BuildError`.

### Changed
- Licence is MIT.
## [0.1.0] - 2026-06-08
### Added
- Initial release

# decision-tree-rs

Decision tree implementation: ID3 algorithm, information gain, Gini impurity, pruning, and prediction.

## Features

- **Tree**: ID3-style multiway trees, split by information gain or Gini impurity
- **Gain**: Shannon entropy and information gain computation
- **Gini**: Gini impurity and Gini gain
- **Prune**: Reduced error pruning and cost-complexity pruning
- **Random forest**: Bagging with a random feature subset per tree, depth and split-size limits
- **Predict**: Batch prediction, confusion matrix, cross-validation, F1 score

Pure Rust, no external dependencies.

## Install

```toml
[dependencies]
decision-tree-rs = "0.1.1"
```

## Usage

```rust
use decision_tree_rs::{DecisionTree, tree::{Sample, SplitCriterion}};

let data = vec![
    Sample::new(vec!["sunny".into()], "no".into()),
    Sample::new(vec!["overcast".into()], "yes".into()),
];
let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
```

## Limits

- A tree keeps one label and a count per leaf. Cost-complexity pruning treats each leaf as pure, and an unseen value gets the class with most samples by leaf label.
- A forest picks its feature subset once per tree, not at every split.

## Version history

| Version | Released | Changes |
|---|---|---|
| 0.1.1 | see crates.io | Feature bagging and pruning fixed. No panics on bad data. MIT licence. |
| 0.1.0 | see crates.io | First release. |

License: MIT

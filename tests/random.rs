//! The tree against slow, direct definitions on small random data.
use decision_tree_rs::gain::information_gain;
use decision_tree_rs::gini::gini_gain;
use decision_tree_rs::prune::reduced_error_prune;
use decision_tree_rs::random_forest::{RandomForest, RandomForestConfig};
use decision_tree_rs::tree::{Sample, SplitCriterion, TreeNode};
use decision_tree_rs::DecisionTree;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
    fn data(&mut self, rows: usize, columns: usize) -> Vec<Sample> {
        (0..rows)
            .map(|_| {
                let f = (0..columns).map(|_| self.below(3).to_string()).collect();
                Sample::new(f, self.below(3).to_string())
            })
            .collect()
    }
}

/// Entropy or Gini impurity, straight from the definition.
fn impurity(data: &[&Sample], gini: bool) -> f64 {
    let shares = ["0", "1", "2"]
        .map(|c| data.iter().filter(|s| s.label == c).count() as f64 / data.len() as f64);
    if gini {
        1.0 - shares.iter().map(|p| p * p).sum::<f64>()
    } else {
        -shares
            .iter()
            .filter(|&&p| p > 0.0)
            .map(|p| p * p.log2())
            .sum::<f64>()
    }
}

#[test]
fn gains_match_the_definition() {
    let mut r = Rng(21);
    for _ in 0..300 {
        let n = 1 + r.below(12) as usize;
        let data = r.data(n, 1);
        for gini in [false, true] {
            let all: Vec<&Sample> = data.iter().collect();
            let mut want = impurity(&all, gini);
            for value in ["0", "1", "2"] {
                let part: Vec<&Sample> = all
                    .iter()
                    .copied()
                    .filter(|s| s.features[0] == value)
                    .collect();
                if !part.is_empty() {
                    want -= part.len() as f64 / n as f64 * impurity(&part, gini);
                }
            }
            let got = if gini {
                gini_gain(&data, 0)
            } else {
                information_gain(&data, 0)
            };
            assert!((got - want).abs() < 1e-12);
        }
    }
}

/// Every split is on the column whose value the children are keyed by.
fn check(node: &TreeNode, data: &[&Sample]) {
    match node {
        TreeNode::Leaf { samples, .. } => assert_eq!(*samples, data.len()),
        TreeNode::Internal {
            feature_index,
            children,
            ..
        } => {
            let mut seen = 0;
            for (value, child) in children {
                let part: Vec<&Sample> = data
                    .iter()
                    .copied()
                    .filter(|s| &s.features[*feature_index] == value)
                    .collect();
                assert!(!part.is_empty());
                seen += part.len();
                check(child, &part);
            }
            assert_eq!(seen, data.len());
        }
    }
}

#[test]
fn trees_partition_their_data_and_keep_limits() {
    let mut r = Rng(22);
    for _ in 0..200 {
        let n = 1 + r.below(20) as usize;
        let data = r.data(n, 3);
        for criterion in [SplitCriterion::Gini, SplitCriterion::InformationGain] {
            let tree = DecisionTree::build(&data, criterion);
            check(&tree.root, &data.iter().collect::<Vec<_>>());
        }
        let config = RandomForestConfig {
            n_trees: 3,
            max_depth: 2,
            ..Default::default()
        };
        for tree in RandomForest::build(&data, &config).trees {
            assert!(tree.depth() <= 2);
        }
    }
}

#[test]
fn pruning_never_lowers_validation_accuracy() {
    let mut r = Rng(23);
    for _ in 0..500 {
        let train = r.data(20, 3);
        let n = 1 + r.below(12) as usize;
        let validation = r.data(n, 3);
        let tree = DecisionTree::build(&train, SplitCriterion::Gini);
        let pruned = reduced_error_prune(&tree, &validation);
        let right = |t: &DecisionTree| {
            validation
                .iter()
                .filter(|s| t.predict(s) == s.label)
                .count()
        };
        assert!(right(&pruned) >= right(&tree));
    }
}

#[test]
fn bad_data_is_an_error() {
    use decision_tree_rs::tree::BuildError;
    let uneven = [
        Sample::new(vec!["a".into()], "x".into()),
        Sample::new(vec![], "y".into()),
    ];
    let criterion = SplitCriterion::Gini;
    assert_eq!(
        DecisionTree::try_build(&uneven, criterion),
        Err(BuildError::UnevenFeatures)
    );
    assert_eq!(
        DecisionTree::try_build(&[], criterion),
        Err(BuildError::Empty)
    );
    let forest = RandomForest::build(&[], &RandomForestConfig::default());
    assert_eq!(forest.n_trees(), 0);
}

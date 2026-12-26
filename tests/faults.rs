use decision_tree_rs::predict::cross_validate;
use decision_tree_rs::prune::{cost_complexity_alpha, reduced_error_prune};
use decision_tree_rs::random_forest::{RandomForest, RandomForestConfig};
use decision_tree_rs::tree::{Sample, SplitCriterion, TreeNode};
use decision_tree_rs::DecisionTree;

fn s(f: &[&str], label: &str) -> Sample {
    Sample::new(f.iter().map(|v| v.to_string()).collect(), label.into())
}

/// Ten columns; only column 8 says anything.
fn column_eight() -> Vec<Sample> {
    (0..64)
        .map(|i| {
            let mut f = vec!["k"; 10];
            f[8] = if i % 2 == 0 { "a" } else { "b" };
            s(&f, f[8])
        })
        .collect()
}

fn leaf(label: &str, samples: usize) -> TreeNode {
    TreeNode::Leaf {
        label: label.into(),
        samples,
    }
}

fn split(i: usize, children: Vec<(&str, TreeNode)>) -> TreeNode {
    TreeNode::Internal {
        feature_index: i,
        feature_name: None,
        children: children.into_iter().map(|(v, c)| (v.into(), c)).collect(),
    }
}

#[test]
fn bagged_trees_use_the_right_columns() {
    let config = RandomForestConfig {
        n_trees: 60,
        ..Default::default()
    };
    let forest = RandomForest::build(&column_eight(), &config);
    assert_eq!(forest.accuracy(&column_eight()), 1.0);
    assert_eq!(forest.feature_importance(10)[8], 1.0);
}

#[test]
fn pruning_scores_a_node_on_the_samples_that_reach_it() {
    let tree = DecisionTree {
        root: split(
            0,
            vec![
                (
                    "l",
                    split(1, vec![("0", leaf("x", 5)), ("1", leaf("y", 5))]),
                ),
                ("r", leaf("x", 20)),
            ],
        ),
        feature_names: vec![],
    };
    let validation = [
        s(&["l", "0"], "x"),
        s(&["l", "1"], "y"),
        s(&["r", "1"], "x"),
        s(&["r", "1"], "x"),
        s(&["r", "1"], "x"),
        s(&["r", "1"], "x"),
    ];
    let pruned = reduced_error_prune(&tree, &validation);
    assert!(validation.iter().all(|v| pruned.predict(v) == v.label));
}

#[test]
fn alpha_is_computed() {
    let node = split(0, vec![("a", leaf("x", 6)), ("b", leaf("y", 4))]);
    assert!((cost_complexity_alpha(&node, 10) - 0.4).abs() < 1e-12);
}

#[test]
fn empty_data_does_not_panic() {
    let tree = DecisionTree::build(&[], SplitCriterion::Gini);
    assert_eq!(tree.num_leaves(), 1);
}

#[test]
fn unseen_value_gets_the_majority_class() {
    let data = [s(&["a"], "x"), s(&["b"], "y"), s(&["b"], "y")];
    for _ in 0..30 {
        let tree = DecisionTree::build(&data, SplitCriterion::Gini);
        assert_eq!(tree.predict(&s(&["new"], "")), "y");
    }
}

#[test]
fn zero_folds_is_not_a_panic() {
    assert!(cross_validate(&column_eight(), 0, SplitCriterion::Gini).is_nan());
}

#[test]
fn depth_limit_is_honoured() {
    let data = [
        s(&["0", "0"], "a"),
        s(&["0", "1"], "b"),
        s(&["1", "0"], "c"),
        s(&["1", "1"], "d"),
    ];
    let config = RandomForestConfig {
        max_depth: 1,
        feature_bagging: false,
        ..Default::default()
    };
    let forest = RandomForest::build(&data, &config);
    assert!(forest.trees.iter().all(|t| t.depth() <= 1));
}

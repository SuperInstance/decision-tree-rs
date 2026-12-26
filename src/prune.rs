//! Reduced error pruning for decision trees.

use crate::tree::{node_majority, predict_node, route, DecisionTree, Sample, TreeNode};

/// Prune a decision tree using reduced error pruning.
///
/// Removes subtrees that do not improve accuracy on the validation set.
/// Returns a new pruned tree.
pub fn reduced_error_prune(tree: &DecisionTree, validation: &[Sample]) -> DecisionTree {
    let mut root = tree.root.clone();
    if !validation.is_empty() {
        prune_node(&mut root, &validation.iter().collect::<Vec<_>>());
    }
    DecisionTree {
        root,
        feature_names: tree.feature_names.clone(),
    }
}

/// Prune bottom-up, scoring each node on the validation samples that reach it.
fn prune_node(node: &mut TreeNode, reaching: &[&Sample]) {
    let routes: Vec<Option<usize>> = reaching.iter().map(|s| route(node, s)).collect();
    let TreeNode::Internal { children, .. } = node else {
        return;
    };
    for (i, (_, child)) in children.iter_mut().enumerate() {
        let subset: Vec<&Sample> = reaching
            .iter()
            .zip(&routes)
            .filter(|(_, r)| **r == Some(i))
            .map(|(s, _)| *s)
            .collect();
        prune_node(child, &subset);
    }

    let current_correct = reaching
        .iter()
        .filter(|s| predict_node(node, s) == s.label)
        .count();
    let majority = node_majority(node);
    let pruned_correct = reaching.iter().filter(|s| s.label == majority).count();

    // Prune if it doesn't hurt accuracy
    if pruned_correct >= current_correct {
        let samples = count_samples(node);
        *node = TreeNode::Leaf {
            label: majority,
            samples,
        };
    }
}

fn count_samples(node: &TreeNode) -> usize {
    match node {
        TreeNode::Leaf { samples, .. } => *samples,
        TreeNode::Internal { children, .. } => children.iter().map(|(_, c)| count_samples(c)).sum(),
    }
}

/// Cost-complexity value of collapsing `node` into one leaf, as a share of
/// `total_samples` per leaf removed. Infinite for a leaf. See
/// [`crate::pruning`] for what a tree can and cannot tell about its errors.
pub fn cost_complexity_alpha(node: &TreeNode, total_samples: usize) -> f64 {
    crate::pruning::effective_alpha(node, total_samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tree::{DecisionTree, Sample, SplitCriterion};

    fn make_data() -> (Vec<Sample>, Vec<Sample>) {
        let train = vec![
            Sample::new(vec!["a".into(), "x".into()], "pos".into()),
            Sample::new(vec!["a".into(), "y".into()], "pos".into()),
            Sample::new(vec!["b".into(), "x".into()], "neg".into()),
            Sample::new(vec!["b".into(), "y".into()], "neg".into()),
            Sample::new(vec!["c".into(), "x".into()], "pos".into()),
        ];
        let val = vec![
            Sample::new(vec!["a".into(), "x".into()], "pos".into()),
            Sample::new(vec!["b".into(), "y".into()], "neg".into()),
        ];
        (train, val)
    }

    #[test]
    fn test_prune_no_change() {
        let (train, val) = make_data();
        let tree = DecisionTree::build(&train, SplitCriterion::InformationGain);
        let pruned = reduced_error_prune(&tree, &val);
        // Should still work for correct predictions
        for s in &val {
            pruned.predict(s);
        }
    }

    #[test]
    fn test_prune_reduces_leaves() {
        let (train, val) = make_data();
        let tree = DecisionTree::build(&train, SplitCriterion::Gini);
        let pruned = reduced_error_prune(&tree, &val);
        assert!(pruned.num_leaves() <= tree.num_leaves());
    }

    #[test]
    fn test_prune_pure_tree() {
        let train = vec![
            Sample::new(vec!["a".into()], "x".into()),
            Sample::new(vec!["b".into()], "y".into()),
        ];
        let val = train.clone();
        let tree = DecisionTree::build(&train, SplitCriterion::InformationGain);
        let pruned = reduced_error_prune(&tree, &val);
        assert_eq!(
            pruned.predict(&Sample::new(vec!["a".into()], "".into())),
            "x"
        );
    }

    #[test]
    fn test_collect_leaf_labels() {
        let node = TreeNode::Leaf {
            label: "a".into(),
            samples: 5,
        };
        assert_eq!(node_majority(&node), "a");
    }

    #[test]
    fn test_count_samples() {
        let node = TreeNode::Leaf {
            label: "x".into(),
            samples: 10,
        };
        assert_eq!(count_samples(&node), 10);
    }
}

//! Core decision tree data structure and ID3/CART building algorithms.

use crate::gain::information_gain;
use crate::gini::gini_gain;
use std::collections::BTreeMap;

/// A feature value (currently only discrete/categorical represented as strings).
pub type FeatureValue = String;

/// A class label.
pub type Label = String;

/// A single data sample: a vector of feature values.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// Feature values, one per feature.
    pub features: Vec<FeatureValue>,
    /// The class label.
    pub label: Label,
}

impl Sample {
    /// Create a new sample.
    pub fn new(features: Vec<FeatureValue>, label: Label) -> Self {
        Self { features, label }
    }
}

/// Why a tree could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuildError {
    /// There are no samples.
    Empty,
    /// Samples have different numbers of features.
    UnevenFeatures,
}

impl std::fmt::Display for BuildError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Empty => "there are no samples",
            Self::UnevenFeatures => "samples have different numbers of features",
        })
    }
}

impl std::error::Error for BuildError {}

/// A decision tree node.
#[derive(Debug, Clone, PartialEq)]
pub enum TreeNode {
    /// Internal node: split on a feature.
    Internal {
        /// Index of the feature to split on.
        feature_index: usize,
        /// Feature name (optional, for display).
        feature_name: Option<String>,
        /// Children: maps feature value to child node.
        children: Vec<(FeatureValue, TreeNode)>,
    },
    /// Leaf node: predicts a class.
    Leaf {
        /// The predicted class label.
        label: Label,
        /// Number of samples at this leaf.
        samples: usize,
    },
}

/// A decision tree for classification.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionTree {
    /// The root node.
    pub root: TreeNode,
    /// Feature names (optional).
    pub feature_names: Vec<String>,
}

/// Split criterion for building the tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitCriterion {
    /// Use information gain (ID3).
    InformationGain,
    /// Use Gini impurity reduction (CART).
    Gini,
}

impl DecisionTree {
    /// Build a tree. Data that [`DecisionTree::try_build`] rejects gives a
    /// single leaf labelled "unknown" with no samples.
    pub fn build(samples: &[Sample], criterion: SplitCriterion) -> Self {
        Self::try_build(samples, criterion).unwrap_or_else(|_| DecisionTree {
            root: TreeNode::Leaf {
                label: "unknown".to_string(),
                samples: 0,
            },
            feature_names: vec![],
        })
    }

    /// Build a tree, or say why the data cannot be used.
    pub fn try_build(samples: &[Sample], criterion: SplitCriterion) -> Result<Self, BuildError> {
        let first = samples.first().ok_or(BuildError::Empty)?;
        let width = first.features.len();
        if samples.iter().any(|s| s.features.len() != width) {
            return Err(BuildError::UnevenFeatures);
        }
        let features: Vec<usize> = (0..width).collect();
        Ok(DecisionTree {
            root: grow(samples, &features, criterion, Limits::default(), 0),
            feature_names: vec![],
        })
    }

    /// Build a tree with feature names.
    pub fn build_with_names(
        samples: &[Sample],
        feature_names: Vec<String>,
        criterion: SplitCriterion,
    ) -> Self {
        DecisionTree {
            feature_names,
            ..Self::build(samples, criterion)
        }
    }

    /// Predict the label for a sample.
    pub fn predict(&self, sample: &Sample) -> Label {
        predict_node(&self.root, sample)
    }

    /// Count the number of leaves in the tree.
    pub fn num_leaves(&self) -> usize {
        count_leaves(&self.root)
    }

    /// Compute the depth of the tree.
    pub fn depth(&self) -> usize {
        node_depth(&self.root)
    }

    /// Format the tree as an indented string.
    pub fn display(&self) -> String {
        let mut s = String::new();
        display_node(&self.root, 0, &mut s, &self.feature_names);
        s
    }
}

/// The most frequent label; a tie goes to the lowest one.
fn most_frequent(counts: BTreeMap<&str, usize>) -> Label {
    counts
        .into_iter()
        .rev()
        .max_by_key(|&(_, c)| c)
        .map_or_else(|| "unknown".to_string(), |(l, _)| l.to_string())
}

fn majority_label(samples: &[Sample]) -> Label {
    let mut counts = BTreeMap::new();
    for s in samples {
        *counts.entry(s.label.as_str()).or_insert(0) += 1;
    }
    most_frequent(counts)
}

fn count_labels<'a>(node: &'a TreeNode, counts: &mut BTreeMap<&'a str, usize>) {
    match node {
        TreeNode::Leaf { label, samples } => *counts.entry(label).or_insert(0) += samples,
        TreeNode::Internal { children, .. } => {
            for (_, child) in children {
                count_labels(child, counts);
            }
        }
    }
}

/// The class with most training samples in the leaves under `node`, counting
/// each leaf's samples for its own label.
pub(crate) fn node_majority(node: &TreeNode) -> Label {
    let mut counts = BTreeMap::new();
    count_labels(node, &mut counts);
    most_frequent(counts)
}

/// The child that `sample` goes to, if its value was seen in training.
pub(crate) fn route(node: &TreeNode, sample: &Sample) -> Option<usize> {
    match node {
        TreeNode::Leaf { .. } => None,
        TreeNode::Internal {
            feature_index,
            children,
            ..
        } => {
            let value = sample.features.get(*feature_index)?;
            children.iter().position(|(v, _)| v == value)
        }
    }
}

pub(crate) fn predict_node(node: &TreeNode, sample: &Sample) -> Label {
    match node {
        TreeNode::Leaf { label, .. } => label.clone(),
        TreeNode::Internal { children, .. } => match route(node, sample) {
            Some(i) => predict_node(&children[i].1, sample),
            None => node_majority(node),
        },
    }
}

/// Stopping limits; zero means none.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Limits {
    pub max_depth: usize,
    pub min_samples_split: usize,
}

/// Grow a subtree from non-empty samples, splitting only on `features`.
pub(crate) fn grow(
    samples: &[Sample],
    features: &[usize],
    criterion: SplitCriterion,
    limits: Limits,
    depth: usize,
) -> TreeNode {
    let leaf = || TreeNode::Leaf {
        label: majority_label(samples),
        samples: samples.len(),
    };
    if samples.windows(2).all(|w| w[0].label == w[1].label)
        || (limits.max_depth > 0 && depth >= limits.max_depth)
        || samples.len() < limits.min_samples_split
    {
        return leaf();
    }

    let mut best: Option<(usize, f64)> = None;
    for &i in features {
        let gain = match criterion {
            SplitCriterion::InformationGain => information_gain(samples, i),
            SplitCriterion::Gini => gini_gain(samples, i),
        };
        if gain > best.map_or(1e-10, |b| b.1) {
            best = Some((i, gain));
        }
    }
    let Some((best_idx, _)) = best else {
        return leaf();
    };

    let mut partitions: BTreeMap<&str, Vec<Sample>> = BTreeMap::new();
    for s in samples {
        partitions
            .entry(&s.features[best_idx])
            .or_default()
            .push(s.clone());
    }
    let children = partitions
        .into_iter()
        .map(|(value, subset)| {
            let child = grow(&subset, features, criterion, limits, depth + 1);
            (value.to_string(), child)
        })
        .collect();

    TreeNode::Internal {
        feature_index: best_idx,
        feature_name: None,
        children,
    }
}

fn count_leaves(node: &TreeNode) -> usize {
    match node {
        TreeNode::Leaf { .. } => 1,
        TreeNode::Internal { children, .. } => children.iter().map(|(_, c)| count_leaves(c)).sum(),
    }
}

fn node_depth(node: &TreeNode) -> usize {
    match node {
        TreeNode::Leaf { .. } => 0,
        TreeNode::Internal { children, .. } => {
            1 + children
                .iter()
                .map(|(_, c)| node_depth(c))
                .max()
                .unwrap_or(0)
        }
    }
}

fn display_node(node: &TreeNode, indent: usize, s: &mut String, names: &[String]) {
    let pad = "  ".repeat(indent);
    match node {
        TreeNode::Leaf { label, samples } => {
            s.push_str(&format!("{}→ {} ({} samples)\n", pad, label, samples));
        }
        TreeNode::Internal {
            feature_index,
            children,
            ..
        } => {
            let name = names
                .get(*feature_index)
                .cloned()
                .unwrap_or_else(|| format!("feature_{}", feature_index));
            for (value, child) in children {
                s.push_str(&format!("{}{} = {}?\n", pad, name, value));
                display_node(child, indent + 1, s, names);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dataset() -> Vec<Sample> {
        vec![
            Sample::new(
                vec!["sunny".into(), "hot".into(), "high".into()],
                "no".into(),
            ),
            Sample::new(
                vec!["sunny".into(), "hot".into(), "normal".into()],
                "no".into(),
            ),
            Sample::new(
                vec!["overcast".into(), "hot".into(), "high".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["rainy".into(), "mild".into(), "high".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["rainy".into(), "cool".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["rainy".into(), "cool".into(), "normal".into()],
                "no".into(),
            ),
            Sample::new(
                vec!["overcast".into(), "cool".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["sunny".into(), "mild".into(), "high".into()],
                "no".into(),
            ),
            Sample::new(
                vec!["sunny".into(), "cool".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["rainy".into(), "mild".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["sunny".into(), "mild".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["overcast".into(), "mild".into(), "high".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["overcast".into(), "hot".into(), "normal".into()],
                "yes".into(),
            ),
            Sample::new(
                vec!["rainy".into(), "mild".into(), "high".into()],
                "no".into(),
            ),
        ]
    }

    #[test]
    fn test_build_id3() {
        let data = make_dataset();
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        assert!(tree.num_leaves() > 0);
        assert!(tree.depth() > 0);
    }

    #[test]
    fn test_build_gini() {
        let data = make_dataset();
        let tree = DecisionTree::build(&data, SplitCriterion::Gini);
        assert!(tree.num_leaves() > 0);
    }

    #[test]
    fn test_predict_simple() {
        let data = vec![
            Sample::new(vec!["a".into()], "x".into()),
            Sample::new(vec!["b".into()], "y".into()),
        ];
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        assert_eq!(
            tree.predict(&Sample::new(vec!["a".into()], "x".into())),
            "x"
        );
        assert_eq!(
            tree.predict(&Sample::new(vec!["b".into()], "y".into())),
            "y"
        );
    }

    #[test]
    fn test_pure_dataset() {
        let data = vec![
            Sample::new(vec!["a".into()], "x".into()),
            Sample::new(vec!["b".into()], "x".into()),
        ];
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        assert_eq!(tree.num_leaves(), 1); // All same label → single leaf
    }

    #[test]
    fn test_weather_dataset() {
        let data = make_dataset();
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        // Overcast should always predict yes
        let overcast_sample = Sample::new(
            vec!["overcast".into(), "hot".into(), "high".into()],
            "".into(),
        );
        assert_eq!(tree.predict(&overcast_sample), "yes");
    }

    #[test]
    fn test_with_feature_names() {
        let data = make_dataset();
        let tree = DecisionTree::build_with_names(
            &data,
            vec!["outlook".into(), "temperature".into(), "humidity".into()],
            SplitCriterion::Gini,
        );
        let display = tree.display();
        assert!(
            display.contains("outlook")
                || display.contains("temperature")
                || display.contains("humidity")
        );
    }

    #[test]
    fn test_depth() {
        let data = make_dataset();
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        assert!(tree.depth() >= 1);
        assert!(tree.depth() <= 3); // Weather dataset shouldn't be too deep
    }

    #[test]
    fn test_empty_features() {
        // Single feature, binary split
        let data = vec![
            Sample::new(vec!["yes".into()], "pos".into()),
            Sample::new(vec!["no".into()], "neg".into()),
        ];
        let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
        assert_eq!(
            tree.predict(&Sample::new(vec!["yes".into()], "".into())),
            "pos"
        );
    }
}

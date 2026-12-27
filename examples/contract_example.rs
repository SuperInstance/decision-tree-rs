// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use decision_tree_rs::{tree::{Sample, SplitCriterion}, DecisionTree};
    let data = vec![Sample::new(vec!["sunny".into()], "no".into()),
                    Sample::new(vec!["overcast".into()], "yes".into())];
    let tree = DecisionTree::build(&data, SplitCriterion::InformationGain);
    let _ = tree;
}

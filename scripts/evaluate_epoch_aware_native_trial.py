"""Run the unchanged native evaluation on the epoch-aware final checkpoint."""

import evaluate_native_context_trial as evaluation

if __name__ == "__main__":
    evaluation.TRAINED = evaluation.ROOT / "outputs/training-experiments/native-context-epoch-aware-20261027-v2"
    evaluation.OUT = evaluation.ROOT / "outputs/experiments/trained-native-context-epoch-aware-20261027-v2"
    evaluation.main()

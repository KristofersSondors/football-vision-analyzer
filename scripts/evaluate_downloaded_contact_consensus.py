"""Separate three-observation policy experiment; same trained model and windows."""

import evaluate_contact_output_native as experiment

if __name__ == "__main__":
    experiment.OUT = experiment.ROOT / "outputs/experiments/downloaded-contact-69-consensus-20261027-v1"
    experiment.BEST = experiment.ROOT / "outputs/experiments/contact-output-ranked-20261027-v2/trained_detail_witness"
    experiment.BASELINE_SEAL = experiment.ROOT / "outputs/experiments/native-context-ranking-evidence-20261027.json"
    experiment.HISTORICAL_MOTION_SOURCE = (
        experiment.ROOT / "outputs/experiments/contact-output-native-20261027-v1/source-snapshot/motion_detail.py"
    )
    experiment.OUTPUT_CACHE = experiment.ROOT / "outputs/experiments/downloaded-contact-69-native-inference-20261027-v1"
    experiment.VARIANTS = ("trained_detail_witness",)
    experiment.CONSENSUS = True
    experiment.main()

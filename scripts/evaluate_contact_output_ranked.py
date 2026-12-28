"""Fixed same-object confidence ordering, identical contact-output comparison."""

import evaluate_contact_output_native as experiment

if __name__ == "__main__":
    experiment.OUT = experiment.ROOT / "outputs/experiments/contact-output-ranked-20261027-v2"
    experiment.HISTORICAL_MOTION_SOURCE = (
        experiment.ROOT / "outputs/experiments/contact-output-native-20261027-v1/source-snapshot/motion_detail.py"
    )
    experiment.main()

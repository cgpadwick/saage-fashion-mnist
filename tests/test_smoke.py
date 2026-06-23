"""Smoke tests: verify imports and CLI --help."""
import subprocess
import sys


def test_model_import():
    """model.py must import cleanly."""
    import model
    assert hasattr(model, 'FashionMNISTClassifier')


def test_train_help():
    """train.py --help exits with 0."""
    result = subprocess.run(
        [sys.executable, 'train.py', '--help'],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert '--epochs' in result.stdout


def test_evaluate_help():
    """evaluate.py --help exits with 0."""
    result = subprocess.run(
        [sys.executable, 'evaluate.py', '--help'],
        capture_output=True, text=True
    )
    assert result.returncode == 0
    assert '--checkpoint' in result.stdout
# Contributing to Project Relliq

We welcome contributions to the 4-Modality Synthetic SSA Data Generation Engine. You can contribute new target CAD geometries, sensor noise models, astrometric catalog interfaces, or orbital mechanics propagators.

## Development Setup

1. Fork and clone the repository:
```bash
git clone https://github.com/your-username/project-relliq.git
cd project-relliq
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
.\venv\Scripts\activate
```

3. Install the package in editable mode with development tools:
```bash
pip install -e ".[dev]"
```

## Pull Request Guidelines

1. **Physical Accuracy**: Any change to sensor physics, astrometry, or orbital dynamics must include physical units and mathematical references in docstrings.
2. **Deterministic Output**: Keep procedural generation seeded or reproducible through input configuration.
3. **Validation**: Run the multi-modal dataset validator before opening a pull request:
```bash
python -m relliq.cli generate-dataset --samples 10 --output ./temp_test_dataset
python -m relliq.cli validate-multimodal --dataset ./temp_test_dataset
```
4. **Code Style**: Follow PEP 8 standards and keep docstrings factual and concise.

## Reporting Issues

Open an issue on GitHub describing:
- The expected physical behavior or sensor output.
- The observed behavior or error message.
- Reproduction steps including CLI parameters or random seeds used.

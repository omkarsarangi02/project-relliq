# Project Relliq: Claude Code Instructions

## Build & Test Commands
- Install editable package: `pip install -e .`
- Test CLI help: `relliq --help`
- Run Sensor Info: `relliq info`
- Generate Test Dataset: `relliq generate-dataset --samples 4 --output ./test_dataset`
- Validate Dataset: `relliq validate-multimodal --dataset ./test_dataset`
- Astrometry Test: `relliq astrometry --ra 280.0 --dec -22.0 --mode sidereal --output ./test_astrometry.png`

## Code Conventions
- Python 3.10+ standard typing (`typing.Dict`, `typing.List`, `typing.Tuple`, `typing.Optional`, `typing.Any`).
- Physical parameters defined in `relliq.core.constants`.
- No hardcoded absolute paths: use `pathlib.Path` with relative or configurable output roots.

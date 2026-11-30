# Validation data

The datasets of the scientific validation (section 5 of `docs/dev/refactoring/fable_claude_refactoring.md`), stored
so that no test needs the network. `tests/scientific/datasets.py` returns the `juliet.load` arguments for each one,
as the paper and the documentation write them:

    from scientific.datasets import DATASETS, arguments
    load_kwargs, fit_kwargs = arguments('R5')

- `data/<system>/`: real data, each folder with a README giving the source and the reference paper. Files that the
  documentation links to (`tutorial1/`, `tutorial2/`, `docs/tutorials/`) are copied unchanged and stay where they are.
- `data/sources.json`: URL, retrieval date and checksums of the TESS light curves.
- `data/synthetic/`: datasets with known truth.
- `make_tess_data.py`: downloads the TESS files from MAST (or reads them from a folder) and stores them as text.
- `make_synthetic_data.py`: regenerates the synthetic datasets.

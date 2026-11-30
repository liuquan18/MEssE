"""MEssE: AI models trained online, in memory, inside a running ICON simulation (ComIn plugins).

- common_utils/              the ICON boundary (owned cells, DDP, clock), moving cells between ranks,
                             the nested ML grids and patches, training bookkeeping;
- reconstructor_forecaster/  the RF model: plugin, model, config, tokenizer, forcings, kv memory.

ComIn runs ``plugin.py`` by path, not as a module; it imports the rest as ``messe.*`` from the
editable install (``pip install -e MEssE``).
"""

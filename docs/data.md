# Data preparation

The [dataset manifest](../configs/datasets.json) lists the eleven benchmark graphs, public acquisition pages, vertex and edge counts and recognized input hashes. Download the source under its own terms. The repository contains no network data. Different source editions, vertex orders and line endings can produce different hashes even for equal counts.

## Public benchmarks

Start with a plain text file or a gzip stream ending in `.gz`. Each row begins with two integer endpoints. The reader ignores subsequent columns and accepts comment lines beginning with `#` or `%`. For comma-separated input add `--delimiter ,`. Convert GML, Matrix Market, WebGraph or archive contents to endpoint pairs first. Remove format headers and dimensions. For ego networks, merge circles into one graph using shared vertex IDs and include the ego-to-member edges where the source omits them.

The prepare command treats each edge as undirected, removes loops and duplicates, and assigns zero-based rows to sorted endpoint IDs. Supply a one-column node list with `--nodes` to fix a different row order or retain isolated vertices. It checks both graph counts against the manifest and writes `graph.txt`, `nodes.txt` and `manifest.json` to a new output directory. The three serialization options are `lf`, `crlf` and `tsv`. The [Facebook example](../README.md#3-datasets) uses CRLF and spaces.

The run command expects a simple graph in zero-based row coordinates. It checks the input SHA-256 by default. If a public copy has a different encoding, verify the source, node order and counts independently before opting in with `--allow-unverified-input`. Counts alone do not establish graph identity.

## Private input

Choose the vertex universe independently of the private edges. Use a fixed, unique list of at least three integer IDs, one per line. In the README example this is `public-nodes.txt`. Put two IDs from that list on each line of `private-edges.txt`, with no duplicates or self-loops. Keep the same order and public parameters on neighboring inputs. Do not derive this list with the public preparation command.

Private mode takes its domain size from the supplied list. The dataset argument is a label. Synthetic endpoints are row indices into the public list, beginning with zero. Keep the working directory, seed choices, private inputs and intermediate files under appropriate access controls. Use the export command to copy the final synthetic edge list to a new file outside the run directory.

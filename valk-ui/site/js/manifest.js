// Loads and exposes manifest.json.
//
// Single fetch, cached for the session. Returns the parsed object as-is.
// Schema:
//   {
//     datasets: [
//       { id, name, date, description, links, config_meta, configs,
//         scale_factors, queries }
//     ],
//     default_dataset: "..."
//   }
//
// Naming (post-rename):
//   - "dataset"    : a periodically published snapshot of benchmark results
//                    (was "version").
//   - "config"     : a per-row setup (was "gpu"); represents a configuration
//                    of hardware + software being benchmarked. The set of
//                    configs is the manifest's `configs` array; optional
//                    short labels live under `config_meta[<id>].label`.
//
// Note on the naming collision the rename had to resolve: the manifest used
// to use the key `configs` for a per-id label map AND we needed it for the
// ordered list of config ids that was previously `gpus`. The label map is now
// `config_meta`; the ordered id list owns the `configs` name.

let _cache = null;
let _inflight = null;

const DATA_ROOT = "data";

export function dataRoot() {
  return DATA_ROOT;
}

export async function loadManifest() {
  if (_cache) return _cache;
  if (_inflight) return _inflight;
  _inflight = fetch(`${DATA_ROOT}/manifest.json`)
    .then((r) => {
      if (!r.ok) throw new Error(`manifest.json: ${r.status}`);
      return r.json();
    })
    .then((j) => {
      _cache = j;
      return j;
    })
    .finally(() => {
      _inflight = null;
    });
  return _inflight;
}

export function getDataset(manifest, datasetId) {
  return manifest.datasets.find((d) => d.id === datasetId) ?? null;
}

export function partitionPath(dataset, config, sf, query) {
  return `${DATA_ROOT}/datasets/${dataset}/partitions/${config}/sf${sf}/q${query}`;
}

export function datasetPath(dataset) {
  return `${DATA_ROOT}/datasets/${dataset}`;
}

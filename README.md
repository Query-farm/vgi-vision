<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Image Classification (ImageNet) in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-vision/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-vision/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-vision/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-vision?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/vision/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-vision</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://query.farm) worker that brings **image classification** to
DuckDB/SQL. Point it at a column of image bytes (`BLOB`) — or a file path — and
get **ImageNet-1k** predictions back: a single top label per row, or the top-K
labels with confidence scores, as plain SQL scalar and table functions.
Inference runs out-of-process on **MobileNetV2** via
[ONNX Runtime](https://onnxruntime.ai/) (no PyTorch); the model and labels
download on first use and cache locally. It is built to be
**commercial-marketplace-safe** — deliberately **no** AGPL-licensed
Ultralytics/YOLO — so every dependency is permissively licensed.

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/vision/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'vision' AS vision (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-vision@v0.5.0 vgi-vision-worker'
);

-- Count the classes the model can predict (1000 ImageNet labels).
SELECT count(*) AS n FROM vision.main.image_classes();

-- Count the ImageNet classes the model can predict (1000).
SELECT count(*) AS n_classes FROM vision.main.image_classes();

-- Peek at the first five (idx, label) class rows.
SELECT idx, label
FROM vision.main.image_classes()
WHERE idx < 5
ORDER BY idx;
```

## Documentation

- **[Orchard: Image Classification (ImageNet)](https://query.farm/products/orchard/connectors/vision/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/vision/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make fetch-model   # download + cache the model and labels (one-off)
make test-unit     # unit + integration tests
make test-sql      # DuckDB end-to-end (.test) over a tiny generated PNG
make check         # everything CI runs
```

## License

MIT, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm

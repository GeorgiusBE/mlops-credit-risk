# Dataset versioning with DVC

Git records the small `.dvc` files that identify each snapshot. DVC caches
file contents under `.dvc/cache/` and shares them through the private S3
remote named `s3`. The remote URL and region are in [the project config](../.dvc/config).
The [Terraform bucket](../infrastructure/terraform/dvc.tf) stays available
when EKS and NAT are shut down. It is separate from the MLflow artifact
store and Terraform state.

## Restore a fresh checkout

Allow at least 5 GB free for the current snapshot. When reflinks are
unavailable, the cache and working files each occupy about 2.13 GB.
If checkout runs out of space after downloading, free space and move any
interrupted temporary files outside the tracked directories. Rerun
`make dvc-pull` to reuse the cached objects. Preserve unrecorded changes.

Activate the project environment and run from the repository root.

```bash
poetry install --with dev --no-root
export AWS_PROFILE=credit-risk  # Use your own configured AWS profile
make dvc-pull
make dvc-status
make dvc-remote-status
```

The Poetry `data` group includes DVC with its S3 plugin. The `dev` group
includes `data`. A data-only environment can run
`poetry install --only data --no-root`. Make defaults to `.env/bin/python`.
For another environment supply `PYTHON="$(poetry env info --executable)"` to Make.

DVC uses the AWS credential chain. Omit the profile when using an assigned
role. Keep keys and local profile details out of Git. Readers need bucket
listing and object read access under `datasets/`. Writers also need upload
and multipart permissions. The serving Pods and CI tests do not need this
access. A clone alone contains no dataset.

## What is tracked

| Data | DVC metadata |
| --- | --- |
| Raw training tables, including all files under `dataset/raw/train/` | `dataset/raw/train.dvc` |
| Raw sample test tables under `dataset/raw/test/` | `dataset/raw/test.dvc` |
| Original feature definitions | `dataset/raw/feature_definitions.csv.dvc` |
| Enhanced feature definitions used by preprocessing | `dataset/raw/feature_definitions_enhanced.csv.dvc` |
| Sample submission | `dataset/raw/sample_submission.csv.dvc` |
| Final engineered training table | `dataset/processed/train_base_engineered.parquet.dvc` |
| Matching feature eligibility inventory | `dataset/processed/model_feature_eligibility.csv.dvc` |

The depth-join and cleaned intermediate Parquet files remain outside DVC.
MLflow continues to store experiment metrics and models separately in `.mlflow/`.
No DVC preprocessing or training stages
have been defined: taking a snapshot records existing files without running
preprocessing or training. Use `make preprocess` to rebuild with the Python
pipeline. Snapshot the engineered table and eligibility inventory
after both have been generated successfully.

## Publish a snapshot

After reviewing changes to the raw inputs or rebuilding both final outputs,
run the following commands.

```bash
make dvc-status
make dvc-snapshot
make dvc-push
make dvc-remote-status
git diff -- dataset/raw/*.dvc dataset/processed/*.dvc
```

`dvc-snapshot` runs `dvc add` on the seven paths listed above. It updates
the local cache and metadata. `dvc-push` uploads the selected snapshot.
Verify the remote before committing the changed `.dvc` files together with
the corresponding code and configuration. New files inside the tracked train
and test directories are included automatically. Other new paths need their
own `dvc add`, Git ignore rules and an update to `DVC_DATA` in the Makefile.

## Restore an earlier version

Preserve any unrecorded data before switching revisions or pulling.
For revisions with the S3 configuration, switch to the desired Git commit
and run `make dvc-pull`. For older revisions with DVC metadata but no remote
configuration, run `make dvc-pull` at the current revision first to populate
the cache for the original snapshot. Then switch revisions and run
`.env/bin/python -m dvc checkout` to restore cached data. Return with
`git switch -` and `make dvc-pull`.

Keep the bucket's contents for as long as the corresponding Git revisions
are needed. S3 versioning protects overwritten objects, and retained versions
consume storage. DVC also stores changed files under new keys. Avoid remote
garbage collection unless all required snapshots have been accounted for.
MLflow records and artifacts are managed separately.

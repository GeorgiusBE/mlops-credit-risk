# Terraform state in Amazon S3

Two Terraform roots use the same private bucket in `eu-north-1`. Each owns
a different state object in the `default` workspace.

| Terraform root | S3 key | Responsibility |
| --- | --- | --- |
| `infrastructure/bootstrap` | `bootstrap/terraform.tfstate` | Bucket, versioning, encryption, access controls and TLS policy |
| `infrastructure/terraform` | `shared/terraform.tfstate` | ECR, GitHub OIDC, networking, EKS and MLflow storage |

An apply in the shared root cannot destroy the state bucket. The bootstrap
root sets `prevent_destroy` on the bucket and disables forced deletion.
Keep the bucket configuration in place. Removing the resource block would
also remove Terraform's lifecycle protection.

## Connect an existing bucket

Run commands from the repository root with Terraform 1.11 or newer in the
1.x series. Use an AWS profile or temporary credentials. Never put access
keys in a backend file. Terraform caches backend settings in `.terraform/`
and can also embed them in saved plans.

Verify the intended account and create the ignored backend file once per
checkout. The bucket name is reserved to the account in Stockholm.

```bash
export AWS_PROFILE=credit-risk
aws sts get-caller-identity
```

Replace the example account ID in both places in
`infrastructure/state.s3.tfbackend`.

```hcl
bucket              = "credit-risk-tfstate-123456789012-eu-north-1-an"
allowed_account_ids = ["123456789012"]
```

For a **clean checkout** with no local state, initialize only the roots
you need. The backend file path is relative to each root after `-chdir`.

```bash
terraform -chdir=infrastructure/terraform init -backend-config=../state.s3.tfbackend
terraform -chdir=infrastructure/terraform workspace show
terraform -chdir=infrastructure/terraform state list
```

For bucket maintenance, set `aws_account_id` in the ignored
`infrastructure/bootstrap/terraform.tfvars` and run the same commands with
`-chdir=infrastructure/bootstrap`. Keep the shared root's provider inputs in
its own [variable files](../README.md#shared-aws-infrastructure).

If either state is unexpectedly empty, check the account, bucket, key and
workspace before planning. Never apply a plan that tries to recreate existing
infrastructure. A migration changes where Terraform records deployed
resources. Planned resources only enter state when they are provisioned.

## First setup in a new account only

Skip this section if the bucket exists. The bucket has to exist before the
S3 backend can initialize. Use a private temporary directory for the initial
local run so the checked-in backends stay intact. Prepare the backend and
bootstrap variable files above for the new account first.

```bash
umask 077
bootstrap=$(mktemp -d)
cp infrastructure/bootstrap/{main.tf,.terraform.lock.hcl,terraform.tfvars} "$bootstrap/"
terraform -chdir="$bootstrap" init -lockfile=readonly
terraform -chdir="$bootstrap" plan -out=bucket.tfplan
```

Review the plan. Expect the bucket and five associated configurations only.
After approval, apply the saved bootstrap plan.

```bash
terraform -chdir="$bootstrap" apply bucket.tfplan
terraform -chdir="$bootstrap" output -raw state_bucket
```

Compare the output with the backend file. [AWS recommends waiting 15 minutes](https://docs.aws.amazon.com/AmazonS3/latest/userguide/manage-versioning-examples.html)
after enabling versioning for the first time before writing objects.
Back up the temporary state securely, then migrate it to the bootstrap key.

```bash
cp infrastructure/bootstrap/backend.tf "$bootstrap/"
terraform -chdir="$bootstrap" init -migrate-state -backend-config="$PWD/infrastructure/state.s3.tfbackend"
terraform -chdir="$bootstrap" state list
```

Connect the regular bootstrap root and confirm its plan reports no changes
before retiring the temporary copy. Connect the shared root separately.

## Migrating existing local infrastructure

Pause concurrent operations. Keep a private backup of local state and check
that the intended S3 key has no existing state or version history. If both
locations contain state, reconcile them before proceeding. From the checkout
with the authoritative local state, use the interactive migration once.

```bash
terraform -chdir=infrastructure/terraform init -migrate-state -backend-config=../state.s3.tfbackend
terraform -chdir=infrastructure/terraform state list
```

Confirm the state lineage, resource addresses and outputs against the
backup. Regenerate plans using the remote backend. Pre-migration plans can
still refer to the old backend. Keep backups and plan files out of Git.

## Locking and recovery

Terraform uses a sibling `.tflock` object per state key while writing or
planning. Grant only the necessary bucket listing and state read/write
permissions, plus read, write and delete on the corresponding lock object.
The image publishing role does not need access. See [Terraform S3 backend
permissions](https://developer.hashicorp.com/terraform/language/backend/s3).

If a lock blocks an operation, confirm the other run finished and identify
its owner before considering a force unlock. Do not disable locking.
For recovery, stop writers, preserve the current object version and inspect
the intended earlier version privately. Verify the state lineage and review
a fresh plan after any recovery. S3 charges for requests and retained
versions, including previous lock objects. See [S3 pricing](https://aws.amazon.com/s3/pricing/).

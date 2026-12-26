terraform {
  backend "s3" {
    key          = "shared/terraform.tfstate"
    region       = "eu-north-1"
    encrypt      = true
    use_lockfile = true
  }
}

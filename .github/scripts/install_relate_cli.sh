#!/usr/bin/env bash
set -euo pipefail
mkdir -p "$RUNNER_TEMP/relate-cli"
cd "$RUNNER_TEMP/relate-cli"
curl --fail --silent --show-error --location --retry 3 --max-time 60 \
  https://github.com/relatedb/relate/releases/download/v1.6.0/relate-linux-amd64 -o relate
# From the signed v1.6.0 SHA256SUMS release manifest.
echo 'b4c5e0884d93d4ecc4af15e4e618dc3750814c7861f021aa60dcf13b7ff90c93  relate' | sha256sum --check -
chmod +x relate
./relate --version
echo "$PWD" >> "$GITHUB_PATH"

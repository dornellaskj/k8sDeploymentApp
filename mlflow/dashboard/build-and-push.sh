#!/bin/bash
# Build the dashboard image from the ml-platform repo and push it to Harbor.
# Usage: ./build-and-push.sh /path/to/ml-platform [tag]
# Run on a Linux node that trusts the Harbor cert (see k8s/harbor/setup-node.sh).

set -euo pipefail

ML_PLATFORM_DIR="${1:?Usage: $0 /path/to/ml-platform [tag]}"
TAG="${2:-1.0.0}"

HARBOR_HOST="harbor.kevin.local"
HARBOR_REGISTRY="${HARBOR_HOST}/library"
IMAGE="product-classifier-dashboard"
FULL_IMAGE="${HARBOR_REGISTRY}/${IMAGE}:${TAG}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOCKERFILE="${SCRIPT_DIR}/Dockerfile"

# The Dockerfile COPYs configs/ and src/ from the build context
for d in configs src; do
    [ -d "${ML_PLATFORM_DIR}/${d}" ] || { echo "ERROR: ${ML_PLATFORM_DIR}/${d} not found" >&2; exit 1; }
done

echo "Step 0: Harbor authentication"
if ! buildah login --get-login "${HARBOR_HOST}" &>/dev/null; then
    read -rp "Harbor username: " HARBOR_USER
    read -rsp "Harbor password: " HARBOR_PASS
    echo
    echo "${HARBOR_PASS}" | buildah login --username "${HARBOR_USER}" --password-stdin --tls-verify=false "${HARBOR_HOST}"
else
    echo "Already logged into Harbor as $(buildah login --get-login "${HARBOR_HOST}")"
fi

echo "Step 1: Building ${FULL_IMAGE}"
buildah bud -f "${DOCKERFILE}" -t "${FULL_IMAGE}" "${ML_PLATFORM_DIR}"

echo "Step 2: Pushing ${FULL_IMAGE}"
buildah push --tls-verify=false "${FULL_IMAGE}"

echo "Done. Image pushed: ${FULL_IMAGE}"
echo "Next: kubectl apply -f mlflow/dashboard/k8s.yaml"

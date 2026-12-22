#!/bin/bash
set -e

echo "=== Poetry Lock + Requirements Export ==="

# Step 1: Lock dependencies
echo "Locking Poetry dependencies..."
poetry lock
echo "Dependencies locked successfully."

# Step 2: Export the locked runtime and test dependencies. Without hashes, so
# the files can be used as pip constraints files:
#   pip install -c requirements/base.txt .
mkdir -p requirements
echo "Exporting runtime requirements (requirements/base.txt)..."
poetry export -f requirements.txt --without dev,test --without-hashes -o requirements/base.txt
echo "Exporting test requirements (requirements/test.txt)..."
poetry export -f requirements.txt --only test --without-hashes -o requirements/test.txt
echo "Requirements exported successfully."

echo "=== All done! ==="

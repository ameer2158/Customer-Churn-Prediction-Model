#!/usr/bin/env bash
# Download IBM Telco Customer Churn CSV into datasets/raw/ibm_telco/
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="$ROOT/datasets/raw/ibm_telco"
CSV="$RAW_DIR/Telco-Customer-Churn.csv"
URL="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/Telco-Customer-Churn.csv"

mkdir -p "$RAW_DIR"

if [[ -f "$CSV" ]]; then
  echo "Already exists: $CSV"
else
  echo "Downloading Telco-Customer-Churn.csv ..."
  curl -fsSL "$URL" -o "$CSV"
  echo "Saved to $CSV"
fi

if [[ ! -f "$RAW_DIR/metadata.json" ]]; then
  echo "Warning: metadata.json missing in $RAW_DIR"
  exit 1
fi

echo "Verify checksum with preprocessing pipeline (notebook 02 or run-preprocessing-v1)."

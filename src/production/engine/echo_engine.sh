#!/usr/bin/bash

FILE=/root/.config/gcloud/application_default_credentials.json
if [ -f "$FILE" ]; then
    echo "GCP credentials found"
else
    echo "No GCP credentials, skipping login"
fi

python echo_engine.py

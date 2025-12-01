"""
Upload processed FDIC dataset to HuggingFace Hub.

Usage:
    1. Set your HuggingFace token as environment variable:
       export HUGGINGFACE_TOKEN="your_token_here"
    
    2. Run this script:
       python hugging_face_upload.py
"""

from huggingface_hub import HfApi
import os

# Get token from environment variable (never hardcode tokens!)
token = os.getenv("HUGGINGFACE_TOKEN")

if not token:
    raise ValueError(
        "HUGGINGFACE_TOKEN environment variable not set. "
        "Please set it with: export HUGGINGFACE_TOKEN='your_token'"
    )

api = HfApi(token=token)

print("Uploading dataset to HuggingFace Hub...")
api.upload_folder(
    folder_path="./data",
    repo_id="vania-janet/FDIC-data",
    repo_type="dataset",
)

print("✅ Dataset uploaded successfully!")
print("📊 View at: https://huggingface.co/datasets/vania-janet/FDIC-data")

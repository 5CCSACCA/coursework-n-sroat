from huggingface_hub import snapshot_download

local_path = snapshot_download(
    repo_id="microsoft/BitNet-b1.58-2B-4T-gguf",
    local_dir="bitnet-service/models",
)

print(f"Model downloaded to: {local_path}")
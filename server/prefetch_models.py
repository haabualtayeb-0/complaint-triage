from huggingface_hub import snapshot_download

MODELS = [
    "BAAI/bge-base-en-v1.5",
    "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "j-hartmann/emotion-english-distilroberta-base",
]

if __name__ == "__main__":
    for name in MODELS:
        print("Downloading", name, flush=True)
        snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model", "merges.txt",
                                                "vocab.*", "1_Pooling/*", "modules.json"])

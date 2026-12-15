import hashlib
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

DATA = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/555590db4219b1243abb1918effd6a7425a2d75f/data/ag_news_csv"
MODEL = "https://huggingface.co/sentence-transformers/static-retrieval-mrl-en-v1/resolve/f60985c706f192d45d218078e49e5a8b6f15283a/0_StaticEmbedding"
FILES = [
    (f"{DATA}/train.csv", "train.csv", "76a0a2d2f92b286371fe4d4044640910a04a803fdd2538e0f3f29a5c6f6b672e"),
    (f"{MODEL}/tokenizer.json", "model/tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
    (f"{MODEL}/model.safetensors", "model/model.safetensors", "164fc63ee9f9267be7378fcbd7df99d09788a2f45244c92aa99ae5a574925716"),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare():
    for url, name, expected in FILES:
        path = Path("artifacts", name)
        if path.is_file() and digest(path) == expected:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            saved = Path(temp) / path.name
            subprocess.run(["curl", "-fLsS", "--retry", "3", url, "-o", str(saved)], check=True)
            if digest(saved) != expected:
                raise ValueError(f"{name}: wrong SHA-256")
            saved.replace(path)


if __name__ == "__main__":
    prepare()

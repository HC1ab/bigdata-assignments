"""두 과제의 공개 데이터셋을 내려받는다 (데이터는 재배포 조건 때문에 저장소에 넣지 않음)

- 과제3: Titanic train.csv (Kaggle 'Titanic - Machine Learning from Disaster'와 같은 891행 사본)
- 과제4: MovieLens 1M (GroupLens 공식, 재배포 금지 → 각자 내려받기)
"""
import ssl
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = [
    ("https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv",
     ROOT / "assignment3" / "data" / "titanic.csv"),
    ("https://files.grouplens.org/datasets/movielens/ml-1m.zip",
     ROOT / "assignment4" / "data" / "ml-1m.zip"),
]


def ssl_context():
    try:  # 일부 Windows 환경은 grouplens 인증서 체인을 검증하지 못해 certifi 번들을 쓴다
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


for url, dest in FILES:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print("download", url)
        with urllib.request.urlopen(url, timeout=300, context=ssl_context()) as r:
            dest.write_bytes(r.read())
    if dest.suffix == ".zip":
        with zipfile.ZipFile(dest) as z:
            z.extractall(dest.parent)
    print("ok", dest)

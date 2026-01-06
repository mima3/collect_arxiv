from item import OAIDCMetadata
from arxiv_model import make_sqlite_engine, get_oai_metadata
from sqlalchemy.orm import Session
import tiktoken
from tqdm import tqdm


def count_tokens_for_embedding(text: str, model: str = "text-embedding-3-small") -> int:
    """
    ほぼAPIと同じトークン数をローカルで数える。
    """
    enc = tiktoken.encoding_for_model(model)
    return len(enc.encode(text))

def main():
    engine = make_sqlite_engine("arxiv.sqlite3")
    lst_tokens = []
    with Session(engine) as session:
        for row in tqdm(get_oai_metadata(session, "2025-01-01", "2026-01-01")):
            text = row.to_embedding_text()
            lst_tokens.append(count_tokens_for_embedding(text))
    print(f"count: {len(lst_tokens)}")
    print(f"avg: {sum(lst_tokens)/len(lst_tokens)}")
    print(f"sum: {sum(lst_tokens)}")
    print(f"max: {max(lst_tokens)}")
    print(f"min: {min(lst_tokens)}")

if __name__ == "__main__":
    main()

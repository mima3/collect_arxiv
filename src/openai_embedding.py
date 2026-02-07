from arxiv_model import make_sqlite_engine, get_oai_metadata_without_embedding, bulk_upsert_openai_embeddings
from sqlalchemy.orm import Session, session
from tqdm import tqdm
from openai_controller import OpenAiController, EmbeddingInput, EmbeddingBatchRequest
from dotenv import load_dotenv


def wait_embeddings(session: session.Session, controller: OpenAiController, requests: list[EmbeddingBatchRequest]):
    print('wait_embeddings', len(requests))
    write_items = []
    for result in controller.wait_embeddings_batch(requests):
        write_items.append(result)
    bulk_upsert_openai_embeddings(session, write_items)

def main():
    load_dotenv()
    engine = make_sqlite_engine("arxiv.sqlite3")
    items = []
    controller = OpenAiController()
    with Session(engine) as session:
        for row in tqdm(get_oai_metadata_without_embedding(session, "2024-01-01", "2026-01-01")):
            items.append(
                EmbeddingInput(
                    id = row.id,
                    text = row.to_embedding_text()
                )
            )
            # メモリを極端に消費しないため、10000件毎にembeddingをするようにする
            if len(items) >= 1000:
                requests = controller.request_embeddings_batch(items)
                wait_embeddings(session, controller, requests)
                items = []
        if len(items):
            requests = controller.request_embeddings_batch(items)
            wait_embeddings(session, controller, requests)

if __name__ == "__main__":
    main()

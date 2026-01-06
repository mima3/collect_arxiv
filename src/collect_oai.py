import time
from sickle import Sickle, models
from item import OAIDCMetadata
from arxiv_model import make_sqlite_engine, bulk_upsert_oai_metadata
from sqlalchemy.orm import Session
from tqdm import tqdm

class ThrottledSickle(Sickle):
    def __init__(self, *args, delay_seconds=3.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.delay_seconds = delay_seconds
        self._last_request = None

    def harvest(self, **kwargs):
        # harvest() は Sickle がHTTPリクエストを投げる入口 :contentReference[oaicite:2]{index=2}
        now = time.monotonic()
        print(f"ThrottledSickle: kwargs={kwargs} now={now}, last_request={self._last_request}")
        if self._last_request is not None:
            elapsed = now - self._last_request
            if elapsed < self.delay_seconds:
                time.sleep(self.delay_seconds - elapsed)

        resp = super().harvest(**kwargs)
        self._last_request = time.monotonic()
        return resp

def convert_metadata(record: models.Record) -> OAIDCMetadata:
    metadata = record.metadata
    date_list = metadata.get("date", [])
    identifier = record.header.identifier
    if identifier is None:
        raise ValueError("OAI-PMH record header identifier is None")
    return OAIDCMetadata(
        id=identifier,
        setSpecs=record.header.setSpecs,
        identifierList=metadata.get("identifier", []),
        titleList=metadata.get("title", []),
        creatorList=metadata.get("creator", []),
        subjectList=metadata.get("subject", []),
        descriptionList=metadata.get("description", []),
        createdAt=min(date_list),
        updatedAt=max(date_list),
    )


def main():
    sickle = ThrottledSickle(
        "https://oaipmh.arxiv.org/oai",
        delay_seconds=3.0 * 1.5,   # arXiv TOU: 3秒に1回までが上限
        max_retries=2,             # 503等の失敗時にリトライ（Retry-Afterも尊重） :contentReference[oaicite:4]{index=4}
    )

    # 以下と等価
    # https://oaipmh.arxiv.org/oai?verb=ListRecords&metadataPrefix=oai_dc&from=2010-01-01&set=cs
    params = {
        "metadataPrefix": "oai_dc",
        "from": "2010-01-01",
        "set": "cs"
    }
    records = sickle.ListRecords(**params)
    engine = make_sqlite_engine("arxiv.sqlite3")
    items = []
    with Session(engine) as session:
        for r in tqdm(records):
            items.append(convert_metadata(r))
            if len(items) > 100:
                bulk_upsert_oai_metadata(session, items)
                items = []
        if len(items) > 100:
            bulk_upsert_oai_metadata(session, items)

if __name__ == "__main__":
    main()

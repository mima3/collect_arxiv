from sqlalchemy import (
    String,
    Text,
    create_engine,
    select,
)
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from item import OAIDCMetadata
from typing import List, Iterable, Iterator, Any
import json


class Base(DeclarativeBase):
    pass


class ArxivOaiMetadata(Base):
    __tablename__ = "arxiv_oai_metadata"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    setSpecs: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    identifierList: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    titleList: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    creatorList: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    subjectList: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    descriptionList: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    createdAt: Mapped[str] = mapped_column(String(64))
    updatedAt: Mapped[str] = mapped_column(String(64))


def bulk_upsert_oai_metadata(db: Session, items: Iterable[OAIDCMetadata]) -> None:
    """
    SQLiteに対して一括UPSERT（SELECTなし）
    - item_id 衝突時は UPDATE
    - ただし「値が変わるときだけ UPDATE」する（無駄UPDATEを避けて速度劣化を抑える）
    """
    rows: List[dict[str, str]] = []

    for item in items:
        rows.append(
            {
                "id": item.id,
                "setSpecs": json.dumps(item.setSpecs, ensure_ascii=False),
                "identifierList": json.dumps(item.identifierList, ensure_ascii=False),
                "titleList": json.dumps(item.titleList, ensure_ascii=False),
                "creatorList": json.dumps(item.creatorList, ensure_ascii=False),
                "subjectList": json.dumps(item.subjectList, ensure_ascii=False),
                "descriptionList": json.dumps(item.descriptionList, ensure_ascii=False),
                "createdAt": item.createdAt,
                "updatedAt": item.updatedAt,
            }
        )

    if not rows:
        return

    stmt = sqlite_insert(ArxivOaiMetadata).values(rows)

    # 衝突時に更新する列
    update_set = {
        "setSpecs": stmt.excluded.setSpecs,
        "identifierList": stmt.excluded.identifierList,
        "titleList": stmt.excluded.titleList,
        "creatorList": stmt.excluded.creatorList,
        "subjectList": stmt.excluded.subjectList,
        "descriptionList": stmt.excluded.descriptionList,
        "createdAt": stmt.excluded.createdAt,
        "updatedAt": stmt.excluded.updatedAt,

    }

    # 無駄UPDATE回避: いずれかの列が変わるときだけ UPDATE
    # （衝突はしても値が同じなら UPDATE しない）
    change_predicate = (
        (ArxivOaiMetadata.setSpecs != stmt.excluded.setSpecs) |
        (ArxivOaiMetadata.identifierList != stmt.excluded.identifierList) |
        (ArxivOaiMetadata.titleList != stmt.excluded.titleList) |
        (ArxivOaiMetadata.creatorList != stmt.excluded.creatorList) |
        (ArxivOaiMetadata.subjectList != stmt.excluded.subjectList) |
        (ArxivOaiMetadata.descriptionList != stmt.excluded.descriptionList) |
        (ArxivOaiMetadata.createdAt != stmt.excluded.createdAt) | 
        (ArxivOaiMetadata.updatedAt != stmt.excluded.updatedAt)
    )

    stmt = stmt.on_conflict_do_update(
        index_elements=["id"],
        set_=update_set,
        where=change_predicate,
    )

    db.execute(stmt)  # executemany の一括実行になる
    db.commit()

def make_sqlite_engine(db_filename: str = "arxiv.sqlite3"):
    # 「実行場所」ではなく「このファイルと同じディレクトリ」に固定したい場合
    engine = create_engine(
        f"sqlite:///{db_filename}",
        future=True,
        echo=False,
        connect_args={
            "timeout": 30,  # ロック待ち
        },
    )
    Base.metadata.create_all(engine)
    return engine

def get_oai_metadata(db: Session, from_date: str, to_date: str) -> Iterator[OAIDCMetadata]:
    stmt = (
        select(ArxivOaiMetadata)
        .where(ArxivOaiMetadata.createdAt >= from_date)
        .where(ArxivOaiMetadata.createdAt <  to_date)
    )
    rows = db.scalars(stmt).all()
    for row in rows:
        yield OAIDCMetadata(
            id=row.id,
            setSpecs=json.loads(row.setSpecs),
            identifierList=json.loads(row.identifierList),
            titleList=json.loads(row.titleList),
            creatorList=json.loads(row.creatorList),
            subjectList=json.loads(row.subjectList),
            descriptionList=json.loads(row.descriptionList),
            createdAt=row.createdAt,
            updatedAt=row.updatedAt,
        )

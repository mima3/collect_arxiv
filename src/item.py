from pydantic import BaseModel


class OAIDCMetadata(BaseModel):
    id: str
    setSpecs: list[str]
    identifierList: list[str]
    titleList: list[str]
    creatorList: list[str]
    subjectList: list[str]
    descriptionList: list[str]
    createdAt: str
    updatedAt: str

    def to_embedding_text(self)->str:
        text = " ".join(self.titleList) + "\n" + " ".join(self.descriptionList)
        return text

class OAIDCMetadataEx(OAIDCMetadata):
    embedding: list[float]


class EmbeddingInput(BaseModel):
    id: str
    text: str


class EmbeddingBatchRequest(BaseModel):
    batch_id: str
    file_id: str

class EmbeddingBatchResult(BaseModel):
    id: str
    embedding: list[float]

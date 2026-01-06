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

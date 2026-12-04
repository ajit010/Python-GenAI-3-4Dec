from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ---------------------------------
# Common request configuration
# ---------------------------------

class APIRequest(BaseModel):

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )


# ---------------------------------
# Request models
# ---------------------------------

class SummaryRequest(APIRequest):

    text: str = Field(
        min_length=20,
        max_length=5000
    )


class AskRequest(APIRequest):

    question: str = Field(
        min_length=3,
        max_length=1000
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=5
    )


class AssistantRequest(APIRequest):

    question: str = Field(
        min_length=3,
        max_length=1000
    )


# ---------------------------------
# Response models
# ---------------------------------

class HealthResponse(BaseModel):

    status: str


class SummaryResponse(BaseModel):

    summary: str


class SourceReference(BaseModel):

    id: str
    document: str
    page: int
    chunk: int


class AskResponse(BaseModel):

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )


class AssistantResponse(BaseModel):

    intent: str

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list
    )


class ApplicationResponse(BaseModel):

    application: str
    status: str
    data_source: str

    ready_replicas: int | None = None

    desired_replicas: int | None = None
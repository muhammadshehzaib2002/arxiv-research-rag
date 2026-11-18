"""HTTP routes for optional sign-in and saved chat history."""
import json
from typing import Any, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Path, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_system import accounts
from rag_system.privacy import redact, redact_value

router = APIRouter(prefix="/api")
ConversationId = Path(pattern=r"^[0-9a-f]{32}$")


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=256)


class PasswordConfirmation(BaseModel):
    password: str = Field(min_length=1, max_length=256)


class TitleUpdate(BaseModel):
    title: str = Field(min_length=1, max_length=200)

    @field_validator("title")
    @classmethod
    def clean_title(cls, value):
        value = " ".join(value.split())
        if not value:
            raise ValueError("Title cannot be blank.")
        return value


class SavedSource(BaseModel):
    """Only the fields the sources panel shows are stored."""
    model_config = ConfigDict(extra="ignore")
    index: int = Field(ge=0, le=1000)
    paper_id: Optional[str] = Field(default=None, max_length=200)
    title: Optional[str] = Field(default=None, max_length=1000)
    authors: Optional[Union[list[str], str]] = None
    page_start: Optional[int] = None
    pdf_url: Optional[str] = Field(default=None, max_length=2000)
    relevance_score: Optional[float] = None
    is_live_mcp: Optional[bool] = None
    extraction_warning: Optional[str] = Field(default=None, max_length=1000)

    @field_validator("authors")
    @classmethod
    def bounded_authors(cls, value):
        if isinstance(value, list):
            return [str(author)[:200] for author in value[:50]]
        return value[:2000] if isinstance(value, str) else value


class Turn(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=100_000)
    sources: list[SavedSource] = Field(default_factory=list, max_length=60)
    verification: Optional[dict[str, Any]] = None
    deep_research: bool = False

    @field_validator("question", "answer")
    @classmethod
    def private_text(cls, value):
        # The browser keeps what the visitor typed; the database keeps only the masked copy.
        return redact(value)

    @field_validator("verification")
    @classmethod
    def bounded_verification(cls, value):
        if value is not None and len(json.dumps(value)) > 30_000:
            raise ValueError("Verification result is too large to save.")
        return redact_value(value)


def _raise(error):
    raise HTTPException(error.status, error.message)


def optional_user(request: Request):
    return accounts.session_user(request.cookies.get(accounts.SESSION_COOKIE))


def require_user(user=Depends(optional_user)):
    if user is None:
        raise HTTPException(401, "Sign in to save and view chat history.")
    return user


def _start_session(request, response, user):
    response.set_cookie(accounts.SESSION_COOKIE, accounts.create_session(user["id"]),
                        max_age=accounts.SESSION_SECONDS, httponly=True, samesite="lax",
                        secure=request.url.scheme == "https", path="/")
    return {"user": user}


@router.get("/auth/me")
def current_user(user=Depends(optional_user)):
    return {"user": user}


@router.post("/auth/register", status_code=201)
def register(credentials: Credentials, request: Request, response: Response):
    try:
        user = accounts.register(credentials.email, credentials.password)
    except accounts.AccountError as error:
        _raise(error)
    return _start_session(request, response, user)


@router.post("/auth/login")
def login(credentials: Credentials, request: Request, response: Response):
    user = accounts.authenticate(credentials.email, credentials.password)
    if user is None:
        raise HTTPException(401, "Incorrect email or password.")
    return _start_session(request, response, user)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, response: Response):
    accounts.delete_session(request.cookies.get(accounts.SESSION_COOKIE))
    response.delete_cookie(accounts.SESSION_COOKIE, path="/")


@router.get("/auth/export")
def export_account(user=Depends(require_user)):
    """Download everything stored about the signed-in user."""
    data = accounts.export_account(user["id"])
    if data is None:
        raise HTTPException(404, "Account not found.")
    return JSONResponse(data, headers={"Cache-Control": "no-store",
                                       "Content-Disposition": 'attachment; filename="my-research-chats.json"'})


@router.post("/auth/delete-account", status_code=204)
def delete_account(body: PasswordConfirmation, response: Response, user=Depends(require_user)):
    """Permanently delete the account and all its saved chats. Needs the password again."""
    if not accounts.delete_account(user["id"], body.password):
        raise HTTPException(403, "Incorrect password.")
    response.delete_cookie(accounts.SESSION_COOKIE, path="/")


@router.get("/conversations")
def list_conversations(user=Depends(require_user)):
    return {"conversations": accounts.list_conversations(user["id"])}


@router.post("/conversations", status_code=201)
def create_conversation(body: TitleUpdate, user=Depends(require_user)):
    try:
        return accounts.create_conversation(user["id"], body.title)
    except accounts.AccountError as error:
        _raise(error)


@router.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str = ConversationId, user=Depends(require_user)):
    conversation = accounts.get_conversation(user["id"], conversation_id)
    if conversation is None:
        raise HTTPException(404, "Chat not found.")
    return conversation


@router.patch("/conversations/{conversation_id}")
def rename_conversation(body: TitleUpdate, conversation_id: str = ConversationId, user=Depends(require_user)):
    if not accounts.rename_conversation(user["id"], conversation_id, body.title):
        raise HTTPException(404, "Chat not found.")
    return {"id": conversation_id, "title": body.title}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str = ConversationId, user=Depends(require_user)):
    if not accounts.delete_conversation(user["id"], conversation_id):
        raise HTTPException(404, "Chat not found.")


@router.post("/conversations/{conversation_id}/turns", status_code=201)
def add_turn(turn: Turn, conversation_id: str = ConversationId, user=Depends(require_user)):
    try:
        saved = accounts.add_turn(user["id"], conversation_id, turn.question, turn.answer,
                                  [source.model_dump(exclude_none=True) for source in turn.sources],
                                  turn.verification, turn.deep_research)
    except accounts.AccountError as error:
        _raise(error)
    if not saved:
        raise HTTPException(404, "Chat not found.")
    return {"saved": True}

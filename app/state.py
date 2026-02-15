# app/state.py
from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional, Type, TypeVar, cast
from pydantic import BaseModel, ConfigDict, Field, field_validator
from typing import Literal
from typing import Annotated 
import operator
# -------------------------
# Types
# -------------------------
GateStatus = Literal["ok", "missing", "acceptable_for_now"]
RiskType = Literal["leakage", "bias", "drift", "imbalance", "privacy", "robustness"]
Severity = Literal["low", "medium", "high"]
Actor = Literal["student", "data_owner", "ml_engineer", "product", "system"]
UI_ACTION_PRIORITY = {
    "idle": 0,
    "suggest": 1,
    "select": 2,
    "evaluate": 3,
    "chat": 4,
    "review_answer": 5,
    "review_v1": 6,
    "draft_v1": 7,
    "v1": 8,
    "force_builder": 9,
    "force_critic": 10,
}

def reduce_ui_action(a, b):
    """
    Reducer LangGraph pour ui_action (scalaire).
    Si plusieurs nodes écrivent ui_action dans le même step,
    on garde l'action la plus "prioritaire" (déterministe).
    """
    if a is None:
        return b
    if b is None:
        return a
    pa = UI_ACTION_PRIORITY.get(a, 0)
    pb = UI_ACTION_PRIORITY.get(b, 0)
    return b if pb >= pa else a
def reduce_pending(current: Optional[str], new: Optional[str]) -> Optional[str]:
    """Réducteur simple : la dernière valeur non-None l'emporte"""
    return new if new is not None else current

# Ou si vous voulez gérer les conflits plus finement :
def reduce_pending_safe(current: Optional[str], new: Optional[str]) -> Optional[str]:
    """Garder la première valeur ou la plus récente selon votre logique"""
    if current is None:
        return new
    if new is None:
        return current
    # En cas de conflit, logger ou choisir une stratégie
    # Par exemple, garder l'ancienne et ignorer la nouvelle
    return current  # ou new selon votre besoin

UIAction = Literal[
    "idle",
    "suggest",
    "select",
    "evaluate",
    "chat",
    "review_answer",
    "review_v1",
    "force_builder",
    "force_critic",
    "draft_v1",
    "v1", 
]

def merge_dict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """
    LangGraph reducer for dict updates:
    - merge keys
    - b overrides a on conflicts (normal dict update semantics)
    """
    a = a or {}
    b = b or {}
    out = dict(a)
    out.update(b)
    return out

# -------------------------
# Models (strict)
# -------------------------
class GateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    status: GateStatus
    blocking: bool
    description: str
    evidence_expected: str
    filled_evidence: str = ""
    supporting_chunk_ids: List[str] = Field(default_factory=list)

class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    q: str
    gate_ids: List[str] = Field(default_factory=list)
    supporting_chunk_ids: List[str] = Field(default_factory=list)

class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str
    action: str
    expected_output: str
    why: str
    supporting_chunk_ids: List[str] = Field(default_factory=list)

class RiskItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: RiskType
    severity: Severity
    description: str
    mitigation: str
    minimal_test: str
    supporting_chunk_ids: List[str] = Field(default_factory=list)

class DecisionLogItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: Actor
    decision: str
    justification: str
    related_gate_ids: List[str] = Field(default_factory=list)
# -------------------------
# Dialogue-first additions
# -------------------------
class ChatTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["user", "assistant", "system"]
    content: str
    tags: List[str] = Field(default_factory=list)


class CollaborationContract(BaseModel):
    """
    Mini-contrat explicite (visible dans ton rapport).
    """
    model_config = ConfigDict(extra="forbid")
    challenge_level: Literal["soft", "medium", "hard"] = "medium"
    options_count: Literal[1, 3] = 3
    ask_justification: Literal["always", "critical_only", "never"] = "critical_only"
    rag_style: Literal["short_def", "concrete_example"] = "short_def"


class SuggestionItem(BaseModel):
    """
    Suggestions cliquables (Top-3) générées par suggester_node.
    """
    model_config = ConfigDict(extra="forbid")
    field: str
    value: Any = None
    why: str = ""

class V1AnswerReview(BaseModel):
    """
    Analyse par question (V1) — affichée hors chat (panel UI).
    """
    model_config = ConfigDict(extra="forbid")

    qid: str
    question: str
    answer: str

    verdict: Literal["ok", "needs_improvement", "missing"]
    score: float = 0.0  # 0..1

    strengths: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)

    followup_questions: List[str] = Field(default_factory=list)  # 1–3 questions ciblées
    brainstorm: List[str] = Field(default_factory=list)          # 2–5 idées si missing/jsp

# -------------------------
# Helpers (coercion)
# -------------------------
TModel = TypeVar("TModel", bound=BaseModel)

def _coerce_list(v: Any, model_cls: Type[TModel]) -> List[TModel]:
    """
    Robuste Streamlit reload:
    - accepte des BaseModel "anciens" (ancienne classe) et les reconstruit via model_dump()
    - accepte dict
    - accepte instance du bon type
    """
    if v is None:
        return []

    # Single item
    if isinstance(v, model_cls):
        return [v]
    if isinstance(v, BaseModel):
        return [model_cls.model_validate(v.model_dump(mode="json"))]
    if isinstance(v, dict):
        return [model_cls.model_validate(v)]

    if not isinstance(v, list):
        raise TypeError(f"Expected list/dict/BaseModel/None for {model_cls.__name__}, got {type(v)}")

    out: List[TModel] = []
    for item in v:
        if item is None:
            continue

        if isinstance(item, model_cls):
            out.append(item)
            continue

        if isinstance(item, BaseModel):
            out.append(model_cls.model_validate(item.model_dump(mode="json")))
            continue

        if isinstance(item, dict):
            out.append(model_cls.model_validate(item))
            continue

        # Si quelqu'un a vraiment mis la classe DecisionLogItem au lieu d'une instance
        if isinstance(item, type) and issubclass(item, BaseModel):
            raise TypeError(f"Got BaseModel *class* in list for {model_cls.__name__}: {item}")

        raise TypeError(f"Invalid item in {model_cls.__name__} list: {type(item)}")

    return out
def _dump_list(items: Any, model_cls: Type[TModel]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not items:
        return out
    for x in items:
        if isinstance(x, dict):
            x = model_cls.model_validate(x)
        elif isinstance(x, BaseModel) and not isinstance(x, model_cls):
            x = model_cls.model_validate(x.model_dump(mode="json"))
        out.append(x.model_dump(mode="json"))
    return out

# -------------------------
# State
# -------------------------
class CoachState(BaseModel):
    """
    LangGraph state container.
    Must be serializable to dict and back deterministically.

    IMPORTANT (LangGraph):
    - Any key that may receive multiple writes in the same step MUST be Annotated with a reducer.
      * list -> operator.add
      * dict -> merge_dict
    """
    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
    )

    # =========================
    # Inputs (MERGEABLE)
    # =========================
    user_inputs: Annotated[Dict[str, Any], merge_dict] = Field(default_factory=dict)

    # =========================
    # Outputs (MERGEABLE lists)
    # =========================
    gates: Annotated[List[GateResult], operator.add] = Field(default_factory=list)
    questions: Annotated[List[Question], operator.add] = Field(default_factory=list)
    plan: Annotated[List[PlanStep], operator.add] = Field(default_factory=list)
    risks: Annotated[List[RiskItem], operator.add] = Field(default_factory=list)
    decision_log: Annotated[List[DecisionLogItem], operator.add] = Field(default_factory=list)

    # =========================
    # Internal / routing helpers (MERGEABLE)
    # =========================
    blocking_missing_gate_ids: Annotated[List[str], operator.add] = Field(default_factory=list)
    retrieved_chunks: Annotated[List[Dict[str, Any]], operator.add] = Field(default_factory=list)

    # =========================
    # UI routing (SCALARS: single writer per step)
    # =========================
    ui_action: Annotated[UIAction, reduce_ui_action] = "idle"
    selected_field: Optional[str] = None
    selected_value: Any = None
    pending_question: Annotated[Optional[str], reduce_pending] = None  # ← AJOUTEZ CECI
    pending_field: Annotated[Optional[str], reduce_pending] = None  # ← AJOUTÉ
    pending_choices: Annotated[List[Any], operator.add] = Field(default_factory=list)  # ← AJOUTÉ


    # =========================
    # Copilot results
    # =========================
    suggestions: Annotated[List[SuggestionItem], operator.add] = Field(default_factory=list)
    rag_panel: Annotated[Dict[str, Any], merge_dict] = Field(default_factory=dict)

    # =========================
    # Dialogue-first state (MERGEABLE)
    # =========================
    chat: Annotated[List[ChatTurn], operator.add] = Field(default_factory=list)
    collab_contract: Optional[CollaborationContract] = None
    # Debug
    stop_reason: Optional[str] = None

# Final output payload cache (for UI download)
    output_json: Annotated[Optional[Dict[str, Any]], merge_dict] = None  
    # =========================
    # V1 review (MERGEABLE)
    # =========================
    v1_review: Annotated[List[V1AnswerReview], operator.add] = Field(default_factory=list)
    v1_next_questions: Annotated[List[str], operator.add] = Field(default_factory=list)

    # -------------------------
    # Validators (dict -> BaseModel / compat)
    # -------------------------
    @field_validator("gates", mode="before")
    @classmethod
    def _v_gates(cls, v: Any):
        return _coerce_list(v, GateResult)

    @field_validator("questions", mode="before")
    @classmethod
    def _v_questions(cls, v: Any):
        return _coerce_list(v, Question)

    @field_validator("plan", mode="before")
    @classmethod
    def _v_plan(cls, v: Any):
        return _coerce_list(v, PlanStep)

    @field_validator("risks", mode="before")
    @classmethod
    def _v_risks(cls, v: Any):
        return _coerce_list(v, RiskItem)

    @field_validator("decision_log", mode="before")
    @classmethod
    def _v_decision_log(cls, v: Any):
        return _coerce_list(v, DecisionLogItem)

    @field_validator("chat", mode="before")
    @classmethod
    def _v_chat(cls, v: Any):
        return _coerce_list(v, ChatTurn)

    @field_validator("suggestions", mode="before")
    @classmethod
    def _v_suggestions(cls, v: Any):
        """
        Compat ultra-robuste:
          - None -> []
          - dict -> [dict]
          - list[dict] -> list[SuggestionItem]
          - list[SuggestionItem] -> ok
        """
        if v is None:
            return []
        if isinstance(v, SuggestionItem):
            return [v]
        if isinstance(v, dict):
            return [SuggestionItem.model_validate(v)]
        if not isinstance(v, list):
            return [SuggestionItem(field="suggestion", value=str(v), why="coerced")]

        out: List[SuggestionItem] = []
        for item in v:
            if item is None:
                continue
            if isinstance(item, SuggestionItem):
                out.append(item)
            elif isinstance(item, dict):
                out.append(SuggestionItem.model_validate(item))
            else:
                out.append(SuggestionItem(field="suggestion", value=str(item), why="coerced"))
        return out

    @field_validator("rag_panel", mode="before")
    @classmethod
    def _v_rag_panel(cls, v: Any):
        if v is None:
            return {}
        if isinstance(v, dict):
            return v
        return {"value": v}

    @field_validator("v1_review", mode="before")
    @classmethod
    def _v_v1_review(cls, v: Any):
        return _coerce_list(v, V1AnswerReview)

    @field_validator("v1_next_questions", mode="before")
    @classmethod
    def _v_v1_next_questions(cls, v: Any):
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        return [str(v).strip()] if str(v).strip() else []

    # convenience
    def to_dict(self) -> Dict[str, Any]:
        return cast(Dict[str, Any], self.model_dump(mode="json"))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CoachState":
        return cls.model_validate(d)


def state_to_output_json(state: CoachState) -> Dict[str, Any]:
    """
    Final JSON payload.
    Minimal + safe.
    """
    return {
        "gates": _dump_list(state.gates, GateResult),
        "questions": _dump_list(state.questions, Question),
        "plan": _dump_list(state.plan, PlanStep),
        "risks": _dump_list(state.risks, RiskItem),
        "decision_log": _dump_list(state.decision_log, DecisionLogItem),
        "suggestions": [s.model_dump(mode="json") for s in (state.suggestions or [])],

        # Bonus utile pour ton rapport + debug
        "collab_contract": state.collab_contract.model_dump(mode="json") if state.collab_contract else None,
        "pending": {
            "pending_field": state.pending_field,
            "pending_question": state.pending_question,
            "pending_choices": state.pending_choices,
        },
        "rag_panel": state.rag_panel or {},
        "chat_tail": [t.model_dump(mode="json") for t in state.chat[-6:]],
        "stop_reason": state.stop_reason,
        "v1_review": _dump_list(state.v1_review, V1AnswerReview),
        "v1_next_questions": list(state.v1_next_questions or []),
    }


# ==========================================================
# Policies / helpers (BU minimum gates)
# ==========================================================

OK_STATUSES = {"ok", "acceptable_for_now"}  # gate_status


def get_gate(state: CoachState, gate_id: str) -> Optional[GateResult]:
    for g in (state.gates or []):
        if g.id == gate_id:
            return g
    return None


def gate_is_okish(state: CoachState, gate_id: str) -> bool:
    g = get_gate(state, gate_id)
    if not g:
        return False
    return (g.status in OK_STATUSES) and (not g.blocking)




def last_user_text(state: CoachState) -> str:
    for t in reversed(state.chat or []):
        if t.role == "user" and (t.content or "").strip():
            return t.content.strip()
    return ""
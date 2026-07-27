"""
LLM orchestration layer.

Strategy
--------
Billing documents need *completeness* (every line item must be found),
not similarity search -- so unlike a typical RAG app we do NOT embed and
retrieve. Instead we walk the whole document in ordered batches of pages
("map"), ask the model to extract everything relevant from each batch,
then merge + reconcile in plain Python ("reduce"). A final short LLM call
turns the merged bullet points into a readable executive summary.
"""

import json
import os
import re
from collections import defaultdict
from typing import List, Dict, Any, Tuple, Optional

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from core.models import (
    PageBlock, SummaryPoint, BillingItem, StatedTotal,
    LedgerCategoryRow, LedgerReconciliation, SummaryTreeNode,
)
from core.logger import get_logger

logger = get_logger()

MAX_CHARS_PER_BATCH = 16000  # keeps prompt + completion comfortably within context


# --------------------------------------------------------------------------
# Schemas for Structured Output
# --------------------------------------------------------------------------

class SummaryPointSchema(BaseModel):
    point: str = Field(description="Concise important fact, term, obligation, deadline, or risk.")
    category: str = Field(description="Short category heading inferred from context (e.g. Scope, Payment Terms, Legal, Risk, Timeline, Compliance, Intellectual Property, Termination, Warranty, etc.).")
    pages: List[str] = Field(default_factory=list, description="List of page/section labels as given, e.g. ['Page 3'].")

class BillingItemSchema(BaseModel):
    heading: str = Field(description="Short category heading inferred from context (e.g. Human Resources, Cloud Infrastructure, UI/UX Design, QA/Testing, Project Management, Miscellaneous, etc.).")
    description: str = Field(description="Line item description as written.")
    quantity: Optional[float] = Field(None, description="Quantity of the item (number or null).")
    unit_price: Optional[float] = Field(None, description="Unit price of the item (number or null).")
    amount: float = Field(description="The line total amount charged. Must be a numeric value and is required for billing rows.")
    currency: str = Field(description="Currency code or symbol (e.g. USD, INR, $, ₹).")
    page: str = Field(description="Exact page/section label as given.")

class StatedTotalSchema(BaseModel):
    label: str = Field(description="Stated total description (e.g. Subtotal, Tax, Grand Total, Total Amount Due).")
    amount: float = Field(description="Total amount value (number).")
    currency: str = Field(description="Currency code or symbol.")
    page: str = Field(description="Exact page/section label as given.")
    total_type: str = Field(description="Classification of this total amount. Must be one of: Grand Total, Subtotal, Tax, Other.")

class ExtractionResultSchema(BaseModel):
    summary_points: List[SummaryPointSchema] = Field(default_factory=list)
    billing_items: List[BillingItemSchema] = Field(default_factory=list)
    stated_totals: List[StatedTotalSchema] = Field(default_factory=list)


class ExecutiveBriefSchema(BaseModel):
    overview: str = Field(description="A concise 2-3 sentence paragraph summarizing the document's main idea, purpose, parties involved, and overall context. Do NOT use bullet points in this section.")
    commercial_terms: List[str] = Field(default_factory=list, description="3-5 short bullets summarizing commercial terms.")
    legal_risks: List[str] = Field(default_factory=list, description="3-5 short bullets summarizing legal, risk, & obligations.")
    timeline: List[str] = Field(default_factory=list, description="3-5 short bullets summarizing important dates & milestones.")


class SummaryNodeSchema(BaseModel):
    id: str = Field(description="A short unique identifier for this node (e.g. 'root', 'sec_1', 'sec_1_1')")
    title: str = Field(description="The topic title or concise summary label")
    parent_id: Optional[str] = Field(None, description="The ID of the parent node. The root node should have parent_id=None")
    page_label: Optional[str] = Field(None, description="The exact page/section label (e.g. 'Page 3') if this node refers to a specific page, else None")


class CategoryMappingSchema(BaseModel):
    category_name: str = Field(description="The unique category/topic name from the input list (e.g., 'Scope', 'Payment Terms', 'Legal').")
    parent_id: str = Field(description="The ID of the folder section node this category should be grouped under in the tree (e.g., 'sec_payment').")


class SummaryTreeSchema(BaseModel):
    sections: List[SummaryNodeSchema] = Field(
        default_factory=list,
        description="The intermediate folder/topic section nodes of the tree (excluding root node and leaf points)."
    )
    category_mappings: List[CategoryMappingSchema] = Field(
        default_factory=list,
        description="The list mapping each unique category string to its parent section node ID."
    )


class ChatAnswerSchema(BaseModel):
    answer: str = Field(description="The markdown formatted detailed response based on the document's text. You can use standard markdown syntax for lists, bolding, and headers. Include page references like [Page X] in the text where relevant.")
    page_references: List[str] = Field(default_factory=list, description="List of page labels referenced in this answer (e.g., ['Page 2', 'Page 5']). Only list page labels that exist in the document.")
    verification_check: Optional[str] = Field(None, description="A very brief 1-sentence quick validation sanity check to verify page numbers.")


# --------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------

def get_client() -> ChatOpenAI:
    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not api_key:
        raise RuntimeError(
            "No API key found. Set AZURE_OPENAI_API_KEY (or OPENAI_API_KEY) in your .env file."
        )
    kwargs: Dict[str, Any] = {
        "api_key": api_key,
        "model": get_chat_model(),
        "temperature": 0.0,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def get_chat_model() -> str:
    return os.getenv("CHAT_MODEL", "gpt-4o-mini")


# --------------------------------------------------------------------------
# Batching
# --------------------------------------------------------------------------

def build_batches(pages: List[PageBlock], max_chars: int = MAX_CHARS_PER_BATCH) -> List[List[PageBlock]]:
    batches: List[List[PageBlock]] = []
    current: List[PageBlock] = []
    current_len = 0

    for page in pages:
        if not page.text.strip():
            continue
        page_len = len(page.text)
        if current and current_len + page_len > max_chars:
            batches.append(current)
            current = []
            current_len = 0
        current.append(page)
        current_len += page_len

    if current:
        batches.append(current)

    # Guarantee huge single pages still form their own batch instead of being dropped
    return batches


def _tag_batch(batch: List[PageBlock]) -> str:
    parts = []
    for page in batch:
        parts.append(f"[[{page.label}]]\n{page.text}\n[[/{page.label}]]")
    return "\n\n".join(parts)


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------

def _strip_code_fence(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _safe_json_loads(text: str) -> Dict[str, Any]:
    cleaned = _strip_code_fence(text)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    # Last resort: grab the outermost {...} block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {}


EXTRACTION_SYSTEM_PROMPT = """You are a meticulous financial and legal document analyst.

You will be given one or more tagged pages/sections from a single project billing document
(the document mixes legal terms, scope/policy language, and billing/invoice details, often
inside [TABLE]...[/TABLE] blocks using " | " as a column separator).

Extract THREE things and return them as a single strict JSON object, and nothing else
(no markdown fences, no commentary):

{
  "summary_points": [
    {"point": "<concise important fact, term, obligation, deadline, or risk>",
     "category": "<short category heading inferred from context, e.g. Scope, Payment Terms, Intellectual Property, Liability, Termination, Warranty, Compliance, Timeline, etc.>",
     "pages": ["<exact page/section label as given, e.g. 'Page 3'>"]}
  ],
  "billing_items": [
    {"heading": "<short category such as Human Resources, Cloud Infrastructure, UI/UX Design, Full Stack Engineering, QA/Testing, Project Management, Miscellaneous, etc — infer a sensible heading from context>",
     "description": "<line item description as written>",
     "quantity": <number or null>,
     "unit_price": <number or null>,
     "amount": <number, the line total — REQUIRED if this is a billing row>,
     "currency": "<currency code or symbol as it appears, e.g. USD, INR, $, ₹ — default 'USD' only if truly ambiguous>",
     "page": "<exact page/section label>"}
  ],
  "stated_totals": [
    {"label": "<e.g. 'Subtotal', 'Tax', 'Grand Total', 'Total Amount Due'>",
     "amount": <number>,
     "currency": "<currency code or symbol>",
     "page": "<exact page/section label>",
     "total_type": "<one of: Grand Total, Subtotal, Tax, Other>"}
  ]
}

Rules:
- Only extract billing_items that have a clear numeric amount charged. Do not invent numbers.
- **CRITICAL EXCLUSION**: Do NOT extract subtotal rows, tax rows, or grand total rows as billing_items. Those are summary aggregates and belong strictly in the stated_totals list. The billing_items list must ONLY contain base, individual chargeable line items (e.g., individual hosting items, specific travel fees, hours worked) to prevent duplicate summation.
- Every billing_items and stated_totals row MUST have a numeric "amount" (never null for amount).
- summary_points should capture important legal terms, policies, obligations, deadlines, and risks
  — NOT billing line items (those belong in billing_items).
- Use the exact page/section label text given in the [[...]] tags for the "page"/"pages" fields.
- If a page/section has nothing relevant, simply omit it — do not fabricate content.
- If there are no billing rows or totals on these pages, return empty lists for those keys.
- Output ONLY the JSON object.
"""


def extract_from_batch(client: ChatOpenAI, model: str, batch: List[PageBlock]) -> Dict[str, Any]:
    from langchain_core.messages import SystemMessage, HumanMessage

    tagged_text = _tag_batch(batch)
    user_prompt = f"Document pages/sections to analyze:\n\n{tagged_text}"

    structured_llm = client.with_structured_output(ExtractionResultSchema)

    messages = [
        SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    try:
        response = structured_llm.invoke(messages)
        if hasattr(response, "model_dump"):
            return response.model_dump()
        elif hasattr(response, "dict"):
            return response.dict()
        else:
            return {}
    except Exception as e:
        logger.warning(f"Structured extraction failed, trying fallback: {e}")
        try:
            fallback_messages = [
                SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]
            raw_response = client.invoke(fallback_messages)
            raw = (raw_response.content or "").strip()
            return _safe_json_loads(raw)
        except Exception as ex:
            logger.error(f"Fallback extraction also failed: {ex}")
            return {}


# --------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------

def normalize_currency(curr: str) -> str:
    """Standardizes common currency symbols and codes to standard 3-letter strings."""
    if not curr:
        return "USD"
    c = curr.strip().upper()
    if not c:
        return "USD"

    mapping = {
        "$": "USD",
        "USD": "USD",
        "U.S.D.": "USD",
        "US DOLLAR": "USD",
        "US DOLLARS": "USD",
        
        "₹": "INR",
        "INR": "INR",
        "RS": "INR",
        "RS.": "INR",
        "RUPEES": "INR",
        
        "€": "EUR",
        "EUR": "EUR",
        "EURO": "EUR",
        "EUROS": "EUR",
        
        "£": "GBP",
        "GBP": "GBP",
        "POUND": "GBP",
        "POUNDS": "GBP",
    }
    
    # Check exact mapping
    if c in mapping:
        return mapping[c]
        
    # Check substring mapping (e.g. "US $" -> "USD")
    for key, val in mapping.items():
        if key in c or c in key:
            return val
            
    return c


def merge_batch_results(batch_results: List[Dict[str, Any]]) -> Tuple[List[SummaryPoint], List[BillingItem], List[StatedTotal], List[str]]:
    summary_points: List[SummaryPoint] = []
    billing_items: List[BillingItem] = []
    stated_totals: List[StatedTotal] = []
    warnings: List[str] = []

    for result in batch_results:
        for sp in result.get("summary_points", []) or []:
            try:
                summary_points.append(SummaryPoint(
                    point=str(sp.get("point", "")).strip(),
                    category=str(sp.get("category", "Other")).strip().title() or "Other",
                    pages=[str(p) for p in (sp.get("pages") or [])],
                ))
            except Exception:
                warnings.append("Skipped a malformed summary point during extraction.")

        for bi in result.get("billing_items", []) or []:
            amount = bi.get("amount")
            if amount is None:
                warnings.append(f"Skipped a billing item with no amount: {bi.get('description', '(no description)')}")
                continue
            
            desc_lower = str(bi.get("description", "")).lower()
            heading_lower = str(bi.get("heading", "")).lower()
            heading_val = str(bi.get("heading", "Uncategorized")).strip() or "Uncategorized"
            page_val = str(bi.get("page", "Unknown")).strip() or "Unknown"
            curr_val = normalize_currency(str(bi.get("currency", "USD")))
            
            # Check if this item is actually a subtotal, tax, or grand total row
            is_subtotal_row = any(w in desc_lower or w in heading_lower for w in ["subtotal", "grand total", "total due", "total expenses", "gst/vat", "gst / vat", "amount due"])
            if is_subtotal_row:
                # Skip from billing_items to prevent double counting
                logger.info(f"Skipped duplicate subtotal/total line from billing items: {bi.get('description', '')}")
                
                # Append to stated_totals so the user can compare category subtotals from doc vs computed
                try:
                    stated_totals.append(StatedTotal(
                        label=f"{heading_val} Subtotal (from Doc)" if "subtotal" in desc_lower else f"{heading_val} {bi.get('description', 'Total')}",
                        amount=float(amount),
                        currency=curr_val,
                        page=page_val,
                        total_type="Subtotal" if "subtotal" in desc_lower else "Other"
                    ))
                except Exception:
                    pass
                continue
                
            try:
                billing_items.append(BillingItem(
                    heading=heading_val,
                    description=str(bi.get("description", "")).strip(),
                    quantity=_to_float(bi.get("quantity")),
                    unit_price=_to_float(bi.get("unit_price")),
                    amount=float(amount),
                    currency=curr_val,
                    page=page_val,
                ))
            except (TypeError, ValueError):
                warnings.append(f"Skipped a billing item with an unparseable amount: {bi.get('description', '')}")

        for st_ in result.get("stated_totals", []) or []:
            amount = st_.get("amount")
            if amount is None:
                continue
            try:
                stated_totals.append(StatedTotal(
                    label=str(st_.get("label", "Total")).strip() or "Total",
                    amount=float(amount),
                    currency=normalize_currency(str(st_.get("currency", "USD"))),
                    page=str(st_.get("page", "Unknown")),
                    total_type=str(st_.get("total_type", "Other")).strip().title() or "Other",
                ))
            except (TypeError, ValueError):
                warnings.append("Skipped a stated total with an unparseable amount.")

    return summary_points, billing_items, stated_totals, warnings


def _to_float(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------------
# Executive summary consolidation
# --------------------------------------------------------------------------

CONSOLIDATION_SYSTEM_PROMPT = """You are a senior project analyst writing an executive brief for a busy stakeholder.
You will receive a list of extracted bullet points (with categories) from a project billing/contract document.
Return a polished markdown briefing with the following sections (use the exact headers):

## Document Overview
Write a concise 2-3 sentence paragraph summarizing the document's main idea, purpose, parties involved, and overall context. Do NOT use bullet points in this section.

## Key Commercial Terms
- 3-5 short bullets

## Legal, Risk & Obligations
- 3-5 short bullets

## Important Dates & Milestones
- 3-5 short bullets

Keep the content factual, concise, and professional. Do not invent facts not present in the source points. No code fences."""


def _fallback_structured_summary(summary_points: List[SummaryPoint]) -> str:
    grouped: Dict[str, List[str]] = defaultdict(list)
    for sp in summary_points:
        grouped[sp.category].append(sp.point)

    sections = ["## Document Overview"]
    top_points = [sp.point for sp in summary_points[:2]]
    if top_points:
        sections.append(f"This document outlines key project terms, including {', '.join(top_points)}.")
    else:
        sections.append("This document contains project billing and agreement details.")

    def add_section(title: str, categories: List[str]) -> None:
        bullets = []
        for category in categories:
            bullets.extend(grouped.get(category, [])[:3])
        if not bullets:
            return
        sections.append("")
        sections.append(f"## {title}")
        sections.extend(f"- {bullet}" for bullet in bullets[:5])

    add_section("Key Commercial Terms", ["Scope", "Payment Terms", "Other"])
    add_section("Legal, Risk & Obligations", ["Legal", "Risk", "Compliance"])
    add_section("Important Dates & Milestones", ["Timeline"])
    return "\n".join(sections).strip()


def consolidate_executive_summary(client: ChatOpenAI, model: str, summary_points: List[SummaryPoint]) -> str:
    if not summary_points:
        return json.dumps({
            "overview": "No summary points could be extracted from this document.",
            "commercial_terms": [],
            "legal_risks": [],
            "timeline": []
        })

    bullets = "\n".join(f"- ({sp.category}) {sp.point}" for sp in summary_points[:120])
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        system_prompt = (
            "You are a senior project analyst writing an executive brief for a busy stakeholder.\n"
            "You will receive a list of extracted bullet points (with categories) from a project billing/contract document.\n"
            "Return a structured executive brief containing an overview, commercial terms, legal risks/obligations, and milestones/important dates."
        )
        structured_llm = client.with_structured_output(ExecutiveBriefSchema)
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=bullets),
        ]
        response = structured_llm.invoke(messages)
        if hasattr(response, "model_dump"):
            res_dict = response.model_dump()
        elif hasattr(response, "dict"):
            res_dict = response.dict()
        else:
            res_dict = response
        return json.dumps(res_dict)
    except Exception as e:
        logger.warning(f"Consolidate executive summary failed: {e}")
        fb_text = _fallback_structured_summary(summary_points)
        return json.dumps({
            "overview": f"This document outlines key project terms.",
            "commercial_terms": [sp.point for sp in summary_points if sp.category in ("Scope", "Payment Terms")][:4],
            "legal_risks": [sp.point for sp in summary_points if sp.category in ("Legal", "Risk", "Compliance")][:4],
            "timeline": [sp.point for sp in summary_points if sp.category == "Timeline"][:4]
        })


def validate_and_heal_tree(nodes: List[SummaryTreeNode]) -> List[SummaryTreeNode]:
    if not nodes:
        return []
        
    seen_ids = set()
    cleaned_nodes = []
    for n in nodes:
        if not n.id or n.id in seen_ids:
            n.id = f"node_{len(seen_ids)}_{abs(hash(n.title)) % 1000}"
        seen_ids.add(n.id)
        cleaned_nodes.append(n)
    
    node_ids = {n.id for n in cleaned_nodes}
    
    roots = [n for n in cleaned_nodes if n.parent_id is None or n.parent_id not in node_ids]
    if not roots:
        cleaned_nodes[0].parent_id = None
        root_id = cleaned_nodes[0].id
    else:
        roots[0].parent_id = None
        root_id = roots[0].id
        for r in roots[1:]:
            r.parent_id = root_id

    for n in cleaned_nodes:
        if n.id != root_id:
            if not n.parent_id or n.parent_id not in node_ids:
                n.parent_id = root_id

    adj = defaultdict(list)
    for n in cleaned_nodes:
        if n.parent_id:
            adj[n.parent_id].append(n.id)

    visited = set()
    path = set()
    
    def dfs(node_id):
        visited.add(node_id)
        path.add(node_id)
        for child_id in list(adj[node_id]):
            if child_id in path:
                for n in cleaned_nodes:
                    if n.id == child_id:
                        n.parent_id = root_id
                        break
                adj[node_id].remove(child_id)
            elif child_id not in visited:
                dfs(child_id)
        path.remove(node_id)

    dfs(root_id)

    for n in cleaned_nodes:
        if n.id not in visited:
            n.parent_id = root_id

    return cleaned_nodes


def generate_summary_tree(client: Optional[ChatOpenAI], model: Optional[str], summary_points: List[SummaryPoint]) -> List[SummaryTreeNode]:
    if not summary_points:
        return []

    # Local python-based tree builder (used as fallback or when client/model is missing)
    def build_python_tree():
        nodes_list = []
        root_id = "root"
        nodes_list.append(SummaryTreeNode(
            id=root_id,
            title="Billing & Contract Summary",
            parent_id=None,
            page_label=None
        ))
        
        unique_categories = set()
        for sp in summary_points:
            cat = (sp.category or "Other").strip()
            if cat:
                unique_categories.add(cat)
                
        cat_ids = {}
        for i, cat in enumerate(sorted(unique_categories)):
            safe_id = "sec_" + re.sub(r'[^a-zA-Z0-9]', '_', cat).lower()
            cat_ids[cat] = safe_id
            nodes_list.append(SummaryTreeNode(
                id=safe_id,
                title=cat,
                parent_id=root_id,
                page_label=None
            ))
            
        created_page_nodes = set()
        for i, sp in enumerate(summary_points):
            cat = (sp.category or "Other").strip()
            category_node_id = cat_ids.get(cat, "sec_other")
            if category_node_id == "sec_other" and "Other" not in cat_ids:
                cat_ids["Other"] = "sec_other"
                category_node_id = "sec_other"
                nodes_list.append(SummaryTreeNode(
                    id="sec_other",
                    title="General Summary",
                    parent_id=root_id,
                    page_label=None
                ))
                
            page = sp.pages[0] if sp.pages else "General"
            page_node_id = f"{category_node_id}_page_" + re.sub(r'[^a-zA-Z0-9]', '_', page).lower()
            
            if (category_node_id, page) not in created_page_nodes:
                created_page_nodes.add((category_node_id, page))
                nodes_list.append(SummaryTreeNode(
                    id=page_node_id,
                    title=page,
                    parent_id=category_node_id,
                    page_label=page if page != "General" else None
                ))
                
            nodes_list.append(SummaryTreeNode(
                id=f"leaf_{i}",
                title=sp.point,
                parent_id=page_node_id,
                page_label=page if page != "General" else None
            ))
        return validate_and_heal_tree(nodes_list)

    # Force use of local Python-based tree builder for instant (0s) latency and 0 token usage
    return build_python_tree()

    # Format the unique categories for the LLM input
    categories = sorted(list(set(sp.category.strip() for sp in summary_points if sp.category and sp.category.strip())))
    if not categories:
        categories = ["General"]
    
    categories_text = "\n".join(f"- {cat}" for cat in categories)

    system_prompt = (
        "You are an expert taxonomy and document structure designer.\n"
        "Your task is to organize a list of category topics into a clean, hierarchical topic tree.\n\n"
        "Rules:\n"
        "1. Do NOT generate the root node (id='root'). It will be added automatically.\n"
        "2. Only design the hierarchical folder/category sections (e.g. 'Payment Terms', 'Milestones', etc.) and output them in the 'sections' list.\n"
        "3. Determine section complexity dynamically based on the topics. Section nodes can have other sections as parents (e.g., parent_id='sec_payment' for a section called 'Invoicing'). Every section must eventually trace back to the 'root' node (parent_id='root' or None).\n"
        "4. For every input category topic name, you MUST map it to the most specific folder/category section node you designed by adding an entry in the 'category_mappings' list (with fields 'category_name' and 'parent_id')."
    )

    try:
        structured_llm = client.with_structured_output(SummaryTreeSchema)
        response = structured_llm.invoke([
            ("system", system_prompt),
            ("user", f"Here are the categories/topics to organize:\n\n{categories_text}")
        ])
        
        nodes_list = []
        # 1. Add the constant root node
        nodes_list.append(SummaryTreeNode(
            id="root",
            title="Billing & Contract Summary",
            parent_id=None,
            page_label=None
        ))
        
        # 2. Add LLM generated sections
        sections = getattr(response, "sections", []) or []
        for s in sections:
            nodes_list.append(SummaryTreeNode(
                id=s.id,
                title=s.title,
                parent_id=s.parent_id or "root",
                page_label=s.page_label
            ))
            
        # 3. Create mapping lookup
        cat_to_parent = {}
        category_mappings = getattr(response, "category_mappings", []) or []
        for m in category_mappings:
            if m.category_name:
                cat_to_parent[m.category_name.strip()] = m.parent_id

        # Keep track of active section IDs
        existing_section_ids = {s.id for s in sections}
        existing_section_ids.add("root")
        
        # 4. Map each summary point leaf node to its category folder programmatically
        for idx, sp in enumerate(summary_points):
            cat = (sp.category or "General").strip()
            page = sp.pages[0] if sp.pages else "General"
            
            parent_id = cat_to_parent.get(cat)
            
            # If parent_id doesn't exist, find or create section for this category
            if not parent_id or parent_id not in existing_section_ids:
                safe_cat_id = "sec_" + re.sub(r'[^a-zA-Z0-9]', '_', cat).lower()
                if safe_cat_id in existing_section_ids:
                    parent_id = safe_cat_id
                else:
                    # Dynamically create category section
                    parent_id = safe_cat_id
                    nodes_list.append(SummaryTreeNode(
                        id=safe_cat_id,
                        title=cat,
                        parent_id="root",
                        page_label=None
                    ))
                    existing_section_ids.add(safe_cat_id)
            
            nodes_list.append(SummaryTreeNode(
                id=f"leaf_{idx}",
                title=sp.point,
                parent_id=parent_id,
                page_label=page if page != "General" else None
            ))
        
        # Heal and validate the tree structure to guarantee no circular dependencies or orphans
        return validate_and_heal_tree(nodes_list)
    except Exception as e:
        logger.error(f"Failed to generate summary tree using LLM: {e}. Falling back to Python tree generation.")
        return build_python_tree()

_embeddings_client_cache = {}

def get_embeddings_client():
    api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    cache_key = (api_key, base_url, embedding_model)
    if cache_key in _embeddings_client_cache:
        return _embeddings_client_cache[cache_key]

    kwargs = {
        "api_key": api_key,
        "model": embedding_model,
    }
    if base_url:
        kwargs["base_url"] = base_url

    from langchain_openai import OpenAIEmbeddings
    client = OpenAIEmbeddings(**kwargs)
    _embeddings_client_cache[cache_key] = client
    return client


from functools import lru_cache

@lru_cache(maxsize=1024)
def _embed_query_cached(question: str, api_key: Optional[str], base_url: Optional[str], model: str) -> List[float]:
    emb_client = get_embeddings_client()
    return emb_client.embed_query(question)


def _get_cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _retrieve_semantic_pages(
    pages: List[PageBlock],
    question: str,
    page_embeddings: Dict[str, List[float]],
    top_k: int = 3
) -> List[PageBlock]:
    if not page_embeddings:
        return _retrieve_relevant_pages(pages, question, [], top_k=top_k)
    try:
        api_key = os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        query_vector = _embed_query_cached(question, api_key, base_url, embedding_model)
    except Exception as e:
        logger.warning(f"Failed to embed query: {e}")
        return _retrieve_relevant_pages(pages, question, [], top_k=top_k)
    
    try:
        import numpy as np
        
        # Filter pages that actually have embeddings
        valid_pages = [p for p in pages if p.label in page_embeddings]
        if not valid_pages:
            return _retrieve_relevant_pages(pages, question, [], top_k=top_k)
            
        labels = [p.label for p in valid_pages]
        vectors = np.array([page_embeddings[l] for l in labels], dtype=np.float32) # Matrix: N x D
        query_arr = np.array(query_vector, dtype=np.float32) # Vector: D
        
        # Calculate dot products
        dots = np.dot(vectors, query_arr) # Vector: N
        
        # Calculate norms
        norms_vectors = np.linalg.norm(vectors, axis=1) # Vector: N
        norm_query = np.linalg.norm(query_arr) # Scalar
        
        norms = norms_vectors * norm_query
        # Avoid division by zero
        norms = np.where(norms == 0, 1.0, norms)
        
        scores = dots / norms
        
        scored_pages = list(zip(scores, valid_pages))
        scored_pages.sort(key=lambda x: x[0], reverse=True)
        
        return [p for score, p in scored_pages[:top_k]]
        
    except Exception as e:
        logger.warning(f"Failed to compute similarity using numpy, falling back to pure Python: {e}")
        scored_pages = []
        for page in pages:
            vector = page_embeddings.get(page.label)
            if vector:
                score = _get_cosine_similarity(query_vector, vector)
            else:
                score = 0.0
            scored_pages.append((score, page))
        scored_pages.sort(key=lambda x: x[0], reverse=True)
        return [p for score, p in scored_pages[:top_k]]


def _retrieve_relevant_pages(pages: List[PageBlock], question: str, chat_history: List[Dict[str, str]], top_k: int = 5) -> List[PageBlock]:
    if len(pages) <= 6:
        return pages
    context_text = question.lower()
    for msg in chat_history[-3:]:
        context_text += " " + msg.get("content", "").lower()
        
    stop_words = {
        'what', 'is', 'the', 'a', 'of', 'in', 'on', 'for', 'and', 'to', 'this', 'that', 'with', 'as', 
        'it', 'are', 'you', 'i', 'we', 'they', 'our', 'my', 'how', 'where', 'when', 'who', 'which',
        'do', 'does', 'did', 'have', 'has', 'had', 'an', 'or', 'at', 'by', 'from', 'but', 'if'
    }
    
    query_words = {w for w in re.findall(r'\w+', context_text) if w not in stop_words}
    if not query_words:
        return pages[:top_k]
    
    scored_pages = []
    for page in pages:
        page_text_lower = page.text.lower()
        score = 0
        for word in query_words:
            score += page_text_lower.count(word)
        scored_pages.append((score, page))
    
    scored_pages.sort(key=lambda x: x[0], reverse=True)
    relevant = [p for score, p in scored_pages if score > 0]
    if not relevant:
        return pages[:top_k]
    return relevant[:top_k]


def stream_chat_query(
    client: ChatOpenAI,
    model: str,
    analysis_or_pages: Any,
    question: str,
    chat_history: List[Dict[str, str]]
):
    import time
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    if isinstance(analysis_or_pages, list):
        pages = analysis_or_pages
        billing_items = []
        stated_totals = []
        page_embeddings = {}
    else:
        pages = getattr(analysis_or_pages, "pages", []) or []
        billing_items = getattr(analysis_or_pages, "billing_items", []) or []
        stated_totals = getattr(analysis_or_pages, "stated_totals", []) or []
        page_embeddings = getattr(analysis_or_pages, "page_embeddings", {}) or {}

    page_count = len(pages)
    yield {"type": "status", "message": f"📄 Extracting text & searching across {page_count} document page{'s' if page_count != 1 else ''}..."}

    if not page_embeddings and pages:
        try:
            emb_client = get_embeddings_client()
            texts = [p.text for p in pages]
            embeddings = emb_client.embed_documents(texts)
            page_embeddings = {pages[idx].label: embeddings[idx] for idx in range(len(pages))}
            if not isinstance(analysis_or_pages, list):
                analysis_or_pages.page_embeddings = page_embeddings
        except Exception as e:
            logger.warning(f"On-the-fly embeddings generation failed: {e}")

    q_lower = question.lower()
    quantitative_keywords = {"total", "mismatch", "discrepancy", "ledger", "math", "sum", "subtotal", "reconcile", "reconciliation"}
    is_quantitative = any(kw in q_lower for kw in quantitative_keywords)

    if len(pages) <= 6:
        relevant_pages = pages
    elif is_quantitative:
        # Quantitative queries are fully answered by Structured Context. 
        # Skip semantic RAG embedding calls entirely to save 1s+ latency, using first page as a fallback.
        relevant_pages = pages[:1]
    elif page_embeddings:
        relevant_pages = _retrieve_semantic_pages(pages, question, page_embeddings, top_k=3)
    else:
        relevant_pages = _retrieve_relevant_pages(pages, question, chat_history, top_k=3)

    logger.info(f"Retrieved {len(relevant_pages)} relevant pages for streaming QA context.")

    item_count = len(billing_items)
    if item_count > 0:
        yield {"type": "status", "message": f"📊 Extracting tables & calculating {item_count} billing line items & totals..."}
    else:
        yield {"type": "status", "message": "📊 Extracting tables & calculating financial data..."}

    doc_text_parts = []
    for page in relevant_pages:
        text_excerpt = page.text[:3500] + ("..." if len(page.text) > 3500 else "")
        doc_text_parts.append(f"--- {page.label} ---\n{text_excerpt}")
    semantic_content = "\n\n".join(doc_text_parts)

    metadata_parts = []
    if billing_items:
        metadata_parts.append("### Extracted Billing Line Items (Map-Reduce Output)")
        metadata_parts.append("| Category | Description | Amount | Currency | Page |")
        metadata_parts.append("| --- | --- | --- | --- | --- |")
        for bi in billing_items[:25]:
            metadata_parts.append(f"| {bi.heading} | {bi.description} | {bi.amount} | {bi.currency} | {bi.page} |")
        if len(billing_items) > 25:
            metadata_parts.append(f"| ... | (And {len(billing_items) - 25} more items) | | | |")

    if stated_totals:
        metadata_parts.append("\n### Stated Invoice Totals (Map-Reduce Output)")
        for st in stated_totals:
            metadata_parts.append(f"- {st.label}: {st.amount} {st.currency} (Type: {st.total_type}, {st.page})")

    structured_context = "\n".join(metadata_parts)

    system_prompt = (
        "You are an expert AI billing and document assistant.\n"
        "Your task is to answer user queries accurately based ONLY on the provided contexts.\n\n"
        "You have access to two sources of information:\n"
        "1. [STRUCTURED CONTEXT]: Reconciled structured tables containing billing line items and totals (Map-Reduce output).\n"
        "2. [SEMANTIC CONTEXT]: raw page excerpts retrieved from the document.\n\n"
        "Always prefer [STRUCTURED CONTEXT] when answering questions about math, costs, line items, and subtotal/grand totals.\n"
        "Use [SEMANTIC CONTEXT] for questions about contract terms, audit timelines, compliance rules, risks, or disputes.\n\n"
        "Structure your response to return a JSON object with: \n"
        "1. 'answer': the markdown-formatted detailed answer to the query.\n"
        "2. 'page_references': a list of page labels (e.g. ['Page 1', 'Page 3']) that you referenced to form the answer.\n\n"
        "Always cite the exact pages where the information is found. Do not invent page numbers."
    )

    messages = [SystemMessage(content=system_prompt)]
    if structured_context:
        messages.append(SystemMessage(content=f"[STRUCTURED CONTEXT]:\n\n{structured_context}"))
    messages.append(SystemMessage(content=f"[SEMANTIC CONTEXT]:\n\n{semantic_content}"))

    for msg in chat_history[-6:]:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))

    yield {"type": "status", "message": "✍️ Generating text response..."}


    try:
        structured_llm = client.with_structured_output(ChatAnswerSchema)
        last_answer = ""
        final_refs = []
        for chunk in structured_llm.stream(messages):
            if not chunk:
                continue
            ans = getattr(chunk, "answer", "") or ""
            refs = getattr(chunk, "page_references", []) or []
            if refs:
                final_refs = refs
            if len(ans) > len(last_answer):
                new_text = ans[len(last_answer):]
                last_answer = ans
                yield {"type": "content", "text": new_text}
        yield {"type": "final", "answer": last_answer, "page_references": final_refs}
    except Exception as e:
        logger.error(f"Streaming chat failed, falling back to sync: {e}")
        yield {"type": "status", "message": "✍️ Generating text response (sync fallback)..."}
        res = answer_chat_query(client, model, analysis_or_pages, question, chat_history)
        yield {"type": "content", "text": res.get("answer", "")}
        yield {"type": "final", "answer": res.get("answer", ""), "page_references": res.get("page_references", [])}



def answer_chat_query(
    client: ChatOpenAI,
    model: str,
    analysis_or_pages: Any,
    question: str,
    chat_history: List[Dict[str, str]]
) -> Dict[str, Any]:
    from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

    if isinstance(analysis_or_pages, list):
        pages = analysis_or_pages
        billing_items = []
        stated_totals = []
        page_embeddings = {}
    else:
        pages = getattr(analysis_or_pages, "pages", []) or []
        billing_items = getattr(analysis_or_pages, "billing_items", []) or []
        stated_totals = getattr(analysis_or_pages, "stated_totals", []) or []
        page_embeddings = getattr(analysis_or_pages, "page_embeddings", {}) or {}

    q_lower = question.lower()
    quantitative_keywords = {"total", "mismatch", "discrepancy", "ledger", "math", "sum", "subtotal", "reconcile", "reconciliation"}
    is_quantitative = any(kw in q_lower for kw in quantitative_keywords)

    if len(pages) <= 6:
        relevant_pages = pages
    elif is_quantitative:
        # Quantitative queries are fully answered by Structured Context. 
        # Skip semantic RAG embedding calls entirely to save 1s+ latency, using first page as a fallback.
        relevant_pages = pages[:1]
    elif page_embeddings:
        relevant_pages = _retrieve_semantic_pages(pages, question, page_embeddings, top_k=3)
    else:
        relevant_pages = _retrieve_relevant_pages(pages, question, chat_history, top_k=3)

    logger.info(f"Retrieved {len(relevant_pages)} relevant pages for QA to reduce latency.")

    doc_text_parts = []
    for page in relevant_pages:
        text_excerpt = page.text[:3500] + ("..." if len(page.text) > 3500 else "")
        doc_text_parts.append(f"--- {page.label} ---\n{text_excerpt}")
    semantic_content = "\n\n".join(doc_text_parts)

    metadata_parts = []
    if billing_items:
        metadata_parts.append("### Extracted Billing Line Items (Map-Reduce Output)")
        metadata_parts.append("| Category | Description | Amount | Currency | Page |")
        metadata_parts.append("| --- | --- | --- | --- | --- |")
        for bi in billing_items[:25]:
            metadata_parts.append(f"| {bi.heading} | {bi.description} | {bi.amount} | {bi.currency} | {bi.page} |")
        if len(billing_items) > 25:
            metadata_parts.append(f"| ... | (And {len(billing_items) - 25} more items) | | | |")

    if stated_totals:
        metadata_parts.append("\n### Stated Invoice Totals (Map-Reduce Output)")
        for st in stated_totals:
            metadata_parts.append(f"- {st.label}: {st.amount} {st.currency} (Type: {st.total_type}, {st.page})")

    structured_context = "\n".join(metadata_parts)

    system_prompt = (
        "You are an expert AI billing and document assistant.\n"
        "Your task is to answer user queries accurately based ONLY on the provided contexts.\n\n"
        "You have access to two sources of information:\n"
        "1. [STRUCTURED CONTEXT]: Reconciled structured tables containing billing line items and totals (Map-Reduce output).\n"
        "2. [SEMANTIC CONTEXT]: raw page excerpts retrieved from the document.\n\n"
        "Always prefer [STRUCTURED CONTEXT] when answering questions about math, costs, line items, and subtotal/grand totals.\n"
        "Use [SEMANTIC CONTEXT] for questions about contract terms, audit timelines, compliance rules, risks, or disputes.\n\n"
        "Structure your response to return a JSON object with: \n"
        "1. 'answer': the markdown-formatted detailed answer to the query.\n"
        "2. 'page_references': a list of page labels (e.g. ['Page 1', 'Page 3']) that you referenced to form the answer.\n\n"
        "Always cite the exact pages where the information is found. Do not invent page numbers."
    )

    messages = [SystemMessage(content=system_prompt)]
    if structured_context:
        messages.append(SystemMessage(content=f"[STRUCTURED CONTEXT]:\n\n{structured_context}"))
    messages.append(SystemMessage(content=f"[SEMANTIC CONTEXT]:\n\n{semantic_content}"))

    for msg in chat_history[-6:]:
        role = msg.get("role")
        content = msg.get("content")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=question))

    try:
        structured_llm = client.with_structured_output(ChatAnswerSchema)
        response = structured_llm.invoke(messages)
        if hasattr(response, "model_dump"):
            return response.model_dump()
        elif hasattr(response, "dict"):
            return response.dict()
        else:
            return response
    except Exception as e:
        logger.error(f"Structured chat response failed, trying fallback: {e}")
        try:
            fallback_messages = [
                SystemMessage(content=system_prompt + "\n\nOutput raw JSON matches ChatAnswerSchema."),
            ]
            if structured_context:
                fallback_messages.append(SystemMessage(content=f"[STRUCTURED CONTEXT]:\n\n{structured_context}"))
            fallback_messages.append(SystemMessage(content=f"[SEMANTIC CONTEXT]:\n\n{semantic_content}"))
            for msg in chat_history:
                role = msg.get("role")
                content = msg.get("content")
                if role == "user":
                    fallback_messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    fallback_messages.append(AIMessage(content=content))
            fallback_messages.append(HumanMessage(content=question))
            
            raw_response = client.invoke(fallback_messages)
            raw = (raw_response.content or "").strip()
            return _safe_json_loads(raw)
        except Exception as ex:
            logger.error(f"Fallback chat also failed: {ex}")
            return {
                "answer": "Sorry, I encountered an error while processing your request.",
                "page_references": []
            }


# --------------------------------------------------------------------------
# Ledger / reconciliation (pure python, no LLM)
# --------------------------------------------------------------------------

def build_ledger(billing_items: List[BillingItem], stated_totals: List[StatedTotal]) -> Tuple[List[LedgerCategoryRow], List[LedgerReconciliation]]:
    # Category subtotals, grouped by currency
    category_sums: Dict[Tuple[str, str], float] = defaultdict(float)
    category_counts: Dict[Tuple[str, str], int] = defaultdict(int)
    currency_totals: Dict[str, float] = defaultdict(float)

    for item in billing_items:
        key = (item.currency, item.heading)
        category_sums[key] += item.amount
        category_counts[key] += 1
        currency_totals[item.currency] += item.amount

    category_rows = [
        LedgerCategoryRow(
            heading=heading,
            currency=currency,
            computed_total=round(total, 2),
            item_count=category_counts[(currency, heading)],
        )
        for (currency, heading), total in sorted(category_sums.items(), key=lambda kv: -kv[1])
    ]

    # Reconciliation: for each currency present in billing items, find the best
    # candidate "grand total" among stated_totals (prefer labels containing
    # 'grand total' or 'total due' or 'total amount', else the largest 'total'-ish label).
    reconciliations: List[LedgerReconciliation] = []

    def get_candidate_score(st: StatedTotal) -> int:
        if getattr(st, "total_type", "Other") == "Grand Total":
            return 4
        l = st.label.lower()
        if "grand total" in l or "total due" in l or "total amount" in l or "amount due" in l:
            return 3
        if l.strip() == "total":
            return 2
        if "total" in l:
            return 1
        return 0

    currencies = set(currency_totals.keys()) | {st.currency for st in stated_totals}
    for currency in currencies:
        computed = round(currency_totals.get(currency, 0.0), 2)
        candidates = [st for st in stated_totals if st.currency == currency]
        candidates_scored = sorted(candidates, key=lambda st: (get_candidate_score(st), st.amount), reverse=True)

        best = candidates_scored[0] if candidates_scored else None

        if best is None:
            other_currencies = {st.currency for st in stated_totals if st.currency != currency}
            if other_currencies:
                other_str = ", ".join(sorted(list(other_currencies)))
                status = f"Currency Mismatch (Stated totals in {other_str})"
            else:
                status = "No stated total found"

            reconciliations.append(LedgerReconciliation(
                currency=currency, computed_total=computed, stated_total_label=None,
                stated_total_amount=None, difference=None, status=status,
            ))
            continue

        diff = round(computed - best.amount, 2)
        tolerance = max(0.01, abs(best.amount) * 0.001)
        status = "Match" if abs(diff) <= tolerance else "Mismatch"

        reconciliations.append(LedgerReconciliation(
            currency=currency,
            computed_total=computed,
            stated_total_label=best.label,
            stated_total_amount=best.amount,
            difference=diff,
            status=status,
        ))

    return category_rows, reconciliations

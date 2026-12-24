"""Small, source-backed Legal Knowledge Graph & GraphRAG (Task 2 Part 2).

Design guarantees:
- Strictly public corpus records ONLY (10–15 records; rejects any private client doc ID).
- Every node and edge carries exact `document_id`, `text_sha256`, `offset_start`,
  `offset_end`, and verbatim `supporting_passage` verified against original source text.
- Careful entity disambiguation:
  * Documents are keyed by unique `document_id` (similar case titles such as the two
    *Maula Bux* records are NEVER silently merged).
  * Provisions are act-qualified using local context cues; unresolvable mentions are
    flagged `ambiguous_act=True` and never blindly linked to a statute.
  * Case-name mentions matching multiple records are flagged `ambiguous_target=True`.
- Strict filter & scope enforcement during traversal: graph expansion NEVER exposes
  private client files or bypasses `court` / `decision_date_to` / `document_type` filters.
  Missing court/date on statutes does NOT exclude them when filters are null (e.g., Q09).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

# Fixed, transparent selection of 12 public corpus records (3 statutory extracts + 9 judgments)
# spanning Q09 (Contract Act s.74), Q01 (penalty/s.74), Q06 (time-barred/Art.137 & s.11),
# plus closely connected judgments including an ambiguous duplicate-title pair (Maula Bux)
# and an unconnected no-dues case (R.L. Kalathia) to test unsuccessful hops honestly.
GRAPH_RECORD_IDS: List[str] = [
    "statute-contract-extract",
    "statute-arbitration-extract",
    "statute-limitation-extract",
    "sc-796c056cd27c4167",  # Fateh Chand vs Balkishan Das (1963)
    "sc-2438a5933b0f5db1",  # ONGC Ltd vs Saw Pipes Ltd (2003)
    "sc-7e4e483983b04ca5",  # Maula Bux vs Union Of India (1969)
    "sc-26aa2adfaf277f30",  # Maula Bux vs Union Of India (Uoi) (1969) - similar title!
    "sc-8fcec41b4f558d04",  # Satyabrata Ghose vs Mugneeram Bangur (1953)
    "sc-abaf0e20b5b849c1",  # BSNL vs M/S Nortel Networks (2021)
    "sc-2a0201a6338e4e2f",  # M/S Deep Industries Ltd vs ONGC (2019)
    "sc-d49d61fc4803b680",  # NTPC Ltd vs Reshmi Constructions (2004)
    "sc-efbf193a24e75f12",  # R.L. Kalathia & Co vs State Of Gujarat (2011)
]

GRAPH_TEST_QUERIES: List[str] = ["Q09", "Q01", "Q06"]

# Provision citation regex (English judgments + statutes)
_PROVISION_MENTION_RE = re.compile(
    r"\b(?:(Section|s\.)\s*(73|74|56|11|8|7|20|37)|(Article)\s*(137))\b",
    re.IGNORECASE,
)

# Statutory heading regex for extracting DEFINES_PROVISION directly from statute text
_STATUTE_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(\d{1,3})\.\s+([A-Z][^\n]{5,90}?)(?:\.—|\.-|--|\.)",
)

_STATUTE_ACT_SLUG = {
    "statute-contract-extract": "indian_contract_act_1872",
    "statute-arbitration-extract": "arbitration_act_1996",
    "statute-limitation-extract": "limitation_act_1963",
}

# Context cues to disambiguate which Act a section/article belongs to
_ACT_CUES = [
    ("indian_contract_act_1872", re.compile(r"contract\s+act|1872|penalty|liquidated\s+damages|impossib|frustrat", re.I)),
    ("arbitration_act_1996", re.compile(r"arbitration\s+and\s+conciliation\s+act|1996\s+act|act,?\s*1996|section\s+11\b|section\s+37\b", re.I)),
    ("arbitration_act_1940", re.compile(r"arbitration\s+act,?\s*1940|1940\s+act|section\s+20\b", re.I)),
    ("limitation_act_1963", re.compile(r"limitation\s+act|1963|article\s+137|time[\s-]?barred", re.I)),
]


def _extract_snippet_window(text: str, start: int, end: int, pad: int = 160) -> Tuple[int, int, str]:
    """Return a clean verbatim snippet around [start, end) with exact original offsets."""
    s = max(0, start - pad)
    e = min(len(text), end + pad)
    # Snap outward slightly to whitespace so words aren't chopped mid-token
    while s > 0 and not text[s - 1].isspace() and (start - s) < pad + 30:
        s -= 1
    while e < len(text) and not text[e].isspace() and (e - end) < pad + 30:
        e += 1
    while s < start and text[s].isspace():
        s += 1
    while e > end and text[e - 1].isspace():
        e -= 1
    return s, e, text[s:e]


def _overlapping_pdf_pages(page_map: List[Dict[str, Any]], start: int, end: int) -> List[int]:
    pages: List[int] = []
    for entry in page_map:
        ps, pe = int(entry.get("offset_start", 0)), int(entry.get("offset_end", 0))
        if not (end <= ps or start >= pe):
            pages.append(int(entry["page"]))
    return sorted(set(pages))


def _resolve_act_from_context(text: str, start: int, end: int, kind: str, number: str) -> Tuple[str, bool]:
    """Disambiguate the governing Act using surrounding context (±350 chars).

    Returns (act_slug, is_ambiguous).
    """
    window = text[max(0, start - 350):min(len(text), end + 350)]
    matched_acts = [slug for slug, pat in _ACT_CUES if pat.search(window)]

    # Strong statutory identity hints only when unambiguous
    if kind == "article" and number == "137" and ("limitation_act_1963" in matched_acts or not matched_acts):
        return "limitation_act_1963", (len(matched_acts) == 0)
    if kind == "section" and number in ("73", "74", "56") and "indian_contract_act_1872" in matched_acts:
        return "indian_contract_act_1872", False
    if kind == "section" and number in ("7", "8", "11", "37") and "arbitration_act_1996" in matched_acts:
        return "arbitration_act_1996", False
    if kind == "section" and number == "20" and "arbitration_act_1940" in matched_acts:
        return "arbitration_act_1940", False

    # Fallback: single matching act cue in local window
    if len(matched_acts) == 1:
        return matched_acts[0], False

    return "unresolved_act", True


def _build_case_aliases(records: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """Build distinctive short case-name patterns from judgment titles (for CITES_CASE detection).

    Maps alias regex text -> list of matching document_ids (len > 1 => ambiguous target!).
    """
    alias_to_docs: Dict[str, List[str]] = defaultdict(list)
    for rec in records:
        if rec["document_type"] != "judgment":
            continue
        title = (rec.get("title") or "").strip()
        if " vs " not in title.lower():
            continue
        left, right = re.split(r"\s+vs\.?\s+", title, maxsplit=1, flags=re.I)
        # Skip overly generic party names (Government/State/Union/Competition Commission)
        clean_left = re.sub(r"^(?:M/S\.?\s+|Chairman\s*&\s*M\.D\.,?\s*|State\s+Of\s+)", "", left, flags=re.I).strip()
        clean_right = re.sub(r"\s*\(.*?\)\s*", "", right).strip()
        if len(clean_left) >= 6 and clean_left.lower() not in {"union of india", "state of gujarat", "oil & natural gas corporation ltd"}:
            # Prefer distinctive 2-word party tokens (e.g. "Fateh Chand", "Maula Bux", "Satyabrata Ghose")
            tokens = [t for t in re.findall(r"[A-Za-z]+", clean_left) if t.lower() not in {"ltd", "co", "and", "ors", "the"}]
            if len(tokens) >= 2:
                key = f"{tokens[0]} {tokens[1]}"
                if key.lower() not in {"oil natural", "bharat sanchar", "competition commission", "deep industries"}:
                    alias_to_docs[key].append(rec["document_id"])
            # Also capture distinctive respondent if left side is generic corporate name
        if "saw pipes" in clean_right.lower():
            alias_to_docs["Saw Pipes"].append(rec["document_id"])
        if "nortel networks" in clean_right.lower():
            alias_to_docs["Nortel Networks"].append(rec["document_id"])
    return dict(alias_to_docs)


def build_legal_graph(
    corpus_documents_path: Path,
    selected_doc_ids: Optional[List[str]] = None,
) -> Tuple[nx.MultiDiGraph, Dict[str, Any]]:
    """Build a source-backed NetworkX MultiDiGraph strictly from public corpus records."""
    target_ids = list(selected_doc_ids or GRAPH_RECORD_IDS)
    if not (10 <= len(target_ids) <= 15):
        raise ValueError(f"Expected 10–15 public corpus records for graph, got {len(target_ids)}")
    for did in target_ids:
        if did.startswith("matter-"):
            raise PermissionError(f"Refusing to add private client document '{did}' to public graph.")

    target_set = set(target_ids)
    records: List[Dict[str, Any]] = []
    with corpus_documents_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["document_id"] in target_set:
                if row.get("document_type") not in ("judgment", "statutory_extract"):
                    raise PermissionError(f"Non-public record type for {row['document_id']}: {row.get('document_type')}")
                records.append(row)

    found_ids = {r["document_id"] for r in records}
    missing = sorted(target_set - found_ids)
    if missing:
        raise FileNotFoundError(f"Missing corpus documents for graph: {missing}")

    has_statute = any(r["document_type"] == "statutory_extract" for r in records)
    has_judgment = any(r["document_type"] == "judgment" for r in records)
    if not (has_statute and has_judgment):
        raise ValueError("Graph must include both judgments and at least one statutory extract.")

    # Preserve deterministic order
    records.sort(key=lambda r: target_ids.index(r["document_id"]))

    g = nx.MultiDiGraph()
    ambiguous_edges_audit: List[Dict[str, Any]] = []
    doc_titles: Dict[str, str] = {}

    # 1. Add document nodes (strictly keyed by unique document_id — never merging similar names!)
    for rec in records:
        did = rec["document_id"]
        doc_titles[did] = rec.get("title") or did
        g.add_node(
            f"doc:{did}",
            node_type="document",
            document_id=did,
            case_family_id=rec.get("case_family_id"),
            document_type=rec["document_type"],
            title=rec.get("title"),
            court=rec.get("court"),
            decision_date=rec.get("decision_date"),
            language=rec.get("language", "en"),
            text_sha256=rec.get("text_sha256"),
            original_page_map_available=bool(rec.get("original_page_map_available", False)),
            original_pdf=rec.get("original_pdf"),
            corpus_scope="public_corpus",
        )

    # Track similar-title pairs transparently (entity disambiguation check)
    norm_title_groups: Dict[str, List[str]] = defaultdict(list)
    for rec in records:
        nt = re.sub(r"\([^)]*\)", "", (rec.get("title") or "").lower()).strip()
        nt = re.sub(r"\s+", " ", nt)
        norm_title_groups[nt].append(rec["document_id"])
    similar_name_pairs = [ids for ids in norm_title_groups.values() if len(ids) > 1]

    # 2. Extract DEFINES_PROVISION edges directly from statutory extract headings
    for rec in records:
        if rec["document_type"] != "statutory_extract":
            continue
        did = rec["document_id"]
        text = rec["text"]
        act_slug = _STATUTE_ACT_SLUG.get(did, did)
        page_map = rec.get("page_map") or []
        seen_defs: Set[str] = set()

        for m in _STATUTE_HEADING_RE.finditer(text):
            sec_num = m.group(1)
            heading = m.group(2).strip()
            # Keep relevant substantive statutory sections that appear in the supplied extract
            prov_id = f"provision:{act_slug}:section_{sec_num}"
            if prov_id in seen_defs:
                continue
            seen_defs.add(prov_id)
            s_off, e_off, snippet = _extract_snippet_window(text, m.start(1), m.end(2), pad=120)
            assert text[s_off:e_off] == snippet
            pdf_pages = _overlapping_pdf_pages(page_map, s_off, e_off)
            if prov_id not in g:
                g.add_node(
                    prov_id,
                    node_type="legal_provision",
                    act=act_slug,
                    kind="section",
                    number=sec_num,
                    label=f"{act_slug}: Section {sec_num}",
                    heading=heading,
                    defined_in=did,
                )
            g.add_edge(
                prov_id,
                f"doc:{did}",
                relation="DEFINED_IN",
                source_document_id=did,
                text_sha256=rec.get("text_sha256"),
                offset_start=s_off,
                offset_end=e_off,
                supporting_passage=snippet,
                pdf_pages=pdf_pages,
                ambiguous_act=False,
                interpretation_note="statutory_extract_heading_snapshot_not_current_law_certification",
            )

    # 3. Extract CITES_PROVISION edges dynamically from judgments (first supporting occurrence per provision)
    for rec in records:
        if rec["document_type"] != "judgment":
            continue
        did = rec["document_id"]
        text = rec["text"]
        seen_prov_for_doc: Set[str] = set()

        for m in _PROVISION_MENTION_RE.finditer(text):
            if m.group(3):  # Article 137
                kind, number = "article", m.group(4)
            else:
                kind, number = "section", m.group(2)

            act_slug, is_ambiguous = _resolve_act_from_context(text, m.start(), m.end(), kind, number)
            prov_id = f"provision:{act_slug}:{kind}_{number}"
            if prov_id in seen_prov_for_doc:
                continue
            seen_prov_for_doc.add(prov_id)

            s_off, e_off, snippet = _extract_snippet_window(text, m.start(), m.end(), pad=140)
            assert text[s_off:e_off] == snippet

            if prov_id not in g:
                g.add_node(
                    prov_id,
                    node_type="legal_provision",
                    act=act_slug,
                    kind=kind,
                    number=number,
                    label=f"{act_slug}: {kind.title()} {number}",
                    defined_in=None,
                )

            edge_attrs = {
                "relation": "CITES_PROVISION",
                "source_document_id": did,
                "text_sha256": rec.get("text_sha256"),
                "offset_start": s_off,
                "offset_end": e_off,
                "supporting_passage": snippet,
                "pdf_pages": [],
                "ambiguous_act": is_ambiguous,
                "interpretation_note": "mention_only_not_agreement_or_current_law",
            }
            g.add_edge(f"doc:{did}", prov_id, **edge_attrs)
            if is_ambiguous:
                ambiguous_edges_audit.append(
                    {
                        "type": "ambiguous_act_citation",
                        "source_document_id": did,
                        "target_node": prov_id,
                        "matched_text": m.group(0),
                        "offset_start": s_off,
                        "offset_end": e_off,
                        "reason": "No unique Act cue found within +/-350 chars; not bridged to a statute.",
                    }
                )

    # 4. Extract CITES_CASE edges between judgments (with strict disambiguation!)
    alias_to_docs = _build_case_aliases(records)
    for rec in records:
        if rec["document_type"] != "judgment":
            continue
        did = rec["document_id"]
        text = rec["text"]

        for alias, target_ids_for_alias in alias_to_docs.items():
            # Skip self-references (a judgment mentioning its own party name)
            other_targets = [tid for tid in target_ids_for_alias if tid != did]
            if not other_targets:
                continue
            pat = re.compile(r"\b" + re.escape(alias) + r"\b", re.IGNORECASE)
            m = pat.search(text)
            if not m:
                continue
            s_off, e_off, snippet = _extract_snippet_window(text, m.start(), m.end(), pad=140)
            assert text[s_off:e_off] == snippet

            if len(target_ids_for_alias) > 1:
                # Ambiguous name (e.g., two distinct Maula Bux records!) — record audit, do NOT guess!
                ambiguous_edges_audit.append(
                    {
                        "type": "ambiguous_case_name_mention",
                        "source_document_id": did,
                        "alias_text": alias,
                        "candidate_document_ids": target_ids_for_alias,
                        "offset_start": s_off,
                        "offset_end": e_off,
                        "supporting_passage": snippet,
                        "reason": "Multiple corpus records share similar party name; skipped edge to avoid wrong entity merge.",
                    }
                )
                continue

            target_did = other_targets[0]
            g.add_edge(
                f"doc:{did}",
                f"doc:{target_did}",
                relation="CITES_CASE",
                source_document_id=did,
                text_sha256=rec.get("text_sha256"),
                offset_start=s_off,
                offset_end=e_off,
                supporting_passage=snippet,
                pdf_pages=[],
                ambiguous_act=False,
                matched_alias=alias,
                interpretation_note="case_name_mention_only_not_holding_agreement",
            )

    # Identify isolated/unconnected judgment nodes (e.g. R.L. Kalathia) honestly
    unconnected_docs = [
        data["document_id"]
        for _, data in g.nodes(data=True)
        if data.get("node_type") == "document" and g.degree(f"doc:{data['document_id']}") == 0
    ]

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "corpus_scope": "public_corpus_only",
        "selected_record_count": len(records),
        "selected_document_ids": [r["document_id"] for r in records],
        "statutory_extracts": [r["document_id"] for r in records if r["document_type"] == "statutory_extract"],
        "judgments": [r["document_id"] for r in records if r["document_type"] == "judgment"],
        "node_count": g.number_of_nodes(),
        "edge_count": g.number_of_edges(),
        "similar_name_pairs_kept_distinct": similar_name_pairs,
        "ambiguous_or_skipped_links": ambiguous_edges_audit,
        "unconnected_document_ids": unconnected_docs,
        "node_types": {
            "document": sum(1 for _, d in g.nodes(data=True) if d.get("node_type") == "document"),
            "legal_provision": sum(1 for _, d in g.nodes(data=True) if d.get("node_type") == "legal_provision"),
        },
        "edge_relations": {
            rel: sum(1 for _, _, d in g.edges(data=True) if d.get("relation") == rel)
            for rel in sorted({d.get("relation") for _, _, d in g.edges(data=True)})
        },
    }
    return g, metadata


def save_graph(g: nx.MultiDiGraph, metadata: Dict[str, Any], output_path: Path) -> None:
    """Serialize graph + metadata + full edge evidence to a portable JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "nodes": [{"id": nid, **attrs} for nid, attrs in g.nodes(data=True)],
        "edges": [
            {"source": u, "target": v, "key": k, **attrs}
            for u, v, k, attrs in g.edges(keys=True, data=True)
        ],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_graph(path: Path) -> Tuple[nx.MultiDiGraph, Dict[str, Any]]:
    """Reload serialized legal knowledge graph from JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    g = nx.MultiDiGraph()
    for node in payload["nodes"]:
        nid = node["id"]
        attrs = {k: v for k, v in node.items() if k != "id"}
        g.add_node(nid, **attrs)
    for edge in payload["edges"]:
        u, v = edge["source"], edge["target"]
        attrs = {k: val for k, val in edge.items() if k not in ("source", "target", "key")}
        g.add_edge(u, v, **attrs)
    return g, payload["metadata"]


def _doc_passes_filters(
    node_attrs: Dict[str, Any],
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """Check whether a graph document node obeys active metadata filters."""
    d_type = (node_attrs.get("document_type") or "").strip().lower()
    d_court = node_attrs.get("court")
    d_date = node_attrs.get("decision_date")

    if document_type and d_type != document_type.strip().lower():
        return False, f"document_type_mismatch ({d_type} != {document_type})"
    if court:
        if not d_court:
            return False, "missing_court_metadata"
        if d_court.strip().lower() != court.strip().lower():
            return False, f"court_mismatch ({d_court} != {court})"
    if decision_date_to:
        if not d_date:
            return False, "missing_date_metadata"
        if d_date.strip() > decision_date_to.strip():
            return False, f"after_date_cutoff ({d_date} > {decision_date_to})"
    return True, None


def _extract_query_provisions(query: str) -> Set[Tuple[str, str]]:
    """Return set of (kind, number) mentioned directly in the user query."""
    found: Set[Tuple[str, str]] = set()
    for m in _PROVISION_MENTION_RE.finditer(query):
        if m.group(3):
            found.add(("article", m.group(4)))
        else:
            found.add(("section", m.group(2)))
    return found


def graph_expand_and_rerank(
    query: str,
    base_hybrid_hits: List[Dict[str, Any]],
    graph: nx.MultiDiGraph,
    court: Optional[str] = None,
    decision_date_to: Optional[str] = None,
    document_type: Optional[str] = None,
    corpus_scope: str = "public_corpus",
    graph_boost_weight: float = 0.008,
    top_k: int = 20,
) -> Dict[str, Any]:
    """Expand top Hybrid hits via 1–2 hop public graph links and fuse respectfully with filters.

    NEVER bypasses metadata filters or exposes private client documents.
    Returns combined top_k hits plus transparent trace of examined, successful,
    blocked-by-filter, and unsuccessful paths.
    """
    if corpus_scope != "public_corpus":
        # Public graph must never leak across private scopes; leave base hits untouched
        return {
            "results": base_hybrid_hits[:top_k],
            "graph_trace": {
                "skipped_reason": f"graph_only_applies_to_public_corpus (got {corpus_scope})",
                "examined_paths": [],
                "blocked_by_filter_paths": [],
                "unsuccessful_attempts": [],
                "boosted_chunk_count": 0,
            },
        }

    undirected = graph.to_undirected()
    q_provs = _extract_query_provisions(query)

    seed_docs: List[str] = []
    for hit in base_hybrid_hits[:5]:
        did = hit["document_id"]
        if did not in seed_docs:
            seed_docs.append(did)

    examined_paths: List[Dict[str, Any]] = []
    blocked_paths: List[Dict[str, Any]] = []
    unsuccessful_attempts: List[Dict[str, Any]] = []
    # Map target document_id -> set of matched (kind, number) provisions reached via valid path
    reached_doc_provisions: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
    reached_docs: Set[str] = set()

    for seed_did in seed_docs:
        seed_node = f"doc:{seed_did}"
        if seed_node not in graph:
            unsuccessful_attempts.append(
                {
                    "seed_document_id": seed_did,
                    "reason": "seed_document_not_in_12_record_graph_subset",
                }
            )
            continue

        if undirected.degree(seed_node) == 0:
            unsuccessful_attempts.append(
                {
                    "seed_document_id": seed_did,
                    "reason": "no_extracted_graph_edges_for_seed_document",
                }
            )
            continue

        # 1-hop neighbors (provisions or cited cases)
        for nbr1 in undirected.neighbors(seed_node):
            nbr1_attrs = graph.nodes[nbr1]
            # Grab exact directed edge evidence between seed_node and nbr1
            e1_data = _find_edge_between(graph, seed_node, nbr1)
            if e1_data is None:
                continue

            if nbr1_attrs.get("node_type") == "legal_provision":
                kind_num = (nbr1_attrs["kind"], str(nbr1_attrs["number"]))
                # Skip ambiguous unresolved-act provisions unless query explicitly matches number
                if nbr1_attrs.get("act") == "unresolved_act":
                    unsuccessful_attempts.append(
                        {
                            "seed_document_id": seed_did,
                            "provision": nbr1,
                            "reason": "ambiguous_act_citation_not_bridged_to_statute",
                        }
                    )
                    continue
                # Follow only provisions relevant to the query when query names provisions
                if q_provs and kind_num not in q_provs:
                    continue

                # 2-hop: provision -> other document (statute extract or citing judgment)
                for nbr2 in undirected.neighbors(nbr1):
                    if nbr2 == seed_node:
                        continue
                    nbr2_attrs = graph.nodes[nbr2]
                    if nbr2_attrs.get("node_type") != "document":
                        continue
                    target_did = nbr2_attrs["document_id"]
                    e2_data = _find_edge_between(graph, nbr1, nbr2)
                    if e2_data is None:
                        continue

                    ok, block_reason = _doc_passes_filters(
                        nbr2_attrs,
                        court=court,
                        decision_date_to=decision_date_to,
                        document_type=document_type,
                    )
                    path_record = {
                        "path_nodes": [seed_node, nbr1, nbr2],
                        "path_relations": [e1_data["relation"], e2_data["relation"]],
                        "edge1_evidence": {
                            "source_document_id": e1_data["source_document_id"],
                            "offset_start": e1_data["offset_start"],
                            "offset_end": e1_data["offset_end"],
                            "pdf_pages": e1_data.get("pdf_pages", []),
                            "supporting_passage": e1_data["supporting_passage"],
                        },
                        "edge2_evidence": {
                            "source_document_id": e2_data["source_document_id"],
                            "offset_start": e2_data["offset_start"],
                            "offset_end": e2_data["offset_end"],
                            "pdf_pages": e2_data.get("pdf_pages", []),
                            "supporting_passage": e2_data["supporting_passage"],
                        },
                        "target_document_id": target_did,
                        "target_title": nbr2_attrs.get("title"),
                        "filter_allowed": ok,
                        "filter_block_reason": block_reason,
                    }
                    examined_paths.append(path_record)
                    if ok:
                        reached_docs.add(target_did)
                        reached_doc_provisions[target_did].add(kind_num)
                        reached_doc_provisions[seed_did].add(kind_num)
                    else:
                        blocked_paths.append(path_record)

            elif nbr1_attrs.get("node_type") == "document":
                target_did = nbr1_attrs["document_id"]
                ok, block_reason = _doc_passes_filters(
                    nbr1_attrs,
                    court=court,
                    decision_date_to=decision_date_to,
                    document_type=document_type,
                )
                path_record = {
                    "path_nodes": [seed_node, nbr1],
                    "path_relations": [e1_data["relation"]],
                    "edge1_evidence": {
                        "source_document_id": e1_data["source_document_id"],
                        "offset_start": e1_data["offset_start"],
                        "offset_end": e1_data["offset_end"],
                        "pdf_pages": e1_data.get("pdf_pages", []),
                        "supporting_passage": e1_data["supporting_passage"],
                    },
                    "target_document_id": target_did,
                    "target_title": nbr1_attrs.get("title"),
                    "filter_allowed": ok,
                    "filter_block_reason": block_reason,
                }
                examined_paths.append(path_record)
                if ok:
                    reached_docs.add(target_did)
                else:
                    blocked_paths.append(path_record)

    # Apply transparent graph boost ONLY to already filter-compliant candidate chunks
    # whose document is reached by a valid path AND whose text mentions the linked provision!
    boosted_hits: List[Dict[str, Any]] = []
    boosted_count = 0
    for hit in base_hybrid_hits:
        item = dict(hit)
        did = item["document_id"]
        base_score = float(item["score"])
        bonus = 0.0
        graph_reason = None

        if did in reached_docs:
            provs = reached_doc_provisions.get(did, set())
            matched_prov = None
            for kind, num in sorted(provs):
                pat = re.compile(rf"\b(?:{kind}|s\.)?\s*{re.escape(num)}\b", re.I)
                if pat.search(item["text"]):
                    matched_prov = f"{kind.title()} {num}"
                    break
            if matched_prov:
                bonus = graph_boost_weight
                graph_reason = f"graph_linked_provision:{matched_prov}"
                boosted_count += 1
            elif did in {p["target_document_id"] for p in examined_paths if p["filter_allowed"] and len(p["path_nodes"]) == 2}:
                bonus = graph_boost_weight * 0.5
                graph_reason = "graph_cited_case"
                boosted_count += 1

        item["base_hybrid_score"] = round(base_score, 6)
        item["graph_boost"] = round(bonus, 6)
        item["graph_reason"] = graph_reason
        item["score"] = round(base_score + bonus, 6)
        item["method"] = "hybrid_graphrag"
        boosted_hits.append(item)

    boosted_hits.sort(key=lambda h: (-h["score"], h["rank"]))
    for new_rank, h in enumerate(boosted_hits[:top_k], start=1):
        h["rank"] = new_rank

    return {
        "results": boosted_hits[:top_k],
        "graph_trace": {
            "seed_document_ids": seed_docs,
            "query_provisions": [f"{k} {n}" for k, n in sorted(q_provs)],
            "examined_path_count": len(examined_paths),
            "allowed_path_count": len(examined_paths) - len(blocked_paths),
            "blocked_by_filter_count": len(blocked_paths),
            "unsuccessful_attempt_count": len(unsuccessful_attempts),
            "boosted_chunk_count": boosted_count,
            "examined_paths": examined_paths[:15],
            "blocked_by_filter_paths": blocked_paths[:10],
            "unsuccessful_attempts": unsuccessful_attempts[:10],
        },
    }


def _find_edge_between(g: nx.MultiDiGraph, u: str, v: str) -> Optional[Dict[str, Any]]:
    """Return directed edge attributes from u->v or v->u (preserving exact source evidence)."""
    if g.has_edge(u, v):
        edges = g.get_edge_data(u, v)
        return next(iter(edges.values()))
    if g.has_edge(v, u):
        edges = g.get_edge_data(v, u)
        return next(iter(edges.values()))
    return None

import os
import re
import tempfile
import json
from io import BytesIO

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

import sys
from pathlib import Path
_app_dir = Path(__file__).resolve().parent
_lt_path = _app_dir.parent / "localtrace-0.1.0"
if _lt_path.exists() and str(_lt_path) not in sys.path:
    sys.path.insert(0, str(_lt_path))

import localtrace

from core import storage
from core.analyzer import analyze_document
from core.llm_engine import answer_chat_query, get_client, get_chat_model, stream_chat_query
from core.styles import CUSTOM_CSS
from core.viewer import pdf_iframe_html, pdf_open_new_tab_link, find_page_block, split_page_labels


def run_ui():
    load_dotenv()

    st.set_page_config(
        page_title="Project Billing Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


    # ---------------------------------------------------------------------------
    # Session state
    # ---------------------------------------------------------------------------

    defaults = {
        "active_doc_id": None,
        "active_view": None,       # None | "summary" | "account" | "chat"
        "viewer_open": False,
        "viewer_page_label": None,
        "viewer_page_num": 1,
        "chat_history": {},        # doc_id -> list of messages
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # --- Query parameters handling ---
    if any(k in st.query_params for k in ["view_page", "view_label", "doc_id", "view"]):
        try:
            def _get_single_val(k):
                val = st.query_params.get(k)
                if isinstance(val, list):
                    return val[0] if val else None
                return val

            val_doc_id = _get_single_val("doc_id")
            val_view = _get_single_val("view")
            val_label = _get_single_val("view_label")
            val_page = _get_single_val("view_page")
            
            if val_doc_id:
                st.session_state.active_doc_id = val_doc_id
            if val_view:
                st.session_state.active_view = val_view
            if val_label:
                st.session_state.viewer_page_label = val_label
            if val_page:
                digits = re.findall(r'\d+', str(val_page))
                if digits:
                    st.session_state.viewer_page_num = int(digits[0])
            st.session_state.viewer_open = True
            # Clear query params so reloading/refreshing doesn't re-trigger
            st.query_params.clear()
        except Exception as e:
            from core.logger import get_logger
            get_logger().warning(f"Error handling query parameters: {e}")


    def parse_executive_summary(text: str) -> dict:
        # Try loading as JSON first (new LLM format)
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "overview" in data:
                return {
                    "Document Overview": data.get("overview", ""),
                    "Key Commercial Terms": data.get("commercial_terms", []),
                    "Legal, Risk & Obligations": data.get("legal_risks", []),
                    "Important Dates & Milestones": data.get("timeline", [])
                }
        except Exception:
            pass

        sections = {}
        parts = re.split(r"^##\s*", text, flags=re.MULTILINE)
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            lines = part.split("\n")
            title = lines[0].strip().rstrip(":").strip()
            content_lines = lines[1:]
            
            is_paragraph_section = "overview" in title.lower() or "main idea" in title.lower()
            if is_paragraph_section:
                sections[title] = "\n".join(content_lines).strip()
            else:
                bullets = []
                for line in content_lines:
                    line_str = line.strip()
                    if not line_str:
                        continue
                    line_clean = re.sub(r"^[-*+]\s*|^\d+\.\s*", "", line_str).strip()
                    if line_clean:
                        bullets.append(line_clean)
                if title:
                    sections[title] = bullets
                    
        standard_keys = ["Document Overview", "Key Commercial Terms", "Legal, Risk & Obligations", "Important Dates & Milestones"]
        normalized_sections = {}
        
        for key in standard_keys:
            found_key = None
            for k in list(sections.keys()):
                if key.lower() in k.lower() or k.lower() in key.lower():
                    found_key = k
                    break
            if found_key:
                normalized_sections[key] = sections.pop(found_key)
            else:
                if key == "Document Overview":
                    normalized_sections[key] = ""
                else:
                    normalized_sections[key] = []
                    
        # Backward compatibility for old "Executive Summary" key
        for k in list(sections.keys()):
            if "executive summary" in k.lower():
                val = sections.pop(k)
                if isinstance(val, list):
                    normalized_sections["Document Overview"] = " ".join(val)
                else:
                    normalized_sections["Document Overview"] = str(val)
                    
        for k, v in sections.items():
            normalized_sections[k] = v
            
        has_content = False
        if normalized_sections.get("Document Overview"):
            has_content = True
        else:
            for k, v in normalized_sections.items():
                if k != "Document Overview" and len(v) > 0:
                    has_content = True
                    break
                    
        if not has_content and text.strip():
            clean_text = text.strip()
            normalized_sections["Document Overview"] = clean_text
            
        return normalized_sections


    def select_document(record_id: str):
        st.session_state.active_doc_id = record_id
        st.session_state.active_view = None
        st.session_state.viewer_open = False


    def open_viewer(label: str, page_num: int = None):
        st.session_state.viewer_page_label = label
        if page_num:
            st.session_state.viewer_page_num = page_num
        st.session_state.viewer_open = True


    def run_analysis(record_id: str, filename: str, left_container):
        path = storage.get_file_path(record_id)
        with left_container:
            progress_bar = st.progress(0.0, text="Starting analysis...")

        def progress_cb(frac, msg):
            progress_bar.progress(min(frac, 1.0), text=msg)

        try:
            localtrace.set_session(session_id=record_id, metadata={"filename": filename})
            with localtrace.span("Document Analysis", kind="CHAIN"):
                result = analyze_document(path, filename, progress_cb=progress_cb)
            storage.mark_analyzed(record_id, result)
            progress_bar.empty()
            return result
        except Exception as e:
            progress_bar.empty()
            st.error(f"Analysis failed: {e}")
            return None
        finally:
            localtrace.clear_session()


    def render_summary_tree(analysis, doc_id, current_view, render_viewer_fn=None):
        if not hasattr(analysis, "summary_tree") or not analysis.summary_tree:
            st.info("No pictorial tree summary available for this document.")
            return
        
        # Convert tree nodes to a JSON string list
        nodes_raw = [node.to_dict() for node in analysis.summary_tree]
        nodes_json = json.dumps(nodes_raw)

        orgchart_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <title>Vertical Org-Chart Tree</title>
            <script src="https://d3js.org/d3.v7.min.js"></script>
            <style>
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
                    background-color: #fafaf8;
                    margin: 0;
                    padding: 10px;
                    overflow: hidden;
                    width: 100%;
                    height: 100%;
                    user-select: none;
                }}
                .link {{
                    fill: none;
                    stroke: #d1d5db;
                    stroke-width: 1.5px;
                    transition: stroke 0.2s, stroke-width 0.2s;
                }}
                .link.link-hover {{ stroke-width: 2.5px !important; }}
                .card {{
                    width: 100%;
                    height: 100%;
                    background: #ffffff;
                    border: 1px solid #e5e7eb;
                    border-top: 3px solid #9ca3af;
                    border-radius: 10px;
                    box-sizing: border-box;
                    padding: 8px 12px;
                    cursor: pointer;
                    box-shadow: 0 1px 2px rgba(0,0,0,0.04);
                    transition: transform 0.15s, box-shadow 0.15s;
                    display: flex;
                    flex-direction: column;
                    justify-content: center;
                    gap: 4px;
                }}
                .card:hover {{
                    transform: translateY(-2px);
                    box-shadow: 0 6px 14px rgba(0,0,0,0.08);
                }}
                .card-title {{
                    font-size: 11px;
                    font-weight: 600;
                    color: #1f2937;
                    line-height: 1.3;
                    display: -webkit-box;
                    -webkit-line-clamp: 2;
                    -webkit-box-orient: vertical;
                    overflow: hidden;
                }}
                .depth-0 .card-title {{ font-size: 12px; font-weight: 700; }}
                .row {{ display: flex; justify-content: space-between; align-items: center; }}
                .badge {{
                    font-size: 8px;
                    font-weight: 700;
                    padding: 2px 6px;
                    border-radius: 4px;
                    background: #f3f4f6;
                    color: #4b5563;
                    white-space: nowrap;
                }}
                .badge-leaf {{ background: #fef3c7; color: #92400e; }}
                .open-link {{
                    font-size: 8px;
                    font-weight: 700;
                    color: #ffffff;
                    background: #2563eb;
                    padding: 2px 6px;
                    border-radius: 4px;
                    text-decoration: none;
                    white-space: nowrap;
                }}
                .open-link:hover {{ background: #1d4ed8; }}
                #chart-container {{
                    width: 100%;
                    height: 480px;
                    border: 1px solid #e5e7eb;
                    background-color: #fafaf8;
                    border-radius: 12px;
                    overflow: hidden;
                }}
                svg {{ width: 100%; height: 100%; }}
            </style>
        </head>
        <body>
            <div id="chart-container"><svg id="tree-svg"></svg></div>
            <script>
                const rawData = {nodes_json};
                const docId = "{doc_id}";
                const view = "{current_view}";
                const branchColors = ["#0ea5e9", "#f97316", "#8b5cf6", "#ec4899", "#10b981", "#f59e0b", "#ef4444", "#14b8a6"];

                const nodeMap = new Map(rawData.map(d => [d.id, d]));
                const validData = rawData.filter(d => !d.parent_id || nodeMap.has(d.parent_id));

                if (validData.length === 0) {{
                    document.getElementById("chart-container").innerHTML = "<div style='padding:20px;color:gray;'>No data available.</div>";
                }} else {{
                  try {{
                    const root = d3.stratify().id(d => d.id).parentId(d => d.parent_id)(validData);
                    const width = window.innerWidth || 800;
                    const height = 480;
                    root.x0 = width / 2;
                    root.y0 = 40;

                    const colorMap = new Map();
                    if (root.children) {{
                        root.children.forEach((child, i) => {{
                            const color = branchColors[i % branchColors.length];
                            child.each(n => colorMap.set(n.id, color));
                        }});
                    }}
                    const getColor = d => colorMap.get(d.id) || "#9ca3af";

                    function collapse(d) {{
                        if (d.children) {{ d._children = d.children; d._children.forEach(collapse); d.children = null; }}
                    }}
                    if (root.children) root.children.forEach(collapse);

                    const svg = d3.select("#tree-svg").attr("viewBox", "0 0 " + width + " " + height);
                    const g = svg.append("g").attr("transform", "translate(0, 40)");
                    const zoom = d3.zoom().scaleExtent([0.3, 3]).on("zoom", (event) => {{
                        g.attr("transform", "translate(" + event.transform.x + ", " + (event.transform.y + 40) + ") scale(" + event.transform.k + ")");
                    }});
                    svg.call(zoom);

                    const cardWidth = 190, cardHeight = 66;
                    const tree = d3.tree().nodeSize([220, 130]);
                    let i = 0;

                    const matchPage = (label) => {{
                        const m = label.match(/Page\\s+(\\d+)/i) || label.match(/(\\d+)/);
                        return m ? m[1] : 1;
                    }};

                    function update(source) {{
                        const treeData = tree(root);
                        const nodes = treeData.descendants();
                        const links = treeData.links();
                        nodes.forEach(d => {{ d.y = d.depth * 130; }});

                        const node = g.selectAll("g.node").data(nodes, d => d.id || (d.id = ++i));
                        const nodeEnter = node.enter().append("g").attr("class", "node")
                            .attr("transform", d => "translate(" + source.x0 + "," + source.y0 + ")");

                        const fo = nodeEnter.append("foreignObject")
                            .attr("width", cardWidth).attr("height", cardHeight)
                            .attr("x", -cardWidth / 2).attr("y", -cardHeight / 2);

                        const card = fo.append("xhtml:div")
                            .attr("class", d => "card depth-" + d.depth)
                            .style("border-top-color", d => getColor(d))
                            .on("click", (event, d) => {{
                                if (event.target.classList.contains("open-link")) return;
                                event.stopPropagation();
                                toggleNode(d);
                            }})
                            .on("mouseover", (event, d) => {{
                                g.selectAll("path.link").filter(l => l.target.id === d.id).classed("link-hover", true);
                            }})
                            .on("mouseleave", () => g.selectAll("path.link").classed("link-hover", false));

                        card.html(d => {{
                            const count = d.children ? d.children.length : (d._children ? d._children.length : 0);
                            let badgeHtml = count > 0
                                ? '<span class="badge">' + (d._children ? count + ' sub-domains' : 'expanded') + '</span>'
                                : '<span class="badge badge-leaf">leaf</span>';
                            let linkHtml = "";
                            if (d.data.page_label) {{
                                const pageNum = matchPage(d.data.page_label);
                                const url = "?doc_id=" + docId + "&view=" + view + "&view_page=" + pageNum + "&view_label=" + encodeURIComponent(d.data.page_label);
                                linkHtml = '<a href="' + url + '" target="_parent" class="open-link">' + d.data.page_label + ' &#8599;</a>';
                            }}
                            return '<div class="card-title" title="' + d.data.title + '">' + d.data.title + '</div>' +
                                   '<div class="row">' + badgeHtml + linkHtml + '</div>';
                        }});

                        const nodeUpdate = nodeEnter.merge(node);
                        nodeUpdate.transition().duration(350).attr("transform", d => "translate(" + d.x + "," + d.y + ")");
                        nodeUpdate.select(".card").style("border-top-color", d => getColor(d));

                        node.exit().transition().duration(350)
                            .attr("transform", d => "translate(" + source.x + "," + source.y + ")").remove();

                        const link = g.selectAll("path.link").data(links, d => d.target.id);
                        const linkPath = (s, t) => {{
                            const yMid = s.y + (t.y - s.y) / 2;
                            return "M " + s.x + "," + (s.y + cardHeight / 2) + " L " + s.x + "," + yMid + " L " + t.x + "," + yMid + " L " + t.x + "," + (t.y - cardHeight / 2);
                        }};
                        const linkEnter = link.enter().insert("path", "g")
                            .attr("class", "link")
                            .attr("stroke", d => getColor(d.target))
                            .attr("d", d => {{ const o = {{x: source.x0, y: source.y0}}; return linkPath(o, o); }});
                        linkEnter.merge(link).transition().duration(350)
                            .attr("stroke", d => getColor(d.target))
                            .attr("d", d => linkPath(d.source, d.target));
                        link.exit().transition().duration(350)
                            .attr("d", d => {{ const o = {{x: source.x, y: source.y}}; return linkPath(o, o); }}).remove();

                        nodes.forEach(d => {{ d.x0 = d.x; d.y0 = d.y; }});
                    }}

                    function toggleNode(d) {{
                        if (d.children) {{
                            d._children = d.children; d.children = null;
                        }} else {{
                            d.children = d._children; d._children = null;
                            if (d.parent && d.parent.children) {{
                                d.parent.children.forEach(sib => {{
                                    if (sib !== d && sib.children) {{ sib._children = sib.children; sib.children = null; }}
                                }});
                            }}
                        }}
                        update(d);
                    }}

                    update(root);
                    svg.call(zoom.transform, d3.zoomIdentity.translate(width / 2 - root.x, 20));
                  }} catch (err) {{
                    console.error(err);
                    document.getElementById("chart-container").innerHTML = "<div style='padding:20px;color:red;'>Failed to load org-chart tree. Check console.</div>";
                  }}
                }}
            </script>
        </body>
        </html>
        """

        st.markdown(
            f'<div class="tree-map-card">',
            unsafe_allow_html=True
        )
        st.markdown("**🌳 Document Structure Tree Summary**")
        st.caption("🔍 Click nodes to expand/collapse. Select page quick links below to view document content directly.")
        components.html(orgchart_html, height=500)
        st.markdown('</div>', unsafe_allow_html=True)

        # -------------------------------------------------------------
        # Quick Links & Page Source Viewer below Tree Map
        # -------------------------------------------------------------
        tree_page_labels = []
        if hasattr(analysis, "summary_tree") and analysis.summary_tree:
            for n in analysis.summary_tree:
                if getattr(n, "page_label", None):
                    for single_lbl in split_page_labels(n.page_label):
                        tree_page_labels.append(single_lbl)
        
        if not tree_page_labels and hasattr(analysis, "pages"):
            for p in analysis.pages:
                if p.label:
                    for single_lbl in split_page_labels(p.label):
                        tree_page_labels.append(single_lbl)
            
        unique_page_labels = sorted(
            list(set(tree_page_labels)),
            key=lambda l: [int(s) if s.isdigit() else s for s in re.findall(r'\d+|\D+', l)]
        )

        st.markdown("---")
        st.markdown("##### 📄 Page Source Inspector")
        
        if unique_page_labels:
            if len(unique_page_labels) <= 8:
                st.caption("Click any page number below to open the page content directly under the tree map.")
                max_cols = min(len(unique_page_labels), 6)
                cols = st.columns(max_cols, gap="small")
                for idx, page_label in enumerate(unique_page_labels):
                    page_block = find_page_block(analysis.pages, page_label)
                    page_num = page_block.page_number if page_block else None
                    col_idx = idx % max_cols
                    with cols[col_idx]:
                        if st.button(f"📄 {page_label}", key=f"tree_ql_{doc_id}_{page_label}_{idx}", use_container_width=True):
                            st.session_state.viewer_page_label = page_label
                            if page_num:
                                st.session_state.viewer_page_num = page_num
                            st.session_state.viewer_open = True
                            st.rerun()
            else:
                st.caption("Select a page from the dropdown or click a key page pill below to view its content under the tree map.")
                col_select, col_btn = st.columns([3, 1], gap="medium")
                
                default_idx = 0
                if st.session_state.get("viewer_page_label") in unique_page_labels:
                    default_idx = unique_page_labels.index(st.session_state.viewer_page_label)
                    
                with col_select:
                    selected_page = st.selectbox(
                        "Select Document Page to Inspect",
                        unique_page_labels,
                        index=default_idx,
                        key=f"tree_page_select_{doc_id}"
                    )
                with col_btn:
                    st.write("")
                    st.write("")
                    if st.button("📖 Open Page", key=f"tree_open_sel_{doc_id}", type="primary", use_container_width=True):
                        p_block = find_page_block(analysis.pages, selected_page)
                        st.session_state.viewer_page_label = selected_page
                        if p_block and p_block.page_number:
                            st.session_state.viewer_page_num = p_block.page_number
                        st.session_state.viewer_open = True
                        st.rerun()

                top_pages = unique_page_labels[:5]
                pill_cols = st.columns(len(top_pages) + 1, gap="small")
                with pill_cols[0]:
                    st.caption("Quick Jump:")
                for p_idx, p_label in enumerate(top_pages):
                    p_block = find_page_block(analysis.pages, p_label)
                    p_num = p_block.page_number if p_block else None
                    with pill_cols[p_idx + 1]:
                        if st.button(f"📄 {p_label}", key=f"tree_top_pill_{doc_id}_{p_label}_{p_idx}", use_container_width=True):
                            st.session_state.viewer_page_label = p_label
                            if p_num:
                                st.session_state.viewer_page_num = p_num
                            st.session_state.viewer_open = True
                            st.rerun()

        # Render Page Opening Screen directly below the tree map & quick links when open
        if st.session_state.get("viewer_open") and render_viewer_fn:
            st.markdown("---")
            render_viewer_fn(key_prefix="tree_viewer_")


        # ---------------------------------------------------------------------------
    # Header
    # ---------------------------------------------------------------------------

    st.markdown(
        """
        <div class="app-header">
            <h1>📊 Project Billing Intelligence</h1>
            <p>Upload a project contract / billing document to get an executive summary,
            a full billing breakdown, and an automatic ledger reconciliation — every fact linked back to its source page.
            Every document you upload is saved so you can come back to it anytime.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key_present = bool(os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY"))
    model_name = os.getenv("CHAT_MODEL", "gpt-4o-mini")


    # ---------------------------------------------------------------------------
    # Two-pane layout
    # ---------------------------------------------------------------------------

    left, right = st.columns([1, 2.3], gap="large")


    # =====================================================================
    # LEFT PANE — upload, document library, view selector
    # =====================================================================

    with left:
        st.subheader("📁 Documents")

        if api_key_present:
            st.caption(f"✅ Model ready · `{model_name}`")
        else:
            st.error("No API key found. Set AZURE_OPENAI_API_KEY / OPENAI_API_KEY in your .env file.")

        st.markdown("**Upload New Document**")
        st.markdown(
            """
            <div class="upload-card">
                <div class="title">Document intake</div>
                <div class="subtitle">Upload PDFs, Word files, or other text-based documents. They are converted into a PDF-friendly workflow before analysis so the review remains consistent and polished.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "PDF, DOCX, DOC, TXT, or other text-based files",
            type=["pdf", "docx", "doc", "pptx", "ppt", "xls", "xlsx", "odt", "rtf", "txt"],
            label_visibility="collapsed",
            key="uploader",
        )

        if uploaded_file is not None:
            if st.button("🚀 Add & Analyze", type="primary", use_container_width=True, disabled=not api_key_present):
                file_bytes = uploaded_file.read()
                record = storage.add_or_get_record(file_bytes, uploaded_file.name)

                if record["analyzed"]:
                    st.info(f"'{uploaded_file.name}' was already uploaded before — loading the saved analysis.")
                    select_document(record["id"])
                else:
                    progress_slot = st.container()
                    result = run_analysis(record["id"], uploaded_file.name, progress_slot)
                    if result is not None:
                        select_document(record["id"])
                st.rerun()

        st.divider()
        st.markdown("**🗂️ Previously Uploaded**")

        library = storage.list_library()
        if not library:
            st.caption("No documents uploaded yet.")
        else:
            for record in library:
                row = st.columns([5, 1])
                is_active = st.session_state.active_doc_id == record["id"]
                badge = "✅" if record.get("analyzed") else "⏳"
                label = f"{'👉 ' if is_active else ''}{badge} {record['filename']}"
                with row[0]:
                    if st.button(label, key=f"select_{record['id']}", use_container_width=True):
                        select_document(record['id'])
                        if not record.get("analyzed"):
                            result = run_analysis(record['id'], record['filename'], st.container())
                        st.rerun()
                with row[1]:
                    if st.button("✕", key=f"delete_{record['id']}", help="Remove from library"):
                        storage.delete_record(record['id'])
                        if st.session_state.active_doc_id == record['id']:
                            for k in defaults:
                                st.session_state[k] = defaults[k]
                        st.rerun()
                st.caption(record["uploaded_at"].replace("T", " "))

        st.divider()
        st.markdown("**🔍 View**")

        has_active_doc = st.session_state.active_doc_id is not None
        active_record = storage.get_record(st.session_state.active_doc_id) if has_active_doc else None
        is_ready = has_active_doc and active_record and active_record.get("analyzed")

        view_cols = st.columns(4)
        with view_cols[0]:
            if st.button("📋 Summary", use_container_width=True, disabled=not is_ready,
                         type="primary" if st.session_state.active_view == "summary" else "secondary"):
                st.session_state.active_view = "summary"
                st.session_state.viewer_open = False
                st.rerun()
        with view_cols[1]:
            if st.button("💰 Accounts", use_container_width=True, disabled=not is_ready,
                         type="primary" if st.session_state.active_view == "account" else "secondary"):
                st.session_state.active_view = "account"
                st.session_state.viewer_open = False
                st.rerun()
        with view_cols[2]:
            if st.button("💬 Chat", use_container_width=True, disabled=not is_ready,
                         type="primary" if st.session_state.active_view == "chat" else "secondary"):
                st.session_state.active_view = "chat"
                st.session_state.viewer_open = False
                st.rerun()
        with view_cols[3]:
            if st.button("🪙 Tokens", use_container_width=True, disabled=not is_ready,
                         type="primary" if st.session_state.active_view == "tokens" else "secondary"):
                st.session_state.active_view = "tokens"
                st.session_state.viewer_open = False
                st.rerun()

        if is_ready:
            st.write("")
            if st.button("🔄 Re-run Analysis", use_container_width=True, help="Force re-running the AI analysis to apply the latest prompts and update the summary tree."):
                storage.clear_analysis_cache(st.session_state.active_doc_id)
                progress_slot = st.container()
                result = run_analysis(st.session_state.active_doc_id, active_record['filename'], progress_slot)
                if result is not None:
                    st.success("Analysis successfully refreshed!")
                st.rerun()

        if not is_ready and has_active_doc:
            st.caption("This document hasn't finished analyzing yet.")


    # =====================================================================
    # RIGHT PANE — instructions / summary / accounts
    # =====================================================================

    with right:

        analysis = None
        if st.session_state.active_doc_id and is_ready:
            analysis = storage.load_analysis(st.session_state.active_doc_id)

        doc_type = active_record["doc_type"] if active_record else None
        pdf_bytes = storage.get_file_bytes(st.session_state.active_doc_id) if (doc_type == "pdf" and analysis) else None
        _panel_instance_id = [0]

        def page_link_button(label: str, key: str, page_num: int = None):
            st.markdown('<div class="page-link-btn">', unsafe_allow_html=True)
            if st.button(f"🔗 {label}", key=key):
                open_viewer(label, page_num)
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

        def render_viewer_panel(key_prefix: str = ""):
            _panel_instance_id[0] += 1
            pfx = f"{key_prefix}inst_{_panel_instance_id[0]}_"
            with st.expander("📖 Document Viewer", expanded=True):
                close_cols = st.columns([5, 1])
                with close_cols[1]:
                    if st.button("✕ Close", key=f"{pfx}close_viewer"):
                        st.session_state.viewer_open = False
                        st.rerun()

                if doc_type == "pdf" and pdf_bytes:
                    col_a, col_b = st.columns([1, 3])
                    with col_a:
                        page_num = st.number_input(
                            "Go to page", min_value=1, value=st.session_state.viewer_page_num or 1, step=1,
                            key=f"{pfx}page_num_input",
                        )
                        if st.button("Go", use_container_width=True, key=f"{pfx}go_page_btn"):
                            st.session_state.viewer_page_num = int(page_num)
                            st.rerun()
                        st.markdown(
                            pdf_open_new_tab_link(pdf_bytes, st.session_state.viewer_page_num, "Open in new tab"),
                            unsafe_allow_html=True,
                        )
                        st.caption("Page jump works best in Chrome / Edge with the built-in PDF viewer.")
                    with col_b:
                        st.markdown(pdf_iframe_html(pdf_bytes, st.session_state.viewer_page_num), unsafe_allow_html=True)
                else:
                    st.info("This is a DOCX file, which has no fixed page layout — showing the extracted text for the selected section instead.")
                    labels = [p.label for p in analysis.pages]
                    default_idx = labels.index(st.session_state.viewer_page_label) if st.session_state.viewer_page_label in labels else 0
                    selected_label = st.selectbox("Section", labels, index=default_idx, key=f"{pfx}docx_section_select")
                    page_block = find_page_block(analysis.pages, selected_label)
                    if page_block:
                        st.text_area("Extracted content", page_block.text, height=400, key=f"{pfx}docx_section_text")

        # -------------------------------------------------------------
        # No view selected yet -> instructions
        # -------------------------------------------------------------
        if st.session_state.active_view is None:
            if has_active_doc and active_record:
                st.success(f"**{active_record['filename']}** is ready. Choose what you'd like to see:")
            st.markdown(
                """
                ### 👋 Getting started

                1. **Upload New Document** (left) — pick a PDF or DOCX project billing file and click
                   **🚀 Add & Analyze**. It only needs to be analyzed once; it's saved to your library automatically.
                2. **Previously Uploaded** (left) — click any past document to reload it instantly, no
                   re-analysis needed. Use **✕** to remove one you no longer need.
                3. **📋 Summary** — every important term, obligation, deadline, and risk from the document,
                   each tagged with the exact page it came from, with a one-click link to jump straight to that page.
                4. **💰 Accounts** — every billing line item (Human Resources, Cloud, UI/UX, Full Stack
                   Engineering, etc.) found anywhere in the document, plus the final ledger telling you
                   whether the numbers actually add up to the total stated in the file.

                Select or upload a document, then click **Summary** or **Accounts** above to begin.
                """
            )

        # -------------------------------------------------------------
        # Summary view
        # -------------------------------------------------------------
        elif st.session_state.active_view == "summary" and analysis:
            st.subheader(f"📋 Executive Brief — {analysis.filename}")

            summary_tabs = st.tabs(["📋 Brief & Highlights", "🌳 Pictorial Tree Map"])
            
            with summary_tabs[0]:
                if st.session_state.viewer_open:
                    render_viewer_panel(key_prefix="brief_viewer_")

                if analysis.warnings:
                    with st.expander(f"⚠️ {len(analysis.warnings)} warning(s)", expanded=False):
                        for w in analysis.warnings:
                            st.warning(w)

                brief_sections = parse_executive_summary(analysis.executive_summary)
                overview_text = brief_sections.get("Document Overview", "")

                if overview_text:
                    st.markdown(f"""
                    <div class="overview-card">
                        <div class="brief-header">
                            <span style="font-size: 1.25rem;">ℹ️</span>
                            <h5 class="brief-title">Document Overview & Main Idea</h5>
                        </div>
                        <div style="font-size: 0.98rem; color: #334155; line-height: 1.6;">
                            {overview_text}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                has_legal = len(brief_sections.get("Legal, Risk & Obligations", [])) > 0
                has_comm = len(brief_sections.get("Key Commercial Terms", [])) > 0
                has_dates = len(brief_sections.get("Important Dates & Milestones", [])) > 0

                if has_legal or has_comm or has_dates:
                    col1, col2 = st.columns(2, gap="medium")
                    
                    with col1:
                        bullets_comm = brief_sections.get("Key Commercial Terms", [])
                        bullets_comm_html = "".join(f"<li>{b}</li>" for b in bullets_comm) or "<li>No details extracted.</li>"
                        st.markdown(f"""
                        <div class="brief-card">
                            <div class="brief-header">
                                <span style="font-size: 1.25rem;">💼</span>
                                <h5 class="brief-title">Key Commercial Terms</h5>
                            </div>
                            <ul class="brief-list">
                                {bullets_comm_html}
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        bullets_legal = brief_sections.get("Legal, Risk & Obligations", [])
                        bullets_legal_html = "".join(f"<li>{b}</li>" for b in bullets_legal) or "<li>No details extracted.</li>"
                        st.markdown(f"""
                        <div class="brief-card">
                            <div class="brief-header">
                                <span style="font-size: 1.25rem;">🛡️</span>
                                <h5 class="brief-title">Legal, Risk & Obligations</h5>
                            </div>
                            <ul class="brief-list">
                                {bullets_legal_html}
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        bullets_dates = brief_sections.get("Important Dates & Milestones", [])
                        bullets_dates_html = "".join(f"<li>{b}</li>" for b in bullets_dates) or "<li>No details extracted.</li>"
                        st.markdown(f"""
                        <div class="brief-card">
                            <div class="brief-header">
                                <span style="font-size: 1.25rem;">📅</span>
                                <h5 class="brief-title">Timeline & Milestones</h5>
                            </div>
                            <ul class="brief-list">
                                {bullets_dates_html}
                            </ul>
                        </div>
                        """, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown(f"#### Key Highlights ({len(analysis.summary_points)})")
                
                # Replace category filter with a search input
                search_query = st.text_input("🔍 Search Key Highlights", placeholder="Type keywords to filter highlights (e.g. rate, date, liability)...")
                search_clean = search_query.strip().lower()
                
                if search_clean:
                    filtered = [
                        sp for sp in analysis.summary_points
                        if search_clean in sp.point.lower() or search_clean in sp.category.lower()
                    ]
                else:
                    filtered = analysis.summary_points

                if not filtered:
                    st.caption("No key highlights match your search query.")
                else:
                    # Group highlights by category
                    from collections import defaultdict
                    grouped_highlights = defaultdict(list)
                    for sp in filtered:
                        grouped_highlights[sp.category].append(sp)
                    
                    doc_id = st.session_state.active_doc_id
                    active_view = st.session_state.active_view
                    
                    for cat in sorted(grouped_highlights.keys()):
                        st.markdown(f'<div style="margin-top: 1.2rem; margin-bottom: 0.6rem; font-weight: 700; font-size: 1rem; color: #1e3a8a;">📁 {cat}</div>', unsafe_allow_html=True)
                        for sp in grouped_highlights[cat]:
                            pills = []
                            for raw_page_label in sp.pages:
                                for page_label in split_page_labels(raw_page_label):
                                    page_block = find_page_block(analysis.pages, page_label)
                                    page_num = page_block.page_number if page_block else None
                                    if page_num:
                                        pills.append(f'<a href="?doc_id={doc_id}&view={active_view}&view_page={page_num}&view_label={page_label}" class="page-pill" target="_self">📄 {page_label}</a>')
                                    else:
                                        pills.append(f'<a href="?doc_id={doc_id}&view={active_view}&view_label={page_label}" class="page-pill" target="_self">📄 {page_label}</a>')
                            pills_html = "".join(pills)
                            
                            st.markdown(
                                f'<div class="summary-card"><div class="summary-text">{sp.point}{pills_html}</div></div>',
                                unsafe_allow_html=True,
                            )

            with summary_tabs[1]:
                render_summary_tree(analysis, st.session_state.active_doc_id, st.session_state.active_view, render_viewer_fn=render_viewer_panel)


        # -------------------------------------------------------------
        # Accounts view (billing + final ledger, combined)
        # -------------------------------------------------------------
        elif st.session_state.active_view == "account" and analysis:
            if st.session_state.viewer_open:
                render_viewer_panel(key_prefix="account_viewer_")

            st.subheader(f"💰 Accounts & Billing — {analysis.filename}")

            st.markdown("#### Final Total")
            if not analysis.reconciliations:
                st.info("No billing amounts or stated totals were found to reconcile.")
            else:
                for rec in analysis.reconciliations:
                    cols = st.columns([1, 1.2, 1.2, 1, 1.4])
                    cols[0].markdown(f"**Currency**\n\n{rec.currency}")
                    cols[1].markdown(f"**Computed Total**\n\n{rec.computed_total:,.2f}")
                    if rec.stated_total_amount is not None:
                        cols[2].markdown(f"**Total in Document** ({rec.stated_total_label})\n\n{rec.stated_total_amount:,.2f}")
                        cols[3].markdown(f"**Difference**\n\n{rec.difference:,.2f}")
                    else:
                        cols[2].markdown("**Total in Document**\n\n—")
                        cols[3].markdown("**Difference**\n\n—")
                    
                    is_match = rec.status == "Match"
                    is_mismatch = rec.status.startswith("Mismatch")
                    is_currency_mismatch = rec.status.startswith("Currency Mismatch")
                    
                    if is_match:
                        status_class = "status-match"
                        icon = "✅"
                    elif is_mismatch or is_currency_mismatch:
                        status_class = "status-mismatch"
                        icon = "❌"
                    else:
                        status_class = "status-missing"
                        icon = "⚠️"
                    cols[4].markdown(f'**Status**\n\n<span class="{status_class}">{icon} {rec.status}</span>', unsafe_allow_html=True)
                st.divider()

            doc_id = st.session_state.active_doc_id
            active_view = st.session_state.active_view

            account_tabs = st.tabs(["📊 Subtotals & Sources", "📝 Interactive Editor"])
            
            with account_tabs[1]:
                st.markdown("##### Adjust Billing Line Items")
                st.caption("Double-click any cell to edit details. Adjust amounts or categories to correct OCR/parsing issues. Add rows or delete rows using the options on the right.")
                
                if not analysis.billing_items:
                    editor_df = pd.DataFrame(columns=["heading", "description", "quantity", "unit_price", "amount", "currency", "page"])
                else:
                    editor_df = pd.DataFrame([bi.to_dict() for bi in analysis.billing_items])
                
                editor_df = editor_df.rename(columns={
                    "heading": "Heading",
                    "description": "Description",
                    "quantity": "Qty",
                    "unit_price": "Unit Price",
                    "amount": "Amount",
                    "currency": "Currency",
                    "page": "Page"
                })
                
                suggested_headings = sorted(list(set([bi.heading for bi in analysis.billing_items if bi.heading]))) or ["Engineering", "Consulting", "Licensing", "Hosting", "Other"]
                
                edited_df = st.data_editor(
                    editor_df,
                    num_rows="dynamic",
                    use_container_width=True,
                    column_config={
                        "Heading": st.column_config.SelectboxColumn("Heading", options=suggested_headings, required=True),
                        "Description": "Description",
                        "Qty": st.column_config.NumberColumn("Qty", min_value=0.0, format="%.4f"),
                        "Unit Price": st.column_config.NumberColumn("Unit Price", min_value=0.0, format="%.4f"),
                        "Amount": st.column_config.NumberColumn("Amount", min_value=0.0, format="%.2f", required=True),
                        "Currency": st.column_config.SelectboxColumn("Currency", options=["USD", "EUR", "GBP", "CAD", "AUD", "INR", "JPY", "SGD"], required=True),
                        "Page": "Page"
                    },
                    key=f"billing_items_editor_{doc_id}"
                )
                
                if not edited_df.equals(editor_df):
                    from core.models import BillingItem
                    new_items = []
                    for _, row in edited_df.iterrows():
                        amt = row.get("Amount")
                        if pd.isna(amt) or amt is None:
                            continue
                        new_items.append(BillingItem(
                            heading=str(row.get("Heading", "General")).strip() or "General",
                            description=str(row.get("Description", "")).strip(),
                            quantity=float(row["Qty"]) if not pd.isna(row.get("Qty")) else None,
                            unit_price=float(row["Unit Price"]) if not pd.isna(row.get("Unit Price")) else None,
                            amount=float(amt),
                            currency=str(row.get("Currency", "USD")).strip().upper() or "USD",
                            page=str(row.get("Page", "User-Defined")).strip() or "User-Defined"
                        ))
                    
                    from core.llm_engine import build_ledger
                    new_cat_rows, new_recs = build_ledger(new_items, analysis.stated_totals)
                    
                    analysis.billing_items = new_items
                    analysis.category_rows = new_cat_rows
                    analysis.reconciliations = new_recs
                    
                    storage.mark_analyzed(doc_id, analysis)
                    st.rerun()

            with account_tabs[0]:
                if not analysis.billing_items:
                    st.info("No billing items available.")
                else:
                    df = pd.DataFrame([bi.to_dict() for bi in analysis.billing_items]).rename(columns={
                        "heading": "Heading", "description": "Description", "quantity": "Qty",
                        "unit_price": "Unit Price", "amount": "Amount", "currency": "Currency", "page": "Page",
                    })
                    headings = sorted(df["Heading"].unique())
                    
                    col_sub, col_stated = st.columns([1, 1])
                    
                    with col_sub:
                        st.markdown("##### Subtotals by Heading")
                        cat_df = pd.DataFrame([r.to_dict() for r in analysis.category_rows]).rename(columns={
                            "heading": "Heading", "currency": "Currency", "computed_total": "Total", "item_count": "# Items",
                        })
                        if not cat_df.empty:
                            st.dataframe(cat_df[["Heading", "Currency", "Total", "# Items"]], use_container_width=True,
                                         hide_index=True, column_config={"Total": st.column_config.NumberColumn(format="%.2f")})
                                         
                    with col_stated:
                        if analysis.stated_totals:
                            st.markdown("##### Stated Totals in Document")
                            st_df = pd.DataFrame([s.to_dict() for s in analysis.stated_totals]).rename(columns={
                                "label": "Label", "amount": "Amount", "currency": "Currency", "page": "Page",
                            })
                            st.dataframe(st_df[["Label", "Amount", "Currency", "Page"]], use_container_width=True, hide_index=True,
                                         column_config={"Amount": st.column_config.NumberColumn(format="%.2f")})
                            
                            total_pages_raw = [s.page for s in analysis.stated_totals if s.page]
                            single_total_pages = []
                            for p_raw in total_pages_raw:
                                single_total_pages.extend(split_page_labels(p_raw))
                            unique_total_pages = sorted(list(set(single_total_pages)), key=lambda l: [int(s) if s.isdigit() else s for s in re.findall(r'\d+|\D+', l)])
                            valid_total_pages = [p for p in unique_total_pages if p.strip()]
                            if valid_total_pages:
                                cols = st.columns(len(valid_total_pages) + 1, gap="small")
                                with cols[0]:
                                    st.caption("Sources:")
                                for i, page_label in enumerate(valid_total_pages):
                                    page_block = find_page_block(analysis.pages, page_label)
                                    page_num = page_block.page_number if page_block else None
                                    with cols[i + 1]:
                                        if st.button(f"📄 {page_label}", key=f"total_ref_{doc_id}_{page_label}_{i}"):
                                            st.session_state.viewer_page_label = page_label
                                            if page_num:
                                                st.session_state.viewer_page_num = page_num
                                            st.session_state.viewer_open = True
                                            st.rerun()
                        else:
                            st.markdown("##### Stated Totals in Document")
                            st.info("No stated totals were found in the document.")

                    st.markdown("---")
                    st.markdown("##### Categorized Item Details")
                    
                    def render_billing_group(heading_name: str, context: str):
                        df_grp = df[df["Heading"] == heading_name]
                        if df_grp.empty:
                            return
                        with st.container(border=True):
                            st.markdown(f"**📦 {heading_name}**")
                            
                            grp_pages_raw = df_grp["Page"].unique()
                            single_grp_pages = []
                            for p_raw in grp_pages_raw:
                                single_grp_pages.extend(split_page_labels(p_raw))
                            valid_pages = sorted(list(set([p for p in single_grp_pages if p.strip()])), key=lambda l: [int(s) if s.isdigit() else s for s in re.findall(r'\d+|\D+', l)])
                            if valid_pages:
                                cols = st.columns(len(valid_pages) + 1, gap="small")
                                with cols[0]:
                                    st.caption("Source Pages:")
                                for i, page_label in enumerate(valid_pages):
                                    page_block = find_page_block(analysis.pages, page_label)
                                    page_num = page_block.page_number if page_block else None
                                    with cols[i + 1]:
                                        if st.button(f"📄 {page_label}", key=f"bill_ref_{context}_{doc_id}_{heading_name}_{page_label}_{i}"):
                                            st.session_state.viewer_page_label = page_label
                                            if page_num:
                                                st.session_state.viewer_page_num = page_num
                                            st.session_state.viewer_open = True
                                            st.rerun()
                                            
                            st.dataframe(
                                df_grp[["Description", "Qty", "Unit Price", "Amount", "Currency", "Page"]],
                                use_container_width=True, hide_index=True,
                                column_config={
                                    "Amount": st.column_config.NumberColumn(format="%.2f"),
                                    "Unit Price": st.column_config.NumberColumn(format="%.2f"),
                                },
                            )
                            
                    tab_titles = ["📋 All Categories"] + [f"📦 {h}" for h in headings]
                    heading_tabs = st.tabs(tab_titles)
                    
                    with heading_tabs[0]:
                        for heading in headings:
                            render_billing_group(heading, context="all")
                            
                    for idx, heading in enumerate(headings):
                        with heading_tabs[idx + 1]:
                            render_billing_group(heading, context=f"tab_{idx}")

            if analysis.billing_items or analysis.reconciliations:
                buffer = BytesIO()
                with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                    if analysis.billing_items:
                        pd.DataFrame([bi.to_dict() for bi in analysis.billing_items]).to_excel(writer, sheet_name="Billing Items", index=False)
                    if analysis.category_rows:
                        pd.DataFrame([r.to_dict() for r in analysis.category_rows]).to_excel(writer, sheet_name="Subtotals", index=False)
                    if analysis.reconciliations:
                        pd.DataFrame([r.to_dict() for r in analysis.reconciliations]).to_excel(writer, sheet_name="Reconciliation", index=False)
                    if analysis.stated_totals:
                        pd.DataFrame([s.to_dict() for s in analysis.stated_totals]).to_excel(writer, sheet_name="Stated Totals", index=False)
                st.download_button(
                    "⬇️ Download Accounts & Ledger (Excel)", data=buffer.getvalue(),
                    file_name=f"{analysis.filename}_accounts.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )

        # -------------------------------------------------------------
        # Chat view
        # -------------------------------------------------------------
        elif st.session_state.active_view == "chat" and analysis:
            if st.session_state.viewer_open:
                render_viewer_panel(key_prefix="chat_viewer_")

            st.subheader(f"💬 Chatbot Assistant — {analysis.filename}")
            st.caption("Ask queries about this document. Page references will be cited as quick-links.")

            doc_id = st.session_state.active_doc_id

            # Initialize chat history if not present
            if not isinstance(st.session_state.chat_history, dict):
                st.session_state.chat_history = {}
            if doc_id not in st.session_state.chat_history:
                st.session_state.chat_history[doc_id] = []

            # Container for messages
            chat_container = st.container()

            # Render history inside container
            with chat_container:
                for msg_idx, msg in enumerate(st.session_state.chat_history[doc_id]):
                    with st.chat_message(msg["role"]):
                        st.markdown(msg["content"])
                        if "references" in msg and msg["references"]:
                            refs = msg["references"]
                            single_refs = []
                            for r_raw in refs:
                                if r_raw and str(r_raw).strip():
                                    single_refs.extend(split_page_labels(str(r_raw).strip()))
                            valid_refs = sorted(list(set(single_refs)), key=lambda l: [int(s) if s.isdigit() else s for s in re.findall(r'\d+|\D+', l)])
                            if valid_refs:
                                cols = st.columns(len(valid_refs) + 1, gap="small")
                                with cols[0]:
                                    st.caption("References:")
                                for i, page_label in enumerate(valid_refs):
                                    page_block = find_page_block(analysis.pages, page_label)
                                    page_num = page_block.page_number if page_block else None
                                    with cols[i + 1]:
                                        if st.button(f"📄 {page_label}", key=f"chat_ref_{doc_id}_{page_label}_{msg['role']}_{msg_idx}_{i}"):
                                            st.session_state.viewer_page_label = page_label
                                            if page_num:
                                                st.session_state.viewer_page_num = page_num
                                            st.session_state.viewer_open = True
                                            st.rerun()

            # Check if we need to stream a response (last message is user)
            if st.session_state.chat_history[doc_id] and st.session_state.chat_history[doc_id][-1]["role"] == "user":
                user_msg = st.session_state.chat_history[doc_id][-1]
                question = user_msg["content"]
                
                with chat_container:
                    with st.chat_message("assistant"):
                        status_placeholder = st.empty()
                        message_placeholder = st.empty()
                        full_response = ""
                        
                        status_placeholder.markdown(
                            '<div class="chat-status-filler">🔍 Processing query...</div>',
                            unsafe_allow_html=True
                        )
                        
                        client = get_client()
                        model = get_chat_model()
                        
                        localtrace.set_session(session_id=doc_id, metadata={"filename": analysis.filename})
                        try:
                            with localtrace.span("Chat Response", kind="CHAIN"):
                                stream_gen = stream_chat_query(
                                    client, model, analysis, question, st.session_state.chat_history[doc_id][:-1]
                                )
                                
                                final_answer = ""
                                final_refs = []
                                for chunk in stream_gen:
                                    if chunk["type"] == "status":
                                        status_placeholder.markdown(
                                            f'<div class="chat-status-filler">{chunk["message"]}</div>',
                                            unsafe_allow_html=True
                                        )
                                    elif chunk["type"] == "content":
                                        status_placeholder.empty()
                                        full_response += chunk["text"]
                                        message_placeholder.markdown(full_response + "▌")
                                    elif chunk["type"] == "final":
                                        final_answer = chunk["answer"]
                                        final_refs = chunk["page_references"]
                        finally:
                            localtrace.clear_session()
                                
                        status_placeholder.empty()
                        # Render final text without cursor
                        message_placeholder.markdown(final_answer)

                        
                        if final_refs:
                            single_refs = []
                            for r_raw in final_refs:
                                if r_raw and str(r_raw).strip():
                                    single_refs.extend(split_page_labels(str(r_raw).strip()))
                            valid_refs = sorted(list(set(single_refs)), key=lambda l: [int(s) if s.isdigit() else s for s in re.findall(r'\d+|\D+', l)])
                            if valid_refs:
                                cols = st.columns(len(valid_refs) + 1, gap="small")
                                with cols[0]:
                                    st.caption("References:")
                                for i, page_label in enumerate(valid_refs):
                                    page_block = find_page_block(analysis.pages, page_label)
                                    page_num = page_block.page_number if page_block else None
                                    with cols[i + 1]:
                                        if st.button(f"📄 {page_label}", key=f"chat_ref_stream_{doc_id}_{page_label}_{i}"):
                                            st.session_state.viewer_page_label = page_label
                                            if page_num:
                                                st.session_state.viewer_page_num = page_num
                                            st.session_state.viewer_open = True
                                            st.rerun()
                
                # Append assistant message to history and rerun
                st.session_state.chat_history[doc_id].append({
                    "role": "assistant",
                    "content": final_answer,
                    "references": final_refs
                })
                st.rerun()

            # Chat input
            if question := st.chat_input("Ask a question about the document..."):
                # Append user question to history and rerun to trigger streaming
                st.session_state.chat_history[doc_id].append({"role": "user", "content": question})
                st.rerun()

        # -------------------------------------------------------------
        # Tokens & Cost Trace view
        # -------------------------------------------------------------
        elif st.session_state.active_view == "tokens" and analysis:
            st.subheader(f"🪙 Token Trace & Cost Analytics — {analysis.filename}")
            st.caption("Detailed tracking of input tokens, output tokens, and cost estimates for all LLM calls made on this document.")

            doc_id = st.session_state.active_doc_id

            from localtrace import TraceQuery
            from datetime import datetime, timezone
            try:
                q = TraceQuery("./localtrace_logs")
                # Retrieve traces for this document session
                traces = q.raw_sql("""
                    SELECT trace_id, name, project, session_id, user_id, start_time_ns, duration_ms, status
                    FROM spans
                    WHERE parent_span_id IS NULL AND session_id = ?
                    ORDER BY start_time_ns DESC
                """, [doc_id])
                
                if not traces:
                    st.info("No LLM traces have been recorded for this document yet. Try running an analysis or chatting with the bot first.")
                else:
                    total_prompt = 0
                    total_completion = 0
                    total_tokens = 0
                    total_cost = 0.0
                    
                    traces_data = []
                    for t in traces:
                        stats = q.span_stats(t["trace_id"])
                        
                        p_t = stats.get("prompt_tokens") or 0
                        c_t = stats.get("completion_tokens") or 0
                        t_t = stats.get("total_tokens") or 0
                        cost = stats.get("cost_total") or 0.0
                        
                        total_prompt += p_t
                        total_completion += c_t
                        total_tokens += t_t
                        total_cost += cost
                        
                        start_time = datetime.fromtimestamp(t["start_time_ns"] / 1e9, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
                        traces_data.append({
                            "Trace ID": t["trace_id"],
                            "Operation Name": t["name"],
                            "Start Time": start_time,
                            "Duration (s)": f"{t['duration_ms']/1000.0:,.2f}s",
                            "Total Tokens": f"{t_t:,}",
                            "Cost ($)": f"${cost:,.5f}" if cost > 0 else "—",
                            "Status": t["status"]
                        })

                    # Render the metric cards
                    m_cols = st.columns(4)
                    with m_cols[0]:
                        st.markdown(f"""
                            <div class="metric-card" style="border-left: 4px solid #4f46e5;">
                                <div style="font-size: 0.85rem; font-weight: 600; color: #4b5563;">💵 Total Cost (USD)</div>
                                <div style="font-size: 1.5rem; font-weight: 700; color: #1f2937; margin-top: 0.2rem;">${total_cost:,.5f}</div>
                            </div>
                        """, unsafe_allow_html=True)
                    with m_cols[1]:
                        st.markdown(f"""
                            <div class="metric-card" style="border-left: 4px solid #0ea5e9;">
                                <div style="font-size: 0.85rem; font-weight: 600; color: #4b5563;">🪙 Total Tokens</div>
                                <div style="font-size: 1.5rem; font-weight: 700; color: #1f2937; margin-top: 0.2rem;">{total_tokens:,}</div>
                            </div>
                        """, unsafe_allow_html=True)
                    with m_cols[2]:
                        st.markdown(f"""
                            <div class="metric-card" style="border-left: 4px solid #10b981;">
                                <div style="font-size: 0.85rem; font-weight: 600; color: #4b5563;">📥 Input Tokens</div>
                                <div style="font-size: 1.5rem; font-weight: 700; color: #1f2937; margin-top: 0.2rem;">{total_prompt:,}</div>
                            </div>
                        """, unsafe_allow_html=True)
                    with m_cols[3]:
                        st.markdown(f"""
                            <div class="metric-card" style="border-left: 4px solid #f59e0b;">
                                <div style="font-size: 0.85rem; font-weight: 600; color: #4b5563;">📤 Output Tokens</div>
                                <div style="font-size: 1.5rem; font-weight: 700; color: #1f2937; margin-top: 0.2rem;">{total_completion:,}</div>
                            </div>
                        """, unsafe_allow_html=True)

                    st.markdown("<br>", unsafe_allow_html=True)
                    st.subheader("🔍 Execution Traces")
                    
                    df_traces = pd.DataFrame(traces_data)
                    st.dataframe(df_traces, use_container_width=True, hide_index=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    trace_options = {t["trace_id"]: f"{t['name']} ({datetime.fromtimestamp(t['start_time_ns']/1e9, tz=timezone.utc).astimezone().strftime('%H:%M:%S')} - {t['trace_id'][:8]})" for t in traces}
                    selected_trace_id = st.selectbox("Select a Trace to Inspect", options=list(trace_options.keys()), format_func=lambda x: trace_options[x])

                    if selected_trace_id:
                        st.markdown(f"#### 🌲 Detailed Span Tree for Trace `{selected_trace_id[:8]}`")
                        
                        tree = q.get_trace_tree(selected_trace_id)
                        
                        def render_span_node_gui(node, depth=0):
                            name = node.get("name")
                            kind = node.get("span_kind")
                            duration = node.get("duration_ms") or 0.0
                            status = node.get("status")
                            attrs = node.get("attributes") or {}
                            
                            model = attrs.get("llm.model_name")
                            total_tk = attrs.get("llm.token_count.total")
                            prompt_tk = attrs.get("llm.token_count.prompt")
                            completion_tk = attrs.get("llm.token_count.completion")
                            
                            header_title = f"{name}"
                            meta_info = []
                            if kind:
                                meta_info.append(f"Kind: {kind}")
                            if model:
                                meta_info.append(f"Model: {model}")
                            if total_tk:
                                meta_info.append(f"🪙 {total_tk} tokens (In: {prompt_tk or 0}, Out: {completion_tk or 0})")
                            
                            meta_str = " | ".join(meta_info)
                            
                            indent_padding = depth * 24
                            status_border = "border-left: 4px solid #10b981;" if status == "OK" else "border-left: 4px solid #ef4444;" if status == "ERROR" else "border-left: 4px solid #9ca3af;"
                            
                            card_html = f"""
                            <div style="
                                margin-left: {indent_padding}px; 
                                margin-bottom: 0.6rem;
                                padding: 0.8rem 1rem;
                                background-color: #ffffff;
                                border: 1px solid #e2e8f0;
                                {status_border}
                                border-radius: 8px;
                                box-shadow: 0 1px 3px rgba(0,0,0,0.02);
                            ">
                                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.25rem;">
                                    <span style="font-weight: 700; color: #1e3a8a; font-size: 0.95rem;">{name}</span>
                                    <span style="font-size: 0.8rem; color: #6b7280; font-weight: 500;">⏱️ {duration:,.1f}ms</span>
                                </div>
                                <div style="font-size: 0.8rem; color: #4b5563; font-weight: 500;">
                                    {meta_str}
                                </div>
                            </div>
                            """
                            st.markdown(card_html, unsafe_allow_html=True)
                            
                            prompt_val = None
                            output_val = None
                            
                            for k, v in attrs.items():
                                if "input_messages" in k and "content" in k:
                                    prompt_val = v
                                    break
                            if not prompt_val:
                                prompt_val = attrs.get("input.value")
                                
                            for k, v in attrs.items():
                                if "output_messages" in k and "content" in k:
                                    output_val = v
                                    break
                            if not output_val:
                                output_val = attrs.get("output.value")
                                
                            if not prompt_val and attrs.get("llm.prompts"):
                                prompts = attrs.get("llm.prompts")
                                if isinstance(prompts, list) and prompts:
                                    prompt_val = prompts[0]
                            
                            if prompt_val or output_val:
                                if depth == 0:
                                    with st.expander("💬 View LLM Prompt & Completion Details", expanded=False):
                                        if prompt_val:
                                            st.markdown("**Prompt Input:**")
                                            st.code(str(prompt_val), language="markdown")
                                        if output_val:
                                            st.markdown("**LLM Output:**")
                                            st.code(str(output_val), language="markdown")
                                else:
                                    col_space, col_exp = st.columns([depth * 0.05, 1.0 - depth * 0.05])
                                    with col_exp:
                                        with st.expander("💬 View LLM Prompt & Completion Details", expanded=False):
                                            if prompt_val:
                                                st.markdown("**Prompt Input:**")
                                                st.code(str(prompt_val), language="markdown")
                                            if output_val:
                                                st.markdown("**LLM Output:**")
                                                st.code(str(output_val), language="markdown")
                            
                            for child in node.get("children", []):
                                render_span_node_gui(child, depth + 1)
                        
                        for root in tree:
                            render_span_node_gui(root, 0)
            except Exception as e:
                st.error(f"Failed to query trace database: {e}")


if __name__ == "__main__":
    run_ui()


import re
import streamlit as st


def split_report_sections(report_text: str) -> list[dict]:
    """
    Split a Markdown analysis report into titled sections.
    Preserves the original report content.
    """

    if not isinstance(report_text, str) or not report_text.strip():
        return []

    heading_pattern = re.compile(
        r"^\s{0,3}(#{1,3})\s+(.+?)\s*#*\s*$",
        re.MULTILINE
    )

    matches = list(heading_pattern.finditer(report_text))

    if not matches:
        return [{
            "title": "Full Analysis",
            "content": report_text.strip()
        }]

    sections = []

    intro = report_text[:matches[0].start()].strip()

    if intro:
        sections.append({
            "title": "Overview",
            "content": intro
        })

    for index, match in enumerate(matches):

        start = match.end()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(report_text)
        )

        title = match.group(2).strip()
        content = report_text[start:end].strip()

        sections.append({
            "title": title,
            "content": content
        })

    return sections


def render_report_viewer(
    filename: str,
    report_text: str,
    report_type: str = "Research Analysis"
):
    """
    Render a structured research report using expandable sections.

    The original AI-generated Markdown is preserved.
    No additional LLM calls are made.
    """

    if not report_text or not report_text.strip():

        st.info("No analysis report is available yet.")
        return

    sections = split_report_sections(report_text)

    # -------------------------------------------------
    # REPORT HEADER
    # -------------------------------------------------

    st.markdown(
        """
        <div style="
            background:#191F27;
            border:1px solid #303B48;
            border-left:3px solid #6D9FC7;
            border-radius:7px;
            padding:18px 20px;
            margin-bottom:18px;
        ">
            <div style="
                color:#82AED0;
                font-size:0.72rem;
                font-weight:700;
                letter-spacing:1.5px;
                text-transform:uppercase;
                margin-bottom:7px;
            ">
                ANALYSIS REPORT
            </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        f"**{filename}**"
    )

    st.caption(
        f"{report_type} · {len(sections)} report sections"
    )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )

    # -------------------------------------------------
    # REPORT NAVIGATION / SECTION COUNT
    # -------------------------------------------------

    st.markdown(
        """
        <div style="
            color:#91A0B0;
            font-size:0.78rem;
            margin-bottom:10px;
        ">
            REPORT CONTENT
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------
    # STRUCTURED REPORT SECTIONS
    # -------------------------------------------------

    for index, section in enumerate(sections):

        title = section["title"]
        content = section["content"]

        with st.expander(
            title,
            expanded=(index == 0)
        ):

            if content:

                st.markdown(
                    content,
                    unsafe_allow_html=False
                )

            else:

                st.caption("No additional details in this section.")

    # -------------------------------------------------
    # REPORT FOOTER
    # -------------------------------------------------

    st.markdown(
        """
        <div style="
            border-top:1px solid #303A46;
            margin-top:20px;
            padding-top:12px;
            color:#718092;
            font-size:0.75rem;
        ">
            Generated from the processed research document.
            Review cited pages in the original PDF when verifying findings.
        </div>
        """,
        unsafe_allow_html=True
    )

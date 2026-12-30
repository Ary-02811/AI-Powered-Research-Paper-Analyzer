
import re


def detect_query_intent(query: str) -> str:
    query = query.lower().strip()

    if any(phrase in query for phrase in [
        "characteristics", "features",
        "properties", "four characteristics"
    ]):
        return "characteristics"

    if any(phrase in query for phrase in [
        "components", "elements",
        "parts of", "architecture"
    ]):
        return "components"

    if any(phrase in query for phrase in [
        "process", "steps", "procedure",
        "workflow", "how does", "how to"
    ]):
        return "process"

    if any(phrase in query for phrase in [
        "tools", "software", "applications",
        "platform", "examples of tools"
    ]):
        return "tools"

    if any(phrase in query for phrase in [
        "define", "definition", "what is"
    ]):
        return "definition"

    return "general"


def calculate_intent_score(
    query: str,
    chunk: dict,
    intent: str
) -> float:

    text = re.sub(
        r"\s+", " ", chunk.get("text", "").lower()
    )

    if not text:
        return 0.0

    # PROCESS INTENT
    if intent == "process":

        score = 0.0

        stages = ["extract", "transform", "load"]

        stage_matches = sum(
            1 for stage in stages
            if re.search(r"\b" + stage + r"\b", text)
        )

        score += (stage_matches / 3) * 0.30

        process_phrases = [
            "collect all datasets",
            "clean and standardize",
            "remove duplicates",
            "convert to",
            "load cleaned data",
            "load the cleaned data",
            "load into the central warehouse",
            "replace missing",
            "different date formats"
        ]

        phrase_matches = sum(
            1 for phrase in process_phrases
            if phrase in text
        )

        score += min(phrase_matches / 4, 1) * 0.45

        if re.search(
            r"\bstep\s+\d+\b|\bfirst\b|\bnext\b|\bfinally\b",
            text
        ):
            score += 0.15

        tool_mentions = len(re.findall(
            r"\betl tools\b|\bpopular etl tools\b",
            text
        ))

        score -= min(tool_mentions * 0.12, 0.30)

        return max(0.0, min(score, 1.0))

    # TOOLS INTENT
    elif intent == "tools":

        score = 0.0

        if re.search(r"\betl\s+tools\b", text):
            score += 0.40

        tool_names = [
            "informatica", "talend", "ssis",
            "aws glue", "powercenter",
            "pentaho", "apache nifi"
        ]

        tool_matches = sum(
            1 for tool in tool_names
            if tool in text
        )

        score += min(tool_matches / 3, 1) * 0.40

        if re.search(
            r"\btool description\b|\bpopular.*tools\b",
            text
        ):
            score += 0.20

        return min(score, 1.0)

    # DEFINITION INTENT
    elif intent == "definition":

        score = 0.0

        normalized_query = re.sub(
            r"\s+", " ", query.lower()
        ).strip()

        concept_match = re.search(
            r"(?:what is|define|definition of)\s+"
            r"(?:a|an|the)?\s*(.+?)[?.!]*$",
            normalized_query
        )

        concept = (
            concept_match.group(1).strip()
            if concept_match
            else normalized_query
        )

        concept = re.sub(
            r"[?.!]+$", "", concept
        ).strip()

        # ETL DEFINITION
        if "etl" in concept:

            if re.search(
                r"\betl\s*\(\s*extract\s*,?\s*"
                r"transform\s*,?\s*load\s*\)",
                text
            ):
                score += 0.35

            if re.search(
                r"\betl\b.{0,120}\b"
                r"(extracts|collects|processes|transforms|"
                r"loads|refers to|means|stands for)\b",
                text
            ):
                score += 0.45

            if re.search(
                r"\b(extracts?|cleans?|transforms?|loads?)\b"
                r".{0,100}\bdata\b",
                text
            ):
                score += 0.20

        # DATA WAREHOUSE DEFINITION
        elif "data warehouse" in concept:

            if re.search(
                r"\ba data warehouse\b.{0,30}"
                r"\bis a centralized repository\b",
                text
            ):
                score += 0.70

            if re.search(
                r"\bcentralized repository\b.{0,120}"
                r"\bstores\b.{0,100}\bhistorical data\b",
                text
            ):
                score += 0.20

            if re.search(
                r"\bdesigned for querying\b|"
                r"\bdesigned for analysis\b|"
                r"\bdecision-making\b",
                text
            ):
                score += 0.10

        # GENERAL DEFINITION
        else:

            concept_pattern = re.escape(concept)

            if re.search(
                r"\b" + concept_pattern +
                r"\b.{0,60}\b(is a|refers to|means|"
                r"can be defined as|stands for)\b",
                text
            ):
                score += 0.75

            if re.search(
                r"\b(centralized repository|central repository|"
                r"system designed to|process of|"
                r"method of|technique used to)\b",
                text
            ):
                score += 0.25

        return max(0.0, min(score, 1.0))

    # CHARACTERISTICS INTENT
    elif intent == "characteristics":

        characteristic_terms = [
            "subject-oriented",
            "integrated",
            "time-variant",
            "non-volatile"
        ]

        matches = sum(
            1 for term in characteristic_terms
            if term in text
        )

        score = (matches / 4) * 0.80

        if "characteristics of data warehouse" in text:
            score += 0.20

        return min(score, 1.0)

    # COMPONENTS INTENT
    elif intent == "components":

        component_terms = [
            "data sources",
            "etl",
            "data warehouse database",
            "metadata repository",
            "data mart",
            "olap",
            "business intelligence"
        ]

        matches = sum(
            1 for term in component_terms
            if term in text
        )

        score = (matches / 5) * 0.75

        if "components of a data warehouse" in text:
            score += 0.25

        return min(score, 1.0)

    return 0.0


def rerank_chunks(
    query: str,
    chunks: list[dict],
    top_k: int = 3
) -> list[dict]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    if not chunks:
        return []

    intent = detect_query_intent(query)

    reranked = []
    total_candidates = len(chunks)

    if intent == "process":
        retrieval_weight = 0.45
        intent_weight = 0.55

    elif intent == "definition":
        retrieval_weight = 0.35
        intent_weight = 0.65

    elif intent in ["characteristics", "components"]:
        retrieval_weight = 0.35
        intent_weight = 0.65

    else:
        retrieval_weight = 0.65
        intent_weight = 0.35

    for rank, chunk in enumerate(chunks, start=1):

        if total_candidates == 1:
            retrieval_score = 1.0
        else:
            retrieval_score = (
                total_candidates - rank
            ) / (total_candidates - 1)

        intent_score = calculate_intent_score(
            query, chunk, intent
        )

        result = chunk.copy()

        result["retrieval_rank_score"] = retrieval_score
        result["intent_score"] = intent_score

        result["final_score"] = (
            retrieval_weight * retrieval_score
            + intent_weight * intent_score
        )

        reranked.append(result)

    reranked.sort(
        key=lambda item: item["final_score"],
        reverse=True
    )

    return reranked[:top_k]

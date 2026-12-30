
import re


# Maps common technical terms and abbreviations
# to additional terms useful for keyword retrieval.

QUERY_EXPANSIONS = {
    "etl": [
        "extract",
        "transform",
        "load",
        "data integration"
    ],

    "olap": [
        "online analytical processing",
        "roll-up",
        "drill-down",
        "slice",
        "dice",
        "pivot"
    ],

    "data warehouse": [
        "subject-oriented",
        "integrated",
        "time-variant",
        "non-volatile"
    ],

    "star schema": [
        "fact table",
        "dimension table",
        "denormalized"
    ],

    "snowflake schema": [
        "fact table",
        "dimension table",
        "normalized",
        "normalization"
    ],

    "data mining": [
        "pattern discovery",
        "knowledge discovery",
        "classification",
        "clustering"
    ],

    "machine learning": [
        "supervised learning",
        "unsupervised learning",
        "model training",
        "prediction"
    ],

    "artificial intelligence": [
        "machine intelligence",
        "reasoning",
        "knowledge representation"
    ]
}


def expand_query(query: str) -> str:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    expanded_terms = []

    normalized_query = re.sub(
        r"\s+",
        " ",
        query.lower()
    )

    for term, expansions in QUERY_EXPANSIONS.items():

        pattern = r"(?<!\w)" + re.escape(term) + r"(?!\w)"

        if re.search(pattern, normalized_query):

            expanded_terms.extend(expansions)

    # Preserve the original query and remove duplicate additions.
    original_words = set(
        re.findall(r"\b\w+\b", normalized_query)
    )

    unique_expansions = []

    for term in expanded_terms:

        if term.lower() not in original_words:
            unique_expansions.append(term)

    if not unique_expansions:
        return query.strip()

    return query.strip() + " " + " ".join(unique_expansions)

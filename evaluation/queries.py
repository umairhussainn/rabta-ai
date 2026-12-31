"""
Fixed evaluation query set.

16 queries spanning both search tools (company research and job
postings), multiple Pakistani cities, and multiple industries — so
the evaluation results reflect breadth, not just repeated variations
of one easy case.

Each query has a stable `id` so results are resumable across runs:
run_eval.py skips any id already present in results.jsonl, which
matters because the free-tier API quotas (especially Gemini's 20
requests/day) make it unrealistic to run all 16 in one sitting.
"""

QUERIES = [
    # --- Company research queries (search_pakistani_companies) ---
    {
        "id": "company_01",
        "category": "company",
        "query": "Find 3 EdTech startups in Lahore",
        "offering": "AI/ML development services",
    },
    {
        "id": "company_02",
        "category": "company",
        "query": "Find 3 fintech companies in Karachi",
        "offering": "Payment automation and fraud detection solutions",
    },
    {
        "id": "company_03",
        "category": "company",
        "query": "Find 3 healthcare startups in Islamabad",
        "offering": "Custom web and mobile app development",
    },
    {
        "id": "company_04",
        "category": "company",
        "query": "Find 3 logistics companies in Karachi",
        "offering": "Supply chain optimization software",
    },
    {
        "id": "company_05",
        "category": "company",
        "query": "Find 3 marketing agencies in Lahore",
        "offering": "AI-powered content generation tools",
    },
    {
        "id": "company_06",
        "category": "company",
        "query": "Find 3 e-commerce startups in Faisalabad",
        "offering": "Inventory management AI",
    },
    {
        "id": "company_07",
        "category": "company",
        "query": "Find 3 real estate agencies in Rawalpindi",
        "offering": "CRM automation software",
    },
    {
        "id": "company_08",
        "category": "company",
        "query": "Find 3 software houses in Multan",
        "offering": "QA and testing outsourcing services",
    },
    # --- Job posting queries (search_job_postings) ---
    {
        "id": "job_01",
        "category": "job",
        "query": "Find recent software engineering internships in Lahore posted this week",
        "offering": "Requesting a summer internship opportunity in software development",
    },
    {
        "id": "job_02",
        "category": "job",
        "query": "Find recent data science job postings in Karachi",
        "offering": "Requesting an entry-level data science position",
    },
    {
        "id": "job_03",
        "category": "job",
        "query": "Find recent marketing internship postings in Islamabad this month",
        "offering": "Requesting a marketing internship opportunity",
    },
    {
        "id": "job_04",
        "category": "job",
        "query": "Find recent frontend developer job postings in Lahore",
        "offering": "Requesting a frontend developer role",
    },
    {
        "id": "job_05",
        "category": "job",
        "query": "Find recent graphic design internships in Karachi posted this week",
        "offering": "Requesting a graphic design internship",
    },
    {
        "id": "job_06",
        "category": "job",
        "query": "Find recent business analyst job postings in Rawalpindi",
        "offering": "Requesting a business analyst position",
    },
    {
        "id": "job_07",
        "category": "job",
        "query": "Find recent DevOps engineer job postings in Islamabad this month",
        "offering": "Requesting a DevOps engineer role",
    },
    {
        "id": "job_08",
        "category": "job",
        "query": "Find recent content writing internships in Lahore",
        "offering": "Requesting a content writing internship",
    },
]


def validate_queries(queries: list[dict]) -> list[str]:
    """
    Returns a list of validation error messages, empty if the query
    set is well-formed. Checked at import/test time so a malformed
    entry (duplicate id, missing field, bad category) is caught
    before a live evaluation run burns API quota on it.
    """
    errors = []
    required_keys = {"id", "category", "query", "offering"}
    seen_ids = set()

    for i, q in enumerate(queries):
        missing = required_keys - q.keys()
        if missing:
            errors.append(f"Query at index {i} missing keys: {missing}")
            continue
        if q["id"] in seen_ids:
            errors.append(f"Duplicate query id: {q['id']}")
        seen_ids.add(q["id"])
        if q["category"] not in ("company", "job"):
            errors.append(f"Query {q['id']} has invalid category: {q['category']}")
        if not q["query"].strip():
            errors.append(f"Query {q['id']} has an empty query string")

    return errors

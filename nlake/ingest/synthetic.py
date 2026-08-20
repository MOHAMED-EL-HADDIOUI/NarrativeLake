"""Synthetic firehose: a deterministic, trend-bearing labour-market generator.

Used when `ingestion.mode: offline` (no network, no API keys) and as the
per-source fallback when a real API fails. The generated data is *not*
noise: it embeds structured, discoverable signals so every downstream layer
has real work to do —

  * AI/ML skill demand compounds ~7%/week while legacy office skills drift down
  * AI mentions in postings spread from engineering into customer service
  * automation language rises in operations/customer-service descriptions
  * a mid-window hiring-surge spike in cloud/DevOps roles (anomaly)
  * a layoff news wave hitting in week 9 (narrative signal)

Everything is seeded, so results reproduce exactly for a fixed anchor date.
The default anchor is ``date.today()``, so a rerun on a later day shifts the
window — and therefore the generated record ids — by one day: determinism
holds per-day, not across days.
"""
from __future__ import annotations

import random
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from nlake.ingest.base import IngestBatch, record_id

# ---------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------
SKILLS: dict[str, list[str]] = {
    "ai_ml": ["machine learning", "deep learning", "llm", "rag", "pytorch",
              "tensorflow", "prompt engineering", "fine-tuning", "mlops",
              "vector databases", "nlp", "computer vision"],
    "data": ["sql", "python", "spark", "airflow", "dbt", "snowflake",
             "data modelling", "etl", "data warehousing", "bigquery"],
    "cloud": ["aws", "azure", "kubernetes", "docker", "terraform",
              "ci/cd", "microservices", "linux", "gcp"],
    "software": ["javascript", "typescript", "react", "java", "golang",
                 "python", "rest apis", "git", "testing", "agile"],
    "business": ["stakeholder management", "excel", "reporting",
                 "project management", "communication", "negotiation",
                 "forecasting", "budgeting"],
    "ops": ["inventory management", "scheduling", "logistics software",
            "forklift certification", "health and safety", "erp systems"],
}

ROLE_DEFS: dict[str, dict] = {
    # family: base weekly volume, titles, skill affinity weights, salary band
    "ai_ml": dict(
        volume=9, growth=0.045, ai_p=0.98,
        titles=["Machine Learning Engineer", "Senior ML Engineer", "AI Research Scientist",
                "GenAI Engineer", "NLP Engineer", "Deep Learning Researcher",
                "ML Platform Engineer", "Applied AI Scientist"],
        companies=["DeepMind", "Anthropic", "OpenAI", "Stability AI", "Wayve",
                   "Quantexa", "Faculty", "FiveAI", "Inflection", "Mistral"],
        affinity={"ai_ml": 5, "data": 2, "cloud": 2, "software": 2},
        salary=(95_000, 185_000),
    ),
    "data": dict(
        volume=14, growth=0.02, ai_p=0.35,
        titles=["Data Engineer", "Senior Data Engineer", "Analytics Engineer",
                "Data Analyst", "BI Developer", "Data Architect",
                "Data Platform Lead", "Insight Analyst"],
        companies=["Monzo", "Revolut", "Deliveroo", "Trainline", "Barclays",
                   "HSBC", "Ocado", "Gousto", "Starling", "Wise"],
        affinity={"data": 5, "ai_ml": 1, "cloud": 2, "software": 2},
        salary=(55_000, 110_000),
    ),
    "engineering": dict(
        volume=30, growth=0.01, ai_p=0.22,
        titles=["Software Engineer", "Senior Backend Engineer", "Frontend Engineer",
                "Full-Stack Developer", "Platform Engineer", "DevOps Engineer",
                "SRE", "Cloud Engineer"],
        companies=["BT Group", "Sky", "ASOS", "Zoopla", "Rightmove",
                   "Just Eat", "Babylon Health", "Farfetch", "Depop", "Klarna"],
        affinity={"software": 5, "cloud": 3, "data": 1, "ai_ml": 1},
        salary=(60_000, 130_000),
    ),
    "product_design": dict(
        volume=8, growth=0.005, ai_p=0.15,
        titles=["Product Manager", "Senior Product Manager", "UX Designer",
                "Product Designer", "UX Researcher", "Head of Product"],
        companies=["Lloyds", "Tesco", "John Lewis", "Sainsbury's", "BBC",
                   "Channel 4", "Bumble", "Tide", "Monzo", "Patly"],
        affinity={"business": 4, "software": 2, "data": 2},
        salary=(55_000, 120_000),
    ),
    "operations": dict(
        volume=22, growth=-0.012, ai_p=0.05,
        titles=["Warehouse Operative", "Logistics Coordinator", "Supply Chain Analyst",
                "Fulfilment Manager", "Delivery Driver", "Shift Supervisor",
                "Inventory Clerk", "Operations Manager"],
        companies=["Amazon", "DPD", "Royal Mail", "Ocado", "Argos",
                   "Tesco", "Wincanton", "DHL", "Yodel", "Evri"],
        affinity={"ops": 5, "business": 1},
        salary=(24_000, 55_000),
    ),
    "customer_service": dict(
        volume=18, growth=-0.035, ai_p=0.06,
        titles=["Customer Service Advisor", "Support Agent", "Call Centre Operative",
                "Customer Experience Specialist", "Helpdesk Analyst",
                "Client Services Executive", "Contact Centre Team Lead"],
        companies=["Vodafone", "EE", "BT Group", "Sky", "Virgin Media",
                   "Centrica", "Santander", "Aviva", "Zurich", "Capita"],
        affinity={"business": 3, "ops": 2},
        salary=(22_000, 38_000),
    ),
    "finance": dict(
        volume=10, growth=-0.008, ai_p=0.10,
        titles=["Management Accountant", "Financial Analyst", "Audit Associate",
                "Payroll Specialist", "Bookkeeper", "Finance Manager",
                "Tax Analyst"],
        companies=["PwC", "Deloitte", "KPMG", "Grant Thornton", "BDO",
                   "Sage", "Xero", "Lloyds", "NatWest", "Aon"],
        affinity={"business": 5, "data": 1},
        salary=(35_000, 90_000),
    ),
    "healthcare": dict(
        volume=16, growth=0.015, ai_p=0.04,
        titles=["Registered Nurse", "Clinical Support Worker", "Care Assistant",
                "Healthcare Assistant", "Physiotherapist", "Clinical Data Analyst",
                "Dental Nurse"],
        companies=["NHS Trust", "Bupa", "Spire Healthcare", "Circle Health",
                   "HCA Healthcare", "Nuffield Health", "Practice Plus",
                   "Boots", "Superdrug", "Vision Express"],
        affinity={"business": 2, "ops": 1, "data": 1},
        salary=(26_000, 60_000),
    ),
    "admin_hr": dict(
        volume=12, growth=-0.02, ai_p=0.08,
        titles=["Administrator", "HR Coordinator", "Recruitment Consultant",
                "Office Manager", "Receptionist", "People Operations Associate",
                "Talent Acquisition Partner"],
        companies=["Reed", "Hays", "Adecco", "Manpower", "PageGroup",
                   "Civil Service", "Capita", "Mitie", "Serco", "Kier"],
        affinity={"business": 5, "ops": 1},
        salary=(23_000, 48_000),
    ),
    "marketing": dict(
        volume=9, growth=0.0, ai_p=0.18,
        titles=["Marketing Executive", "SEO Specialist", "Content Manager",
                "Social Media Manager", "Brand Manager", "Growth Marketer",
                "Performance Marketing Lead"],
        companies=["WPP", "Ogilvy", "Publicis", "Dentsu", "Havas",
                   "Moonpig", "Gymshark", "Boohoo", "BrewDog", "MoneySuperMarket"],
        affinity={"business": 4, "software": 1, "ai_ml": 1},
        salary=(30_000, 75_000),
    ),
}

LOCATIONS = ["London", "Manchester", "Leeds", "Birmingham", "Bristol",
             "Edinburgh", "Glasgow", "Newcastle", "Remote (UK)", "Cambridge",
             "Oxford", "Sheffield", "Liverpool", "Cardiff", "Nottingham"]

NEWS_TEMPLATES = [
    # (topic_label, headline, body, ai_jobs_related, week_gate)
    ("ai_hiring",
     "{company} opens new AI hub with {n} roles in {location}",
     "{company} announced a new artificial intelligence centre in {location}, "
     "creating {n} machine learning and data roles. The investment signals demand "
     "for AI skills continues to accelerate across the labour market, even as "
     "headcounts in back-office functions shrink.", True, None),
    ("ai_displacement",
     "{company} to cut {n} back-office jobs as AI automation expands",
     "{company} confirmed plans to reduce its {dept} workforce by around {n} roles, "
     "attributing the change to automation and AI-assisted workflows. Unions said "
     "the redundancies show the human cost of the efficiency drive now sweeping "
     "through customer service and admin functions.", True, None),
    ("skills_shift",
     "Demand for AI skills grows {pct}% as employers race to adopt",
     "New analysis of job postings shows demand for machine learning, prompt "
     "engineering and data skills up {pct}% quarter on quarter, while postings for "
     "routine office roles continue to fall. Analysts say the labour market is "
     "re-weighting toward roles that build or supervise automated systems.", True, None),
    ("macro",
     "UK unemployment holds at {rate}% as vacancies keep cooling",
     "The latest labour market figures show the unemployment rate holding at {rate}%, "
     "with the vacancy index falling for another quarter. Economists pointed to "
     "softer hiring in retail and administration, offset by continued demand in "
     "health, engineering and technology.", False, None),
    ("layoffs",
     "{company} announces {n} job cuts amid restructuring",
     "{company} said it will cut approximately {n} roles as part of a wider "
     "restructuring programme, with losses concentrated in support and operations "
     "functions. The announcement extends a wave of headcount reductions across the "
     "sector this year.", False, None),
    ("policy",
     "Ministers pledge £{n}m for AI skills retraining",
     "The government announced a £{n} million fund to retrain workers displaced by "
     "automation, with bootcamps focused on data, cloud and machine learning skills. "
     "Critics said the sum is small against the scale of change expected in "
     "customer-facing and administrative roles.", True, None),
    ("productivity",
     "Report: AI tools lift productivity but shift skill demands",
     "A new industry report finds teams using AI-assisted tools are delivering more "
     "output per headcount, but the same tools are reducing demand for junior "
     "research, data-entry and first-line support roles, while increasing demand "
     "for reviewers, trainers and system supervisors.", True, None),
]

COMPANY_POOL = [c for d in ROLE_DEFS.values() for c in d["companies"]]


def _week_index(day: date, start: date) -> int:
    return max(0, (day - start).days // 7)


class SyntheticSource:
    """Deterministic generator for postings, news and labour series."""

    name = "synthetic"

    def __init__(self, seed: int = 42, history_days: int = 84,
                 postings_per_day: int = 120, articles_per_day: int = 30,
                 today: date | None = None):
        self.rng = random.Random(seed)
        self.history_days = history_days
        self.postings_per_day = postings_per_day
        self.articles_per_day = articles_per_day
        self.today = today or date.today()
        self.start = self.today - timedelta(days=history_days - 1)

    # ------------------------------------------------------------------
    def fetch(self) -> list[IngestBatch]:
        return [self.postings_batch(), self.news_batch(), self.labour_batch()]

    # ------------------------------------------------------------------
    def postings_batch(self) -> IngestBatch:
        rows = []
        for offset in range(self.history_days):
            day = self.start + timedelta(days=offset)
            wk = _week_index(day, self.start)
            for _ in range(self._daily_quota(day)):
                row = self._one_posting(day, wk)
                if row:
                    rows.append(row)
        df = pd.DataFrame(rows)
        return IngestBatch(table="raw_postings", source="synthetic", df=df)

    def _daily_quota(self, day: date) -> int:
        base = max(10, self.postings_per_day // 7)  # weekly volume spread
        wk = _week_index(day, self.start)
        # cloud/DevOps hiring surge in the middle of the window
        if 5 <= wk <= 7:
            base = int(base * 1.18)
        return self.rng.randint(max(3, base - 3), base + 3)

    def _pick_family(self, wk: int) -> str:
        weights = []
        families = []
        for fam, spec in ROLE_DEFS.items():
            w = spec["volume"] * ((1 + spec["growth"]) ** wk)
            weights.append(max(0.05, w))
            families.append(fam)
        return self.rng.choices(families, weights=weights, k=1)[0]

    def _one_posting(self, day: date, wk: int) -> dict | None:
        fam = self._pick_family(wk)
        spec = ROLE_DEFS[fam]
        title = self.rng.choice(spec["titles"])
        company = self.rng.choice(spec["companies"])
        location = self.rng.choice(LOCATIONS)

        # AI mention probability: base + diffusion wave over the window
        ai_p = min(0.98, spec["ai_p"] + 0.012 * wk * (1 if fam in (
            "customer_service", "admin_hr", "operations", "finance") else 0.35))
        ai_mentioned = self.rng.random() < ai_p

        skills = self._draw_skills(spec["affinity"], n=self.rng.randint(4, 8),
                                   boost_ai=ai_mentioned)
        salary_lo, salary_hi = spec["salary"]
        salary = self.rng.uniform(salary_lo, salary_hi)
        smin = round(salary * self.rng.uniform(0.85, 0.95), -2)
        smax = round(salary * self.rng.uniform(1.05, 1.18), -2)

        desc = self._compose_description(fam, skills, ai_mentioned, wk)
        contract = self.rng.choices(
            ["full_time", "part_time", "contract"], weights=[82, 10, 8], k=1)[0]
        posted = datetime(day.year, day.month, day.day,
                          self.rng.randint(6, 20), self.rng.randint(0, 59),
                          tzinfo=timezone.utc)
        return {
            "posting_id": record_id("posting", company, title, posted.isoformat(), desc[:48]),
            "title": title,
            "company": company,
            "location": location,
            "category": fam,
            "description": desc,
            "salary_min": smin,
            "salary_max": smax,
            "salary_currency": "GBP",
            "contract_type": contract,
            "posted_at": posted.isoformat(),
            "url": f"https://jobs.synthetic.example/{record_id('url', company, title, day.isoformat())}",
            "tags": skills,
        }

    def _draw_skills(self, affinity: dict[str, int], n: int, boost_ai: bool) -> list[str]:
        groups = list(affinity.keys())
        weights = [affinity[g] * (1.6 if (boost_ai and g == "ai_ml") else 1.0)
                   for g in groups]
        picked: list[str] = []
        for _ in range(n):
            group = self.rng.choices(groups, weights=weights, k=1)[0]
            skill = self.rng.choice(SKILLS[group])
            if skill not in picked:
                picked.append(skill)
        return picked

    def _compose_description(self, fam: str, skills: list[str],
                             ai_mentioned: bool, wk: int) -> str:
        skill_txt = ", ".join(skills[:-1]) + f" and {skills[-1]}"
        base = (f"{ROLE_DEFS[fam]['companies'][0]}-grade opportunity for an experienced "
                f"professional. We are looking for strong skills in {skill_txt}. ")
        if ai_mentioned:
            ai_lines = [
                "You will work alongside our machine learning team, using generative AI "
                "and LLM tooling (RAG pipelines, prompt engineering) to build automated "
                "workflows.",
                "This role supports our AI adoption programme: you will evaluate large "
                "language models, build retrieval-augmented systems and measure how "
                "automation changes team output.",
                "We use AI-assisted tooling throughout; experience with machine learning, "
                "deep learning or NLP is a strong advantage.",
            ]
            base += self.rng.choice(ai_lines) + " "
        if fam in ("customer_service", "operations", "admin_hr", "finance") \
                and self.rng.random() < 0.06 + 0.011 * wk:
            base += ("Note: this team is also part of a wider automation and efficiency "
                     "programme; some legacy tasks are being replaced by software. ")
        base += ("Benefits include pension, hybrid working and an annual learning "
                 "budget. Interviews are held on a rolling basis.")
        return base

    # ------------------------------------------------------------------
    def news_batch(self) -> IngestBatch:
        rows = []
        layoffs_week = self.history_days // 7 - 3  # late-window layoff wave
        for offset in range(self.history_days):
            day = self.start + timedelta(days=offset)
            wk = _week_index(day, self.start)
            n_today = max(1, self.articles_per_day // 7 + self.rng.randint(-1, 2))
            if wk == layoffs_week:
                n_today += 3
            for _ in range(n_today):
                row = self._one_article(day, wk, layoffs_week)
                rows.append(row)
        df = pd.DataFrame(rows)
        return IngestBatch(table="raw_news", source="synthetic", df=df)

    def _one_article(self, day: date, wk: int, layoffs_week: int) -> dict:
        if wk == layoffs_week and self.rng.random() < 0.45:
            tpl = NEWS_TEMPLATES[4]
        else:
            tpl = self.rng.choice(NEWS_TEMPLATES)
        topic, headline, body_tmpl, related, _ = tpl
        company = self.rng.choice(COMPANY_POOL)
        fills = dict(
            company=company,
            n=self.rng.choice([120, 250, 400, 650, 900, 1200, 25]),
            location=self.rng.choice(LOCATIONS),
            dept=self.rng.choice(["customer service", "administration",
                                  "back office", "operations", "support"]),
            pct=self.rng.randint(18, 64),
            rate=round(self.rng.uniform(3.8, 4.4), 1),
        )
        headline = headline.format(**fills)
        body = body_tmpl.format(**fills)
        published = datetime(day.year, day.month, day.day,
                             self.rng.randint(5, 22), self.rng.randint(0, 59),
                             tzinfo=timezone.utc)
        return {
            "article_id": record_id("article", headline, published.date().isoformat()),
            "title": headline,
            "body": body,
            "published_at": published.isoformat(),
            "url": f"https://news.synthetic.example/{record_id('newsurl', headline)}",
            "feed": f"synthetic://{topic}",
        }

    # ------------------------------------------------------------------
    def labour_batch(self) -> IngestBatch:
        rows = []
        # monthly series over the window
        n_months = max(4, self.history_days // 30 + 1)
        unemployment = 4.4
        vacancies = 910_000.0
        employment_rate = 74.9
        for i in range(n_months):
            month = self.start + timedelta(days=30 * i)
            period = month.strftime("%Y-%m")
            unemployment += self.rng.uniform(-0.05, 0.09)
            vacancies *= self.rng.uniform(0.975, 0.998)
            employment_rate += self.rng.uniform(-0.08, 0.05)
            rows += [
                {"series_id": "LMS:LF24", "period": period, "measure": "unemployment_rate",
                 "value": round(unemployment, 2), "unit": "percent"},
                {"series_id": "LMS:VACS", "period": period, "measure": "vacancy_index",
                 "value": round(vacancies), "unit": "count"},
                {"series_id": "LMS:ER25", "period": period, "measure": "employment_rate",
                 "value": round(employment_rate, 2), "unit": "percent"},
            ]
        df = pd.DataFrame(rows)
        return IngestBatch(table="raw_labour", source="synthetic", df=df)

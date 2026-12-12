"""Skill vocabulary used to clean Keywords and to extract skills from
Description text.

CURATED_SKILLS is a researcher-curated list of common graduate skills across
the O*NET families present in the dataset; it supplies the generic skills the
Keywords field lacks (e.g. "sql", "excel", "accounting"). Review and extend it
for your own report — every entry should be a skill a graduate could list.
"""

CURATED_SKILLS = {
    "Computing & software": [
        "python", "java", "javascript", "typescript", "c++", "c#", "sql", "mysql",
        "postgresql", "nosql", "mongodb", "html", "css", "angular", "node.js",
        "django", "flask", "spring boot", "php", ".net", "kotlin", "swift",
        "git", "github", "rest api", "microservices", "object-oriented programming",
        "software development", "software engineering", "software testing",
        "test automation", "selenium", "unit testing", "quality assurance",
        "agile", "scrum", "kanban", "devops", "ci/cd", "jenkins", "docker",
        "kubernetes", "terraform", "ansible", "linux", "unix", "windows server",
        "aws", "microsoft azure", "google cloud", "cloud computing",
        "embedded systems", "embedded c", "autosar", "android", "ios",
        "mobile development", "web development", "front-end", "back-end",
        "full stack", "ui/ux",
    ],
    "Data & AI": [
        "data analysis", "data analytics", "data science", "data visualization",
        "data engineering", "data mining", "data modeling", "data warehouse",
        "etl", "big data", "statistics", "machine learning", "deep learning",
        "artificial intelligence", "natural language processing",
        "computer vision", "pandas", "numpy", "scikit-learn", "tensorflow",
        "pytorch", "apache spark", "hadoop", "databricks", "tableau", "power bi",
        "excel", "business intelligence", "r programming", "matlab", "sas",
    ],
    "Networks & security": [
        "cybersecurity", "information security", "network security",
        "penetration testing", "incident response", "firewalls", "networking",
        "tcp/ip", "active directory", "vmware", "virtualization",
        "system administration", "technical support", "troubleshooting", "itil",
        "servicenow",
    ],
    "Engineering & manufacturing": [
        "mechanical engineering", "electrical engineering", "electronics",
        "circuit design", "pcb design", "cad", "autocad", "solidworks", "catia",
        "ansys", "finite element analysis", "3d modeling", "simulink", "labview",
        "plc", "scada", "iot", "robotics", "automation", "manufacturing",
        "lean manufacturing", "six sigma", "quality management", "iso 9001",
        "root cause analysis", "process improvement", "fmea", "minitab",
        "health and safety",
    ],
    "Business, finance & operations": [
        "project management", "product management", "stakeholder management",
        "risk management", "change management", "business analysis",
        "supply chain management", "logistics", "procurement", "purchasing",
        "inventory management", "warehouse management", "sap", "erp", "crm",
        "salesforce", "accounting", "financial accounting", "financial reporting",
        "financial analysis", "auditing", "budgeting", "forecasting", "taxation",
        "payroll", "bookkeeping", "ifrs", "controlling", "compliance",
        "contract management", "human resources", "recruitment",
        "talent acquisition", "microsoft office", "microsoft powerpoint",
        "microsoft word", "jira", "confluence",
    ],
    "Sales, marketing & media": [
        "sales", "business development", "account management",
        "customer service", "customer success", "negotiation", "marketing",
        "digital marketing", "social media", "content marketing",
        "email marketing", "seo", "google analytics", "market research",
        "branding", "copywriting", "content creation", "graphic design",
        "adobe photoshop", "adobe illustrator", "adobe creative suite", "figma",
        "video editing", "e-commerce",
    ],
    "Transferable": [
        "communication", "presentation skills", "teamwork", "leadership",
        "problem solving", "critical thinking", "time management",
        "technical writing", "documentation",
    ],
}

# Variant spellings mapped to one canonical skill (applied to Keywords,
# extracted skills and graduate input alike).
ALIASES = {
    "microsoft excel": "excel", "ms excel": "excel",
    "microsoft power bi": "power bi", "powerbi": "power bi",
    "amazon web services": "aws", "google cloud platform": "google cloud",
    "azure": "microsoft azure", "net": ".net", "microsoft.net": ".net",
    "microsoft asp.net": "asp.net", "angularjs": "angular",
    "ecommerce": "e-commerce", "successfactors": "sap successfactors",
    "sap erp central component (ecc": "sap ecc",
    "sap erp central component (ecc)": "sap ecc",
    "apache hadoop": "hadoop", "office 365": "microsoft 365",
    "microsoft sharepoint online": "microsoft sharepoint",
    "atlassian jira": "jira", "atlassian confluence": "confluence",
    "prospecting": "sales prospecting", "ml": "machine learning",
    "ai": "artificial intelligence", "nlp": "natural language processing",
    "oop": "object-oriented programming", "js": "javascript",
    "nodejs": "node.js", "reactjs": "react", "react.js": "react",
    "postgres": "postgresql", "k8s": "kubernetes", "ms office": "microsoft office",
    "ux/ui": "ui/ux", "ci / cd": "ci/cd",
}

# Keywords that are not skills: job-board / company / platform names, job
# attributes and tagging artefacts. Dropped from every posting.
NOISE_KEYWORDS = {
    "growth", "microsoft", "internship", "mx", "google", "linkedin", "facebook",
    "twitter", "youtube", "whatsapp", "skype", "zoom", "pinterest", "cvs",
    "contractor", "full time job", "como", "novi", "salto", "bt", "ups", "dhl",
    "fedex", "vodafone", "ibm", "dell", "glassdoor", "teamtailor", "workable",
    "smartrecruiters", "recognize", "keyless", "cropping", "ams", "aps", "pfs",
    "swc", "tandem", "informa", "aos", "dx", "k2", "zk", "metrics driven",
    "conveyor", "outbound", "support hero", "cogent communications",
    "borlabs cookie", "nextgen", "agorapulse", "workstream", "adobe", "ativo",
    "buildout", "jetpack", "metadata", "konica minolta", "intland", "wonderlic",
    "glassdoor", "linkedin recruiter", "google my business", "dhl",
}

# Valid skills that are too ambiguous to match inside free text
# (e.g. "react quickly", "go to market"); still accepted from Keywords.
NOT_FROM_DESCRIPTION = {"c", "r", "go", "react", "swift", "training", "sales prospecting",
                        "outreach", "real estate", "automation anywhere", "ruby"}

# Certificates recognised in an uploaded CV or certificate, and the skills each
# one shows. Patterns are matched case-insensitively as whole phrases. Only add
# certificates whose skills are clear; extend for your own report.
CERTIFICATES = {
    "AWS Certified (any)": (["aws certified"], ["aws", "cloud computing"]),
    "Microsoft Azure Fundamentals (AZ-900)": (["az-900", "azure fundamentals"], ["microsoft azure", "cloud computing"]),
    "Microsoft Power BI Data Analyst (PL-300)": (["pl-300", "power bi data analyst"], ["power bi", "data analysis"]),
    "Google Data Analytics Certificate": (["google data analytics"], ["data analytics", "data analysis"]),
    "Tableau certification": (["tableau desktop specialist", "tableau certified"], ["tableau", "data visualization"]),
    "Cisco CCNA": (["ccna"], ["networking", "tcp/ip"]),
    "CompTIA A+": (["comptia a+"], ["technical support", "troubleshooting"]),
    "CompTIA Network+": (["comptia network+"], ["networking"]),
    "CompTIA Security+": (["comptia security+"], ["cybersecurity", "information security"]),
    "Certified Ethical Hacker (CEH)": (["certified ethical hacker"], ["cybersecurity", "penetration testing"]),
    "PMP": (["pmp", "project management professional"], ["project management"]),
    "PRINCE2": (["prince2"], ["project management"]),
    "Scrum certification": (["certified scrummaster", "certified scrum master", "professional scrum master"], ["scrum", "agile"]),
    "ITIL Foundation": (["itil foundation", "itil 4"], ["itil"]),
    "Six Sigma belt": (["six sigma green belt", "six sigma yellow belt", "six sigma black belt", "lean six sigma"],
                       ["six sigma", "process improvement"]),
    "ACCA": (["acca"], ["accounting", "financial reporting"]),
    "Microsoft Office Specialist": (["microsoft office specialist"], ["microsoft office"]),
    "Google Ads certification": (["google ads certification", "google ads certified"], ["digital marketing"]),
    "Google Analytics certification": (["google analytics certification", "google analytics individual qualification"],
                                       ["google analytics", "digital marketing"]),
    "HubSpot certification": (["hubspot"], ["digital marketing", "content marketing"]),
    "Oracle Java certification": (["oracle certified professional java", "oracle certified associate java",
                                   "java se programmer"], ["java"]),
    "NEBOSH / IOSH": (["nebosh", "iosh"], ["health and safety"]),
    "SolidWorks certification (CSWA/CSWP)": (["cswa", "cswp"], ["solidworks", "cad"]),
    "AutoCAD certification": (["autocad certified"], ["autocad", "cad"]),
}

# Minimum number of postings a Keywords skill needs before it is also searched
# for in descriptions (very rare tags are often artefacts).
MIN_KEYWORD_FREQ_FOR_EXTRACTION = 3


def curated_skills() -> set[str]:
    return {s for group in CURATED_SKILLS.values() for s in group}

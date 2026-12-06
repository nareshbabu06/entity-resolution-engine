"""Synthetic business entity generator with realistic real-world noise.

Generates canonical business entities and produces realistic noisy duplicate
records with simulated typographical errors, legal/address abbreviations,
token permutations, and field dropouts.
"""

from __future__ import annotations

import random
import re
import string
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import typer
from rich.console import Console

# Add parent directory to sys.path to allow absolute imports of src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings, get_settings  # noqa: E402

console = Console()
cli_app = typer.Typer(help="Data generation CLI for Entity Resolution Engine")

# Realistic pools of business components
FIRST_NAMES = [
    "Apex", "Summit", "Vanguard", "Pinnacle", "Nexus", "Beacon", "Horizon", "Crest",
    "Omni", "Quantum", "Vertex", "Synergy", "Starlight", "Atlas", "Echo", "Prism",
    "Velocity", "Radiant", "Titan", "Sterling", "BluePeak", "Aero", "Solaris", "Nova",
    "Silverline", "Frontier", "Zenith", "Catalyst", "Empower", "Elevate", "Strata",
    "Acme", "Ironwood", "Timberline", "ClearWater", "Cascade", "Meridian", "Evergreen",
    "Redstone", "GoldenGate", "Pacific", "Atlantic", "Nordic", "Harbor", "Keystone",
    "Cornerstone", "Highland", "Centennial", "Paramount", "NorthStar", "Solstice"
]

SECOND_NAMES = [
    "Global", "Digital", "Tech", "Systems", "Dynamics", "Solutions", "Networks",
    "Enterprises", "Industries", "Ventures", "Analytics", "Capital", "Logistics",
    "Health", "Bio", "Energy", "Financial", "Labs", "Robotics", "Consulting",
    "Holdings", "Media", "Retail", "Mobility", "Software", "Cloud", "Security",
    "Automation", "Interactive", "Advanced", "Precision", "Strategic", "Unified"
]

LEGAL_SUFFIXES = [
    "Inc.", "Incorporated", "Corp.", "Corporation", "LLC", "Ltd.", "Limited",
    "Co.", "Company", "PLC", "GmbH", "S.A.", "Pte Ltd", "Group"
]

LEGAL_ABBREVIATIONS_MAP = {
    "Incorporated": ["Inc.", "Inc", "INCORPORATED"],
    "Inc.": ["Incorporated", "Inc", "INC."],
    "Corporation": ["Corp.", "Corp", "CORPORATION"],
    "Corp.": ["Corporation", "Corp", "CORP."],
    "Limited": ["Ltd.", "Ltd", "LIMITED"],
    "Ltd.": ["Limited", "Ltd", "LTD."],
    "Company": ["Co.", "Co", "COMPANY"],
    "Co.": ["Company", "Co", "CO."],
    "Limited Liability Company": ["LLC", "L.L.C."],
    "LLC": ["Limited Liability Company", "L.L.C.", "llc"],
    "Public Limited Company": ["PLC", "P.L.C."],
    "Group": ["Grp.", "Grp", "GROUP"],
    "Enterprises": ["Ent.", "Ent", "ENTERPRISES"],
    "International": ["Intl.", "Int'l", "Intl"],
    "Technologies": ["Tech.", "Tech", "Technologies"],
    "Solutions": ["Sol.", "Solutions"],
}

ADDRESS_STREET_NAMES = [
    "Market", "Main", "Oak", "Pine", "Cedar", "Maple", "Broadway", "Wall",
    "Mission", "Michigan", "Grand", "Lexington", "Park", "Highland", "Sunset",
    "Industrial", "Technology", "Enterprise", "Commerce", "Silicon", "Innovation",
    "University", "Franklin", "Washington", "Lincoln", "Jefferson", "Madison"
]

ADDRESS_SUFFIXES = [
    "Street", "Avenue", "Boulevard", "Road", "Drive", "Lane", "Court",
    "Parkway", "Way", "Place", "Square", "Highway"
]

ADDRESS_ABBREVIATIONS_MAP = {
    "Street": ["St.", "St", "STREET", "st."],
    "St.": ["Street", "St", "ST."],
    "Avenue": ["Ave.", "Ave", "AVENUE", "ave."],
    "Ave.": ["Avenue", "Ave", "AVE."],
    "Boulevard": ["Blvd.", "Blvd", "BOULEVARD", "blvd."],
    "Blvd.": ["Boulevard", "Blvd", "BLVD."],
    "Road": ["Rd.", "Rd", "ROAD", "rd."],
    "Rd.": ["Road", "Rd", "RD."],
    "Drive": ["Dr.", "Dr", "DRIVE", "dr."],
    "Dr.": ["Drive", "Dr", "DR."],
    "Lane": ["Ln.", "Ln", "LANE"],
    "Parkway": ["Pkwy.", "Pkwy", "PARKWAY"],
    "Highway": ["Hwy.", "Hwy", "HIGHWAY"],
    "Suite": ["Ste.", "Ste", "Unit", "#", "Apt."],
    "Floor": ["Fl.", "Fl", "Floor"],
}

CITIES_BY_COUNTRY: Dict[str, List[str]] = {
    "United States": [
        "New York", "San Francisco", "Chicago", "Austin", "Seattle", "Boston",
        "Los Angeles", "Atlanta", "Denver", "Dallas", "San Jose", "Miami"
    ],
    "United Kingdom": ["London", "Manchester", "Edinburgh", "Birmingham", "Bristol", "Cambridge"],
    "Germany": ["Berlin", "Munich", "Frankfurt", "Hamburg", "Stuttgart", "Cologne"],
    "Canada": ["Toronto", "Vancouver", "Montreal", "Calgary", "Ottawa"],
    "Australia": ["Sydney", "Melbourne", "Brisbane", "Perth"],
    "Singapore": ["Singapore"],
    "France": ["Paris", "Lyon", "Marseille", "Toulouse"],
    "Japan": ["Tokyo", "Osaka", "Yokohama", "Nagoya"],
}

CATEGORIES = [
    "Technology & Software",
    "Healthcare & Life Sciences",
    "Financial Services & FinTech",
    "Retail & E-Commerce",
    "Manufacturing & Industrial",
    "Logistics & Supply Chain",
    "Energy & CleanTech",
    "Professional Services",
    "Media & Entertainment",
    "Hospitality & Real Estate"
]

DOMAIN_TLDS = [".com", ".org", ".io", ".net", ".ai", ".co", ".tech", ".global"]


@dataclass
class EntityRecord:
    record_id: str
    true_entity_id: str
    name: str
    address: Optional[str]
    city: Optional[str]
    country: Optional[str]
    phone: Optional[str]
    domain: Optional[str]
    category: Optional[str]
    is_canonical: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RealisticDataGenerator:
    """Generates canonical business entities and synthesizes realistic noisy duplicates."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.rng = random.Random(seed)

    def _generate_phone(self, country: str) -> str:
        country_codes = {
            "United States": "+1",
            "Canada": "+1",
            "United Kingdom": "+44",
            "Germany": "+49",
            "Australia": "+61",
            "Singapore": "+65",
            "France": "+33",
            "Japan": "+81",
        }
        code = country_codes.get(country, "+1")
        area = self.rng.randint(200, 999)
        prefix = self.rng.randint(200, 999)
        line = self.rng.randint(1000, 9999)
        return f"{code}-{area}-{prefix}-{line}"

    def _generate_domain(self, base_name: str) -> str:
        clean = re.sub(r"[^a-zA-Z0-9]", "", base_name.lower())
        tld = self.rng.choice(DOMAIN_TLDS)
        return f"{clean}{tld}"

    def generate_canonical_entities(self, count: int) -> List[EntityRecord]:
        """Generate canonical ground-truth business entities."""
        entities: List[EntityRecord] = []
        countries = list(CITIES_BY_COUNTRY.keys())

        for idx in range(1, count + 1):
            entity_id = f"ENT-{idx:06d}"
            record_id = f"REC-CAN-{idx:06d}"

            word1 = self.rng.choice(FIRST_NAMES)
            word2 = self.rng.choice(SECOND_NAMES)
            suffix = self.rng.choice(LEGAL_SUFFIXES)

            # Some company names have 2 parts, some 3
            if self.rng.random() < 0.4:
                word3 = self.rng.choice(SECOND_NAMES)
                while word3 == word2:
                    word3 = self.rng.choice(SECOND_NAMES)
                name = f"{word1} {word2} {word3} {suffix}"
                domain_base = f"{word1}{word2}"
            else:
                name = f"{word1} {word2} {suffix}"
                domain_base = f"{word1}{word2}"

            country = self.rng.choice(countries)
            city = self.rng.choice(CITIES_BY_COUNTRY[country])

            street_num = self.rng.randint(10, 9999)
            street_name = self.rng.choice(ADDRESS_STREET_NAMES)
            street_suffix = self.rng.choice(ADDRESS_SUFFIXES)
            unit_num = self.rng.randint(100, 950)
            address = f"{street_num} {street_name} {street_suffix}, Suite {unit_num}"

            phone = self._generate_phone(country)
            domain = self._generate_domain(domain_base)
            category = self.rng.choice(CATEGORIES)

            record = EntityRecord(
                record_id=record_id,
                true_entity_id=entity_id,
                name=name,
                address=address,
                city=city,
                country=country,
                phone=phone,
                domain=domain,
                category=category,
                is_canonical=True,
            )
            entities.append(record)

        return entities

    # --- Noise Injection Methods ---

    def _inject_typos(self, text: str, error_rate: float = 0.15) -> str:
        """Apply realistic typos: character swaps, deletions, insertions, substitutions."""
        if not text or len(text) < 4:
            return text

        chars = list(text)
        num_mutations = max(1, int(len(chars) * error_rate))

        for _ in range(num_mutations):
            if len(chars) <= 3:
                break
            op = self.rng.choice(["swap", "delete", "insert", "substitute"])
            pos = self.rng.randint(1, len(chars) - 2)

            if op == "swap" and pos < len(chars) - 1:
                chars[pos], chars[pos + 1] = chars[pos + 1], chars[pos]
            elif op == "delete":
                chars.pop(pos)
            elif op == "insert":
                char_to_insert = self.rng.choice(string.ascii_letters)
                chars.insert(pos, char_to_insert)
            elif op == "substitute":
                chars[pos] = self.rng.choice(string.ascii_letters)

        return "".join(chars)

    def _apply_legal_abbreviations(self, name: str) -> str:
        """Expand or abbreviate legal suffixes."""
        tokens = name.split()
        if not tokens:
            return name

        new_tokens = []
        for token in tokens:
            clean_token = token.rstrip(".,")
            replaced = False
            for key, replacements in LEGAL_ABBREVIATIONS_MAP.items():
                if token.lower() == key.lower() or clean_token.lower() == key.lower():
                    new_tokens.append(self.rng.choice(replacements))
                    replaced = True
                    break
            if not replaced:
                new_tokens.append(token)
        return " ".join(new_tokens)

    def _apply_address_abbreviations(self, address: str) -> str:
        """Substitute full address suffixes with standard postal abbreviations or vice versa."""
        tokens = address.split()
        if not tokens:
            return address

        new_tokens = []
        for token in tokens:
            clean_token = token.rstrip(",.")
            replaced = False
            for key, replacements in ADDRESS_ABBREVIATIONS_MAP.items():
                if token.lower() == key.lower() or clean_token.lower() == key.lower():
                    chosen = self.rng.choice(replacements)
                    if token.endswith(","):
                        chosen += ","
                    new_tokens.append(chosen)
                    replaced = True
                    break
            if not replaced:
                new_tokens.append(token)
        return " ".join(new_tokens)

    def _apply_token_reordering(self, name: str) -> str:
        """Apply realistic business name permutations: token reordering, prefix/hyphen variations."""
        tokens = name.split()
        if len(tokens) <= 2:
            return name

        mode = self.rng.choice(["flip_prefix", "hyphenate", "legal_prefix", "comma_invert"])
        if mode == "flip_prefix" and len(tokens) >= 3:
            # "Apex Global Tech Inc." -> "Global Tech Apex Inc."
            first = tokens[0]
            rest = tokens[1:-1]
            suffix = tokens[-1]
            return f"{' '.join(rest)} {first} {suffix}"
        elif mode == "hyphenate" and len(tokens) >= 3:
            # "Apex Global Tech Inc." -> "Apex-Global Tech Inc."
            return f"{tokens[0]}-{tokens[1]} {' '.join(tokens[2:])}"
        elif mode == "comma_invert" and len(tokens) >= 3:
            # "Apex Global Tech Inc." -> "Global Tech, Apex, Inc."
            return f"{tokens[1]} {tokens[2]}, {tokens[0]}, {tokens[-1]}"
        elif mode == "legal_prefix":
            # Add or remove 'The'
            if name.startswith("The "):
                return name[4:]
            else:
                return f"The {name}"
        return name

    def _corrupt_phone(self, phone: str) -> str:
        """Vary phone number formatting or strip country code."""
        # Extract digits
        digits = re.sub(r"\D", "", phone)
        if len(digits) < 10:
            return phone

        fmt_type = self.rng.choice(["dashed", "parens", "dots", "raw", "no_country"])
        national = digits[-10:]
        area, prefix, line = national[:3], national[3:6], national[6:]

        if fmt_type == "dashed":
            return f"{area}-{prefix}-{line}"
        elif fmt_type == "parens":
            return f"({area}) {prefix}-{line}"
        elif fmt_type == "dots":
            return f"{area}.{prefix}.{line}"
        elif fmt_type == "raw":
            return national
        elif fmt_type == "no_country":
            return f"{area} {prefix} {line}"
        return phone

    def _corrupt_domain(self, domain: str) -> str:
        """Introduce realistic domain variations (www prefix, http scheme, subdomains)."""
        variations = [
            f"www.{domain}",
            f"https://{domain}",
            f"http://www.{domain}",
            domain.upper(),
            f"corp.{domain}",
            f"{domain}/home",
        ]
        return self.rng.choice(variations)

    def _corrupt_address(self, address: str) -> str:
        """Introduce address dropouts: drop suite, drop street number, or abbreviate."""
        addr = self._apply_address_abbreviations(address)
        choice = self.rng.random()
        if choice < 0.35:
            # Drop suite/unit part
            addr = re.sub(r",?\s*(?:Suite|Ste\.?|Unit|#|Fl\.?|Floor)\s*\w+", "", addr, flags=re.IGNORECASE).strip()
        elif choice < 0.50:
            # Drop street number: "123 Market St" -> "Market St"
            addr = re.sub(r"^\d+\s+", "", addr).strip()
        return addr

    def generate_duplicate_records(
        self, canonical_records: List[EntityRecord], target_count: int
    ) -> List[EntityRecord]:
        """Generate noisy duplicate records referencing canonical business entities."""
        num_canonical = len(canonical_records)
        dup_counts = [0] * num_canonical
        dups_remaining = target_count

        # Distribute duplicates: keep ~500 entities as singletons, rest have 1-5 duplicates
        start_idx = min(500, num_canonical)
        indices = list(range(start_idx, num_canonical))
        while dups_remaining > 0 and indices:
            for idx in indices:
                if dups_remaining <= 0:
                    break
                if dup_counts[idx] < 5:
                    add = min(dups_remaining, self.rng.randint(1, 2))
                    dup_counts[idx] += add
                    dups_remaining -= add

        assigned_canonical: List[EntityRecord] = []
        for c_idx, count in enumerate(dup_counts):
            assigned_canonical.extend([canonical_records[c_idx]] * count)

        if len(assigned_canonical) < target_count:
            diff = target_count - len(assigned_canonical)
            assigned_canonical.extend(self.rng.choices(canonical_records, k=diff))
        elif len(assigned_canonical) > target_count:
            assigned_canonical = assigned_canonical[:target_count]

        self.rng.shuffle(assigned_canonical)

        duplicates: List[EntityRecord] = []
        for dup_idx, canonical in enumerate(assigned_canonical, 1):
            record_id = f"REC-DUP-{dup_idx:06d}"

            name = canonical.name
            address = canonical.address
            city = canonical.city
            country = canonical.country
            phone = canonical.phone
            domain = canonical.domain
            category = canonical.category

            # 1. Name transformations
            noise_kind = self.rng.random()
            if noise_kind < 0.40:
                name = self._apply_legal_abbreviations(name)
            elif noise_kind < 0.65:
                name = self._apply_token_reordering(name)
            elif noise_kind < 0.85:
                name = self._inject_typos(name, error_rate=0.10)
            else:
                # Combined reorder + typo
                name = self._inject_typos(self._apply_legal_abbreviations(name), error_rate=0.08)

            # Name case mutation (e.g. UPPERCASE or lowercase in 10% of cases)
            case_rand = self.rng.random()
            if case_rand < 0.05:
                name = name.upper()
            elif case_rand < 0.10:
                name = name.lower()

            # 2. Address transformations
            if address is not None:
                if self.rng.random() < 0.15:
                    address = None  # Missing address dropout
                else:
                    address = self._corrupt_address(address)
                    if self.rng.random() < 0.10:
                        address = self._inject_typos(address, error_rate=0.05)

            # 3. City & Country variations
            if city is not None:
                if self.rng.random() < 0.08:
                    city = None  # City dropout
                elif self.rng.random() < 0.08:
                    city = self._inject_typos(city, error_rate=0.15)
                elif self.rng.random() < 0.05:
                    city = city.upper()

            if country is not None:
                if self.rng.random() < 0.08:
                    country = None  # Country dropout
                elif country == "United States" and self.rng.random() < 0.40:
                    country = self.rng.choice(["USA", "US", "U.S.A.", "United States of America"])
                elif country == "United Kingdom" and self.rng.random() < 0.40:
                    country = self.rng.choice(["UK", "U.K.", "Great Britain"])

            # 4. Phone transformations & dropouts
            if phone is not None:
                phone_rand = self.rng.random()
                if phone_rand < 0.25:
                    phone = None  # 25% missing phone
                else:
                    phone = self._corrupt_phone(phone)
                    if self.rng.random() < 0.05:
                        phone = self._inject_typos(phone, error_rate=0.10)

            # 5. Domain transformations & dropouts
            if domain is not None:
                domain_rand = self.rng.random()
                if domain_rand < 0.25:
                    domain = None  # 25% missing domain
                else:
                    domain = self._corrupt_domain(domain)
                    if self.rng.random() < 0.05:
                        domain = self._inject_typos(domain, error_rate=0.08)

            # 6. Category dropouts
            if category is not None and self.rng.random() < 0.12:
                category = None

            record = EntityRecord(
                record_id=record_id,
                true_entity_id=canonical.true_entity_id,
                name=name,
                address=address,
                city=city,
                country=country,
                phone=phone,
                domain=domain,
                category=category,
                is_canonical=False,
            )
            duplicates.append(record)

        return duplicates

    def generate_full_dataset(
        self, num_canonical: int = 5_000, num_duplicates: int = 15_000
    ) -> pd.DataFrame:
        """Generate combined canonical and duplicate dataset shuffled into a DataFrame."""
        console.print(f"[bold cyan]Generating {num_canonical:,} canonical business entities...[/bold cyan]")
        canonical_entities = self.generate_canonical_entities(num_canonical)

        console.print(f"[bold yellow]Synthesizing {num_duplicates:,} realistic noisy duplicate records...[/bold yellow]")
        duplicate_records = self.generate_duplicate_records(canonical_entities, num_duplicates)

        all_records = canonical_entities + duplicate_records
        self.rng.shuffle(all_records)

        df = pd.DataFrame([rec.to_dict() for rec in all_records])
        return df


def generate_and_save_data(
    output_path: Optional[Path] = None,
    num_canonical: Optional[int] = None,
    num_duplicates: Optional[int] = None,
    seed: Optional[int] = None,
) -> Path:
    """Generate benchmark dataset and save to parquet."""
    settings: Settings = get_settings()

    target_path = output_path or settings.raw_records_file
    n_can = num_canonical if num_canonical is not None else settings.num_canonical_entities
    n_dup = num_duplicates if num_duplicates is not None else settings.num_duplicate_records
    r_seed = seed if seed is not None else settings.random_seed

    target_path.parent.mkdir(parents=True, exist_ok=True)

    generator = RealisticDataGenerator(seed=r_seed)
    df = generator.generate_full_dataset(num_canonical=n_can, num_duplicates=n_dup)

    console.print(f"[bold blue]Saving {len(df):,} records to {target_path}...[/bold blue]")
    df.to_parquet(target_path, index=False, engine="pyarrow", compression="snappy")
    console.print(f"[bold green]Data generation complete. Saved to {target_path}[/bold green]")
    return target_path


@cli_app.command()
def main(
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Target path for records.parquet"
    ),
    canonical: int = typer.Option(
        5000, "--canonical", "-c", help="Number of canonical entities"
    ),
    duplicates: int = typer.Option(
        15000, "--duplicates", "-d", help="Number of duplicate records"
    ),
    seed: int = typer.Option(
        42, "--seed", "-s", help="Random seed for reproducibility"
    ),
) -> None:
    """CLI entrypoint for generating synthetic benchmark data."""
    generate_and_save_data(
        output_path=output,
        num_canonical=canonical,
        num_duplicates=duplicates,
        seed=seed,
    )


if __name__ == "__main__":
    cli_app()

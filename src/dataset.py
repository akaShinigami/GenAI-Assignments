from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re
import unicodedata
import warnings

from .schema import PAIR_ID, read_json, require_fields, require_text


MANIFEST_FIELDS = ("pair_id", "paper_a", "paper_b")
SOURCE_FIELDS = (
    "pdf", "pdf_url", "source_url", "version", "pdf_sha256", "start", "end", "abstract_sha256"
)


@dataclass(frozen=True)
class Pair:
    pair_id: str
    paper_a: str
    paper_b: str

    def input_block(self) -> str:
        return f"<Paper A>\n{self.paper_a}\n</Paper A>\n\n<Paper B>\n{self.paper_b}\n</Paper B>\n"


def digest(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def manifests(directory: Path) -> dict:
    entries = {}
    for path in sorted(directory.glob("*.json")):
        value = read_json(path)
        require_fields(value, MANIFEST_FIELDS)
        require_text(value, ("pair_id",))
        pair_id = value["pair_id"]
        if not PAIR_ID.fullmatch(pair_id) or path.stem != pair_id:
            raise ValueError(f"{path}: invalid or mismatched pair ID")
        for key in ("paper_a", "paper_b"):
            source = value[key]
            require_fields(source, SOURCE_FIELDS)
            require_text(source, SOURCE_FIELDS)
            if Path(source["pdf"]).name != source["pdf"] or not source["pdf"].endswith(".pdf"):
                raise ValueError(f"{pair_id}/{key}: expected a PDF basename")
            for name in ("pdf_sha256", "abstract_sha256"):
                if not re.fullmatch(r"[a-f0-9]{64}", source[name]):
                    raise ValueError(f"{pair_id}/{key}: invalid {name}")
        entries[pair_id] = value
    if len(entries) != 3:
        raise ValueError(f"{directory}: expected three pair manifests, got {len(entries)}")
    return entries


def abstract_from_page(page: str, start: str, end: str) -> str:
    # PyMuPDF emits visible end-of-line hyphens and ligatures in these PDFs.
    # Preserve real hyphens such as worst-case, while rejoining split words.
    _, found_start, remainder = page.partition(start)
    if not found_start:
        raise ValueError("abstract start marker not found")
    text, found_end, _ = remainder.partition(end)
    if not found_end:
        raise ValueError("abstract end marker not found")
    abstract = unicodedata.normalize("NFKC", text)
    keeps_hyphen = {"in-depth", "traffic-flows", "on-chip", "worst-case", "priority-preemptive", "real-time"}

    def join_line(match: re.Match) -> str:
        left, right = match.groups()
        joined = f"{left}-{right}"
        return joined if joined.lower() in keeps_hyphen else left + right

    abstract = re.sub(r"(\w+)-[ \t]*\n(\w+)", join_line, abstract)
    return " ".join(abstract.split())


def extract_abstracts(entries: dict, source_dir: Path, input_dir: Path,
                      *, allow_matching_abstracts: bool = False) -> None:
    import fitz

    prepared = {}
    for pair_id, entry in entries.items():
        for key in ("paper_a", "paper_b"):
            source = entry[key]
            pdf = source_dir / source["pdf"]
            pdf_bytes = pdf.read_bytes()
            different_pdf = sha256(pdf_bytes).hexdigest() != source["pdf_sha256"]
            if different_pdf and not allow_matching_abstracts:
                raise ValueError(f"{pdf}: PDF SHA-256 differs from the reviewed copy")
            with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
                abstract = abstract_from_page(document[0].get_text(), source["start"], source["end"])
            if digest(abstract) != source["abstract_sha256"]:
                raise ValueError(f"{pdf}: extracted abstract SHA-256 differs")
            if different_pdf:
                warnings.warn(f"{pdf}: PDF differs from the reviewed copy. The abstract SHA-256 matches.",
                              stacklevel=2)
            prepared[f"{pair_id}-{key}.txt"] = abstract
    input_dir.mkdir(parents=True, exist_ok=True)
    for name, abstract in prepared.items():
        (input_dir / name).write_bytes(abstract.encode("utf-8"))


def load_pairs(entries: dict, input_dir: Path) -> list:
    pairs = []
    for pair_id, entry in entries.items():
        texts = {}
        for key in ("paper_a", "paper_b"):
            path = input_dir / f"{pair_id}-{key}.txt"
            abstract = path.read_bytes().decode("utf-8")
            if digest(abstract) != entry[key]["abstract_sha256"]:
                raise ValueError(f"{path}: abstract SHA-256 differs")
            texts[key] = abstract
        pairs.append(Pair(pair_id, **texts))
    return pairs

"""Structural comparison of the three handbook chunking strategies."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.chunking import section_chunks, fixed_size_chunks, paragraph_chunks
from assistant.qa import load_handbook

handbook = load_handbook()
sections = section_chunks(handbook)
fixed = fixed_size_chunks(handbook, words_per_chunk=180, overlap=30)
paragraphs = paragraph_chunks(handbook)

print("Strategy              Chunks   Starts with heading   Contains table text")
print("-" * 76)
for name, chunks in (
    ("Section heading", [chunk.text for chunk in sections]),
    ("Fixed 180 / overlap 30", fixed),
    ("Paragraph", paragraphs),
):
    heading_count = sum(chunk.lstrip().startswith("### ") for chunk in chunks)
    table_count = sum("|" in chunk for chunk in chunks)
    print(f"{name:<22} {len(chunks):>6} {heading_count:>12}/{len(chunks):<7} {table_count:>12}")

print("\nSection-based metadata:")
print(f"  Current sections:    {sum(c.status == 'current' for c in sections)}")
print(f"  Superseded sections: {sum(c.status == 'superseded' for c in sections)}")
print("\nInterpretation: section chunks retain a section identifier and status for every policy;")
print("fixed-size and paragraph strings need extra metadata reconstruction before citation.")

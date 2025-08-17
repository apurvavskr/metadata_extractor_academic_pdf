# run_pdf_batch.py
'''
This file processes a batch of PDF files, extracting and rendering their text content and saves the text output in text files of the same name in the rendered_text folder.
'''
from pathlib import Path
import sys
import pdf_text_extractor as pte  # your existing module

BASE = Path("/Users/Apurva/SRH/Master_Thesis/thesis_project")
PDF_DIR = BASE / "input_pdfs"
OUT_DIR = BASE / "rendered_text"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    pdfs = sorted(PDF_DIR.glob("*.pdf"), key=lambda p: p.name)
    if not pdfs:
        print(f"No PDFs in {PDF_DIR}")
        sys.exit(1)

    for pdf_path in pdfs:
        print(f"Rendering {pdf_path.name} ...")
        # reuse your pipeline
        pages_blocks = pte.extract_page_blocks(str(pdf_path))
        header_ranges, footer_ranges = pte.detect_repeating_ypositions(pages_blocks)
        tables_by_page = pte.extract_pdfplumber_tables(str(pdf_path))
        content = pte.combine_blocks_filtered(pages_blocks, tables_by_page, header_ranges, footer_ranges)
        out_path = OUT_DIR / (pdf_path.stem + ".txt")
        out_path.write_text(content, encoding="utf-8")
        print(f" → {out_path}")

if __name__ == "__main__":
    main()
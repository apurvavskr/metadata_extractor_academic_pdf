import fitz  # PyMuPDF
import pdfplumber
import os
from pathlib import Path
import sys
import pandas as pd
from collections import Counter

# 1. Extract all text blocks per page
def extract_page_blocks(pdf_path):
    doc = fitz.open(pdf_path)
    pages_blocks = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = []
        for block in page.get_text('blocks'):
            x0, y0, x1, y1, text, *_ = block
            if not text.strip():
                continue
            blocks.append({'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1, 'text': text.strip()})
        pages_blocks.append(blocks)
    return pages_blocks

# 2. Detect header/footer by repeated Y-positions (top 10%, bottom 10%)
def detect_repeating_ypositions(pages_blocks, y_threshold_percent=0.10, repeat_threshold=0.6):
    y_height = max(
        block["y1"]
        for page_blocks in pages_blocks
        for block in page_blocks
        if "y1" in block
    )
    header_limit = y_height * y_threshold_percent
    footer_limit = y_height * (1 - y_threshold_percent)

    header_y_counter = Counter()
    footer_y_counter = Counter()

    for page_blocks in pages_blocks:
        seen_headers = set()
        seen_footers = set()
        for block in page_blocks:
            y_center = (block["y0"] + block["y1"]) / 2
            if y_center <= header_limit:
                seen_headers.add(round(y_center, 1))
            elif y_center >= footer_limit:
                seen_footers.add(round(y_center, 1))
        for y in seen_headers:
            header_y_counter[y] += 1
        for y in seen_footers:
            footer_y_counter[y] += 1

    total_pages = len(pages_blocks)
    header_common_y = {y for y, count in header_y_counter.items() if count >= total_pages * repeat_threshold}
    footer_common_y = {y for y, count in footer_y_counter.items() if count >= total_pages * repeat_threshold}

    def to_ranges(ys, tolerance=4):
        ys = sorted(ys)
        ranges = []
        if not ys:
            return ranges
        cur_start = cur_end = ys[0]
        for y in ys[1:]:
            if y - cur_end <= tolerance:
                cur_end = y
            else:
                ranges.append((cur_start, cur_end))
                cur_start = cur_end = y
        ranges.append((cur_start, cur_end))
        return ranges

    return to_ranges(header_common_y), to_ranges(footer_common_y)

# 3. Extract tables from each page using pdfplumber
def extract_pdfplumber_tables(pdf_path):
    tables_by_page = {}
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            tables = []
            for table in page.find_tables():
                data = table.extract()
                if not data or len(data) < 2:
                    continue
                try:
                    df = pd.DataFrame(data[1:], columns=data[0])  # First row = header
                    md = df.to_markdown(index=False)
                except Exception:
                    md = "\n".join([", ".join(cell if cell is not None else "" for cell in row) for row in data])
                tables.append({'bbox': table.bbox, 'md': md})
            if tables:
                tables_by_page[i] = tables
    return tables_by_page

# 4. Check if text block overlaps with table region
def blocks_not_in_table(text_blocks, tables):
    if not tables:
        return text_blocks
    filtered = []
    for block in text_blocks:
        x0, y0, x1, y1 = block['x0'], block['y0'], block['x1'], block['y1']
        overlaps = False
        for tb in tables:
            tx0, ty0, tx1, ty1 = tb['bbox']
            horizontal = not (x1 <= tx0 or x0 >= tx1)
            vertical = not (y1 <= ty0 or y0 >= ty1)
            if horizontal and vertical:
                overlaps = True
                break
        if not overlaps:
            filtered.append(block)
    return filtered

# 5. Check if block is in detectable header/footer
def block_in_ranges(block, ranges):
    y0, y1 = block['y0'], block['y1']
    for r0, r1 in ranges:
        if y1 >= r0 and y0 <= r1:
            return True
    return False

# 6. Combine cleaned text and tables
def combine_blocks_filtered(pages_blocks, tables_by_page, header_ranges, footer_ranges):
    output_pages = []
    for i, blocks in enumerate(pages_blocks):
        tables = tables_by_page.get(i, [])
        remaining_blocks = [
            b for b in blocks_not_in_table(blocks, tables)
            if not block_in_ranges(b, header_ranges + footer_ranges)
        ]
        items = ([{'y0': b['y0'], 'type': 'text', 'text': b['text']} for b in remaining_blocks] +
                 [{'y0': t['bbox'][1], 'type': 'table', 'text': t['md']} for t in tables])
        items.sort(key=lambda b: b['y0'])
        content = []
        for item in items:
            if item['type'] == 'text':
                content.append(item['text'])
            elif item['type'] == 'table':
                content.append('\n[TABLE START]\n' + item['text'] + '\n[TABLE END]\n')
        output_pages.append(f"=== Page {i+1} ===\n" + "\n".join(content))
    return "\n\n".join(output_pages)

# 7. Save combined output
def save_to_txt(text, pdf_path, out_dir='extracted_text'):
    os.makedirs(out_dir, exist_ok=True)
    base = Path(pdf_path).stem
    out_path = Path(out_dir) / f"{base}.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Saved cleaned output to {out_path}")

def clean_pdf_for_llm(pdf_path, out_dir='extracted_text'):
    print(f"Processing: {pdf_path}")
    pages_blocks = extract_page_blocks(pdf_path)
    header_ranges, footer_ranges = detect_repeating_ypositions(pages_blocks)
    tables_by_page = extract_pdfplumber_tables(pdf_path)
    content = combine_blocks_filtered(pages_blocks, tables_by_page, header_ranges, footer_ranges)
    save_to_txt(content, pdf_path, out_dir)

# CLI usage
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python pdf_text_extractor.py file1.pdf [file2.pdf ...]")
    else:
        for path in sys.argv[1:]:
            clean_pdf_for_llm(path)

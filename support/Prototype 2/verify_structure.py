"""
Simple verification script for document structure.
"""

import sqlite3

def verify():
    conn = sqlite3.connect('output/document_memory.db')
    c = conn.cursor()
    
    lines = []
    lines.append("=" * 60)
    lines.append("DOCUMENT STRUCTURE VERIFICATION")
    lines.append("=" * 60)
    
    # Block types
    c.execute("SELECT block_type, COUNT(*) FROM ocr_blocks GROUP BY block_type")
    lines.append("\nBLOCK TYPES:")
    for row in c.fetchall():
        lines.append(f"  {row[0]}: {row[1]}")
    
    # Node types
    c.execute("SELECT node_type, COUNT(*) FROM hierarchy_nodes GROUP BY node_type")
    lines.append("\nHIERARCHY NODES:")
    for row in c.fetchall():
        lines.append(f"  {row[0]}: {row[1]}")
    
    # Sections detected
    c.execute("SELECT title FROM hierarchy_nodes WHERE node_type = 'section' LIMIT 20")
    lines.append("\nSECTIONS DETECTED:")
    for row in c.fetchall():
        title = row[0][:55] if len(row[0]) > 55 else row[0]
        lines.append(f"  - {title}")
    
    # Sample title blocks
    c.execute("SELECT text, page FROM ocr_blocks WHERE block_type = 'title' LIMIT 15")
    lines.append("\nTITLE BLOCKS:")
    for row in c.fetchall():
        text = row[0][:50].replace('\n', ' ') if len(row[0]) > 50 else row[0].replace('\n', ' ')
        lines.append(f"  [p{row[1]}] {text}")
    
    # Chunks summary
    c.execute("SELECT COUNT(*) FROM chunks")
    lines.append(f"\nTOTAL CHUNKS: {c.fetchone()[0]}")
    
    conn.close()
    lines.append("=" * 60)
    
    # Print to console
    for line in lines:
        print(line)
    
    # Save to file
    with open('verification_report.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print("\nSaved to: verification_report.txt")

if __name__ == "__main__":
    verify()

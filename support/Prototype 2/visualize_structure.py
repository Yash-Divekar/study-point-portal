"""
Visual verification - generates an HTML report showing detected structure.
Color-coded by block type with hierarchy visualization.
"""

import sqlite3
import json
from pathlib import Path


def generate_visual_report(db_path: str = "output/document_memory.db", output_path: str = "verification_report.html"):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    
    # Get stats
    c.execute("SELECT total_pages FROM documents LIMIT 1")
    total_pages = c.fetchone()['total_pages']
    
    c.execute("SELECT COUNT(*) FROM ocr_blocks")
    total_blocks = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM ocr_blocks WHERE block_type = 'title'")
    title_blocks = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM hierarchy_nodes")
    total_nodes = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM chunks")
    total_chunks = c.fetchone()[0]
    
    # Generate hierarchy HTML
    c.execute("SELECT * FROM hierarchy_nodes ORDER BY level, node_id")
    nodes = c.fetchall()
    
    hierarchy_items = []
    for node in nodes:
        node_type = node['node_type']
        title = node['title'][:80] if node['title'] else "Untitled"
        title = title.replace('<', '&lt;').replace('>', '&gt;')
        indent = node['level'] * 25
        color = {'document': '#7b2cbf', 'section': '#ff6b6b', 'subsection': '#ffd93d', 'content': '#4ecca3'}.get(node_type, '#888')
        hierarchy_items.append(f'<div style="margin-left:{indent}px;padding:5px 10px;margin:3px 0;border-radius:5px;background:{color}33;border-left:3px solid {color}">[{node_type.upper()}] {title}</div>')
    
    # Generate blocks HTML by page
    blocks_items = []
    for page in range(1, min(total_pages + 1, 11)):
        c.execute("SELECT * FROM ocr_blocks WHERE page = ? ORDER BY block_id", (page,))
        page_blocks = c.fetchall()
        
        if page_blocks:
            blocks_items.append(f'<div style="border:1px solid #333;padding:15px;margin:10px 0;border-radius:8px">')
            blocks_items.append(f'<div style="color:#00d9ff;font-size:1.2em;margin-bottom:15px">Page {page}</div>')
            
            for block in page_blocks:
                block_type = block['block_type']
                text = block['text'][:200] + "..." if len(block['text']) > 200 else block['text']
                text = text.replace('<', '&lt;').replace('>', '&gt;').replace('\n', ' ')
                colors = {'title': '#ff6b6b', 'text': '#4ecca3', 'list': '#ffd93d'}
                color = colors.get(block_type, '#888')
                blocks_items.append(f'<div style="background:{color}33;border-left:4px solid {color};padding:8px 12px;margin:5px 0"><span style="background:#333;padding:2px 6px;border-radius:3px;font-size:0.75em">{block_type}</span> {text}</div>')
            
            blocks_items.append('</div>')
    
    # Generate chunks HTML
    c.execute("SELECT * FROM chunks LIMIT 30")
    chunks = c.fetchall()
    
    chunks_items = []
    for chunk in chunks:
        title = (chunk['title'][:60] if chunk['title'] else "Untitled").replace('<', '&lt;').replace('>', '&gt;')
        text = chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text']
        text = text.replace('<', '&lt;').replace('>', '&gt;').replace('\n', ' ')
        pages = json.loads(chunk['page_range'])
        chunks_items.append(f'''
        <div style="background:#0f3460;padding:12px;margin:8px 0;border-radius:8px;border:1px solid #1a1a2e">
            <div style="color:#00d9ff;font-weight:bold;margin-bottom:5px">{title}</div>
            <div style="color:#ccc;font-size:0.9em;line-height:1.5">{text}</div>
            <div style="color:#666;font-size:0.8em;margin-top:8px">Pages {pages[0]}-{pages[1]} | {len(chunk['text'])} chars</div>
        </div>''')
    
    # Write HTML
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Document Structure Verification</title>
    <meta charset="UTF-8">
</head>
<body style="font-family:Segoe UI,Arial,sans-serif;margin:20px;background:#1a1a2e;color:#eee">
    <h1 style="color:#00d9ff;border-bottom:2px solid #00d9ff;padding-bottom:10px">Document Structure Verification</h1>
    
    <div style="display:flex;gap:20px;margin:20px 0;flex-wrap:wrap">
        <div style="background:#16213e;padding:15px 25px;border-radius:10px;text-align:center">
            <div style="font-size:2em;color:#00d9ff;font-weight:bold">{total_pages}</div>
            <div style="color:#888">Pages</div>
        </div>
        <div style="background:#16213e;padding:15px 25px;border-radius:10px;text-align:center">
            <div style="font-size:2em;color:#00d9ff;font-weight:bold">{total_blocks}</div>
            <div style="color:#888">Blocks</div>
        </div>
        <div style="background:#16213e;padding:15px 25px;border-radius:10px;text-align:center">
            <div style="font-size:2em;color:#00d9ff;font-weight:bold">{title_blocks}</div>
            <div style="color:#888">Titles</div>
        </div>
        <div style="background:#16213e;padding:15px 25px;border-radius:10px;text-align:center">
            <div style="font-size:2em;color:#00d9ff;font-weight:bold">{total_nodes}</div>
            <div style="color:#888">Hierarchy Nodes</div>
        </div>
        <div style="background:#16213e;padding:15px 25px;border-radius:10px;text-align:center">
            <div style="font-size:2em;color:#00d9ff;font-weight:bold">{total_chunks}</div>
            <div style="color:#888">Chunks</div>
        </div>
    </div>
    
    <div style="display:flex;gap:15px;margin:20px 0">
        <div style="display:flex;align-items:center;gap:5px"><div style="width:20px;height:20px;border-radius:4px;background:#ff6b6b"></div> Title</div>
        <div style="display:flex;align-items:center;gap:5px"><div style="width:20px;height:20px;border-radius:4px;background:#4ecca3"></div> Text</div>
        <div style="display:flex;align-items:center;gap:5px"><div style="width:20px;height:20px;border-radius:4px;background:#ffd93d"></div> List</div>
    </div>
    
    <h2 style="color:#ff6b6b;margin-top:30px">1. Hierarchy Structure</h2>
    <div style="background:#16213e;padding:20px;border-radius:10px;margin:20px 0">
        {"".join(hierarchy_items)}
    </div>
    
    <h2 style="color:#ff6b6b;margin-top:30px">2. Detected Blocks (First 10 Pages)</h2>
    {"".join(blocks_items)}
    
    <h2 style="color:#ff6b6b;margin-top:30px">3. Semantic Chunks (First 30)</h2>
    {"".join(chunks_items)}
</body>
</html>'''
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    conn.close()
    print(f"Generated: {output_path}")
    print("Open this file in your browser to see the visual verification!")
    return output_path


if __name__ == "__main__":
    generate_visual_report()

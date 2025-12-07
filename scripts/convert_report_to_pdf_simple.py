"""
Simple script to convert Markdown to PDF using markdown and reportlab.

This is a simpler alternative that doesn't require system libraries.
Requires: pip install markdown reportlab
"""

import sys
from pathlib import Path
import re

try:
    import markdown
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
    from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
except ImportError:
    print("Error: Required packages not installed.")
    print("Please install them with: pip install markdown reportlab")
    sys.exit(1)

def markdown_to_paragraphs(md_content: str, styles):
    """Convert Markdown content to ReportLab Paragraph objects."""
    elements = []
    
    # Split into lines
    lines = md_content.split('\n')
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        
        # Skip empty lines
        if not line:
            elements.append(Spacer(1, 0.1*inch))
            i += 1
            continue
        
        # Headers
        if line.startswith('# '):
            elements.append(Paragraph(line[2:], styles['Heading1']))
            elements.append(Spacer(1, 0.2*inch))
        elif line.startswith('## '):
            elements.append(Paragraph(line[3:], styles['Heading2']))
            elements.append(Spacer(1, 0.15*inch))
        elif line.startswith('### '):
            elements.append(Paragraph(line[4:], styles['Heading3']))
            elements.append(Spacer(1, 0.1*inch))
        # Code blocks (simple handling)
        elif line.startswith('```'):
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith('```'):
                code_lines.append(lines[i])
                i += 1
            code_text = '<br/>'.join(code_lines)
            elements.append(Paragraph(f'<font face="Courier">{code_text}</font>', styles['Code']))
            elements.append(Spacer(1, 0.1*inch))
        # Regular paragraph
        else:
            # Simple markdown to HTML conversion
            para_text = line
            # Bold
            para_text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', para_text)
            # Italic
            para_text = re.sub(r'\*(.*?)\*', r'<i>\1</i>', para_text)
            # Inline code
            para_text = re.sub(r'`(.*?)`', r'<font face="Courier">\1</font>', para_text)
            
            elements.append(Paragraph(para_text, styles['Normal']))
            elements.append(Spacer(1, 0.05*inch))
        
        i += 1
    
    return elements

def convert_markdown_to_pdf(md_file: str, pdf_file: str):
    """
    Convert a Markdown file to PDF using ReportLab.
    
    Parameters
    ----------
    md_file : str
        Path to input Markdown file
    pdf_file : str
        Path to output PDF file
    """
    # Read Markdown file
    md_path = Path(md_file)
    if not md_path.exists():
        print(f"Error: File not found: {md_file}")
        sys.exit(1)
    
    with open(md_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
    
    # Create PDF
    doc = SimpleDocTemplate(
        pdf_file,
        pagesize=A4,
        rightMargin=72,
        leftMargin=72,
        topMargin=72,
        bottomMargin=18
    )
    
    # Define styles
    styles = getSampleStyleSheet()
    
    # Add custom styles (only if they don't exist)
    if 'Code' not in styles.byName:
        styles.add(ParagraphStyle(
            name='Code',
            parent=styles['Normal'],
            fontName='Courier',
            fontSize=9,
            leftIndent=20,
            backColor='#f0f0f0',
            borderPadding=5
        ))
    else:
        # Modify existing Code style
        styles['Code'].fontName = 'Courier'
        styles['Code'].fontSize = 9
        styles['Code'].leftIndent = 20
    
    # Convert markdown to PDF elements
    elements = markdown_to_paragraphs(md_content, styles)
    
    # Build PDF
    try:
        doc.build(elements)
        print(f"✓ Successfully converted {md_file} to {pdf_file}")
    except Exception as e:
        print(f"Error converting to PDF: {e}")
        sys.exit(1)

if __name__ == "__main__":
    # Default paths
    project_root = Path(__file__).parent.parent
    md_file = project_root / "report" / "report.md"
    pdf_file = project_root / "report" / "report.pdf"
    
    # Allow command-line arguments
    if len(sys.argv) > 1:
        md_file = Path(sys.argv[1])
    if len(sys.argv) > 2:
        pdf_file = Path(sys.argv[2])
    
    convert_markdown_to_pdf(str(md_file), str(pdf_file))


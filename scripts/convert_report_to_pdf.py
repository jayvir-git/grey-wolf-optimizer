"""
Script to convert the Markdown report to PDF using WeasyPrint.

WARNING: WeasyPrint requires GTK+ libraries on Windows, which can be difficult to install.
For a simpler solution, use convert_report_to_pdf_simple.py instead.

Requires: pip install markdown weasyprint
Note: On Windows, you may need to install GTK+ runtime libraries separately.
"""

import sys
from pathlib import Path

try:
    import markdown
    from weasyprint import HTML
except ImportError:
    print("Error: Required packages not installed.")
    print("Please install them with: pip install markdown weasyprint")
    sys.exit(1)

def convert_markdown_to_pdf(md_file: str, pdf_file: str):
    """
    Convert a Markdown file to PDF.
    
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
    
    # Convert Markdown to HTML
    html = markdown.markdown(
        md_content,
        extensions=['extra', 'codehilite', 'tables']
    )
    
    # Add basic CSS styling
    styled_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <style>
            @page {{
                size: A4;
                margin: 2cm;
            }}
            body {{
                font-family: 'Times New Roman', serif;
                font-size: 11pt;
                line-height: 1.6;
                color: #333;
            }}
            h1 {{
                font-size: 18pt;
                font-weight: bold;
                margin-top: 1em;
                margin-bottom: 0.5em;
            }}
            h2 {{
                font-size: 16pt;
                font-weight: bold;
                margin-top: 0.8em;
                margin-bottom: 0.4em;
            }}
            h3 {{
                font-size: 14pt;
                font-weight: bold;
                margin-top: 0.6em;
                margin-bottom: 0.3em;
            }}
            p {{
                margin: 0.5em 0;
                text-align: justify;
            }}
            code {{
                background-color: #f4f4f4;
                padding: 2px 4px;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
                font-size: 10pt;
            }}
            pre {{
                background-color: #f4f4f4;
                padding: 10px;
                border-radius: 5px;
                overflow-x: auto;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 1em 0;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                text-align: left;
            }}
            th {{
                background-color: #f2f2f2;
                font-weight: bold;
            }}
            ul, ol {{
                margin: 0.5em 0;
                padding-left: 2em;
            }}
        </style>
    </head>
    <body>
        {html}
    </body>
    </html>
    """
    
    # Convert HTML to PDF
    try:
        HTML(string=styled_html).write_pdf(pdf_file)
        print(f"✓ Successfully converted {md_file} to {pdf_file}")
    except Exception as e:
        print(f"Error converting to PDF: {e}")
        print("\nNote: If you get font errors, you may need to install system fonts.")
        print("Alternatively, use one of the other conversion methods listed in README.md")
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


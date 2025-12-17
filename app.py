from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.pdfgen import canvas
from reportlab.lib.enums import TA_CENTER, TA_LEFT

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "output"
PLOT_FOLDER = "static/plots"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)

# GLOBAL SUMMARY
summary = {}

# Custom PDF Background
class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_background()
            self.draw_page_number(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_page_background(self):
        # Gradient-like background effect
        self.setFillColorRGB(0.4, 0.49, 0.92, alpha=0.1)
        self.rect(0, 0, A4[0], A4[1], fill=1, stroke=0)
        
        # Header bar
        self.setFillColorRGB(0.4, 0.49, 0.92)
        self.rect(0, A4[1]-60, A4[0], 60, fill=1, stroke=0)
        
        # Footer bar
        self.setFillColorRGB(0.4, 0.49, 0.92, alpha=0.3)
        self.rect(0, 0, A4[0], 30, fill=1, stroke=0)

    def draw_page_number(self, page_count):
        self.setFont("Helvetica", 9)
        self.setFillColorRGB(0.5, 0.5, 0.5)
        self.drawRightString(A4[0]-40, 15, f"Page {self._pageNumber} of {page_count}")


def detect_dataset_type(df):
    num_cols = df.select_dtypes(include=np.number).shape[1]
    obj_cols = df.select_dtypes(include="object").shape[1]

    if num_cols > 0 and obj_cols > 0:
        return "Mixed Data (Numeric + Text)"
    elif num_cols > 0:
        return "Numeric Data"
    else:
        return "Text / Categorical Data"


@app.route("/", methods=["GET", "POST"])
def index():
    global summary

    if request.method == "POST":
        file = request.files["file"]
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        df = pd.read_csv(file_path)

        # SUMMARY BEFORE CLEAN
        duplicate_count = int(df.duplicated().sum())

        # DATA CLEANING
        df = df.drop_duplicates()
        df = df.dropna(how="all")
        df = df.dropna(axis=1, how="all")

        df.columns = (
            df.columns.str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )

        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].fillna("unknown")
            else:
                df[col] = df[col].fillna(df[col].mean())

        # SAVE CLEANED CSV
        df.to_csv(os.path.join(OUTPUT_FOLDER, "cleaned_data.csv"), index=False)

        # FINAL SUMMARY
        summary = {
            "Dataset Type": detect_dataset_type(df),
            "Total Rows": df.shape[0],
            "Total Columns": df.shape[1],
            "Duplicate Rows Removed": duplicate_count,
            "Total Missing Values": int(df.isna().sum().sum())
        }

        # VISUALIZATION with modern styling
        numeric_cols = df.select_dtypes(include=np.number).columns

        if len(numeric_cols) > 0:
            # Modern color palette
            plt.style.use('seaborn-v0_8-darkgrid')
            
            # Histogram
            fig, ax = plt.subplots(figsize=(10, 6))
            df[numeric_cols].hist(ax=ax, color='#667eea', alpha=0.7, edgecolor='black')
            plt.suptitle('Distribution Analysis', fontsize=16, fontweight='bold', color='#667eea')
            plt.tight_layout()
            plt.savefig(f"{PLOT_FOLDER}/hist.png", dpi=150, bbox_inches='tight')
            plt.close()

            # Boxplot
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.boxplot(data=df[numeric_cols], palette="viridis", ax=ax)
            ax.set_title('Outlier Detection Analysis', fontsize=16, fontweight='bold', color='#667eea')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(f"{PLOT_FOLDER}/box.png", dpi=150, bbox_inches='tight')
            plt.close()

        return render_template("result.html", summary=summary)

    return render_template("index.html")


@app.route("/download")
def download_csv():
    return send_file("output/cleaned_data.csv", as_attachment=True)


@app.route("/download-pdf")
def download_pdf():
    pdf_path = "output/data_report.pdf"

    # Custom styles
    styles = getSampleStyleSheet()
    
    # Title style with color
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#667eea'),
        spaceAfter=30,
        alignment=TA_CENTER,
        fontName='Helvetica-Bold'
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#764ba2'),
        spaceAfter=12,
        spaceBefore=12,
        fontName='Helvetica-Bold'
    )
    
    normal_style = ParagraphStyle(
        'CustomNormal',
        parent=styles['Normal'],
        fontSize=11,
        textColor=colors.HexColor('#333333'),
        spaceAfter=10
    )

    doc = SimpleDocTemplate(pdf_path, pagesize=A4, topMargin=80, bottomMargin=50)
    elements = []

    # TITLE
    elements.append(Paragraph("📊 CSV Cleaner Pro", title_style))
    elements.append(Paragraph("<i>Data Cleaning & Analysis Report</i>", 
                             ParagraphStyle('subtitle', parent=normal_style, alignment=TA_CENTER, textColor=colors.grey)))
    elements.append(Spacer(1, 30))

    # SUMMARY TABLE
    elements.append(Paragraph("Dataset Summary", heading_style))
    
    # Create table data
    table_data = [["Metric", "Value"]]
    for key, value in summary.items():
        table_data.append([key, str(value)])
    
    # Create table with styling
    summary_table = Table(table_data, colWidths=[3*inch, 3*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f5f7fa')),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#667eea')),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f5f7fa')]),
        ('TOPPADDING', (0, 1), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 1), (-1, -1), 8),
    ]))
    
    elements.append(summary_table)
    elements.append(Spacer(1, 30))

    # CHARTS
    if os.path.exists("static/plots/hist.png"):
        elements.append(Paragraph("Distribution Analysis", heading_style))
        elements.append(Spacer(1, 10))
        elements.append(Image("static/plots/hist.png", width=5*inch, height=3*inch))
        elements.append(Spacer(1, 20))

    if os.path.exists("static/plots/box.png"):
        elements.append(Paragraph("Outlier Detection", heading_style))
        elements.append(Spacer(1, 10))
        elements.append(Image("static/plots/box.png", width=5*inch, height=3*inch))
        elements.append(Spacer(1, 20))

    # Footer note
    elements.append(Spacer(1, 30))
    elements.append(Paragraph("<i>Generated by CSV Cleaner Pro - Your Data Analysis Solution</i>", 
                             ParagraphStyle('footer', parent=normal_style, alignment=TA_CENTER, 
                                          fontSize=9, textColor=colors.grey)))

    # Build PDF with custom canvas
    doc.build(elements, canvasmaker=NumberedCanvas)

    return send_file(pdf_path, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)

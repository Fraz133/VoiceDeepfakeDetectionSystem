import json

with open("mlprojects.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

with open("extracted_notebook.py", "w", encoding="utf-8") as f:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            f.write("".join(cell.get("source", [])))
            f.write("\n\n# ========================================\n\n")

"""Tiny helper to assemble .ipynb files programmatically from markdown/code strings."""
import nbformat as nbf


def md(text):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text):
    return nbf.v4.new_code_cell(text.strip())


def build_notebook(cells, out_path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
